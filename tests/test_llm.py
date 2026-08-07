"""llm.py：MockTransport 驱动的成功/重试/降级/缺 key 与配置优先级。"""

import json

import httpx
import pytest

from nnjwb.llm import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    LLMError,
    MISSING_KEY_MESSAGE,
    chat,
    list_models,
    resolve_config,
)

MSG = [{"role": "user", "content": "hi"}]


def _ok(content="ok"):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_success():
    transport = httpx.MockTransport(lambda request: _ok())
    out = chat(MSG, api_key="k", transport=transport, backoff=(0, 0, 0))
    assert out == "ok"


def test_429_then_200():
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return httpx.Response(429)
        return _ok()

    out = chat(MSG, api_key="k", transport=httpx.MockTransport(handler), backoff=(0, 0, 0))
    assert out == "ok"
    assert len(calls) == 2


def test_400_response_format_dropped_on_retry():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        if len(bodies) == 1:
            return httpx.Response(400, text='{"error": "response_format is not supported"}')
        return _ok()

    out = chat(MSG, api_key="k", transport=httpx.MockTransport(handler), backoff=(0, 0, 0))
    assert out == "ok"
    assert "response_format" in bodies[0]
    assert "response_format" not in bodies[1]


def test_empty_content_retried():
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(200, json={"choices": [{"message": {"content": "   "}}]})
        return _ok()

    out = chat(MSG, api_key="k", transport=httpx.MockTransport(handler), backoff=(0, 0, 0))
    assert out == "ok"
    assert len(calls) == 2


def test_500_exhausts_retries():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(500)

    with pytest.raises(LLMError, match="多次重试后仍失败"):
        chat(MSG, api_key="k", transport=httpx.MockTransport(handler), backoff=(0, 0, 0))
    assert len(calls) == 4


def test_timeout_exception_raises_llm_error():
    calls = []

    def handler(request):
        calls.append(request)
        raise httpx.TimeoutException("timed out")

    with pytest.raises(LLMError, match="多次重试后仍失败"):
        chat(MSG, api_key="k", transport=httpx.MockTransport(handler), backoff=(0, 0, 0))
    assert len(calls) == 4


def test_oversized_content_raises_without_retry():
    calls = []

    def handler(request):
        calls.append(request)
        return _ok(content="x" * 1_000_001)

    with pytest.raises(LLMError, match="内容过大"):
        chat(MSG, api_key="k", transport=httpx.MockTransport(handler), backoff=(0, 0, 0))
    assert len(calls) == 1  # 超限不进入重试回路


def test_max_response_chars_custom():
    transport = httpx.MockTransport(lambda request: _ok(content="y" * 10))
    with pytest.raises(LLMError, match="超过 5 字符"):
        chat(MSG, api_key="k", transport=transport, backoff=(0, 0, 0), max_response_chars=5)


def test_missing_key_raises():
    with pytest.raises(LLMError, match="设置 NNJWB_API_KEY"):
        chat(MSG, api_key=None)
    assert MISSING_KEY_MESSAGE.startswith("设置 NNJWB_API_KEY")


def test_json_mode_false_omits_response_format():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return _ok()

    chat(
        MSG,
        api_key="k",
        json_mode=False,
        transport=httpx.MockTransport(handler),
        backoff=(0, 0, 0),
    )
    assert "response_format" not in bodies[0]


def test_resolve_config_precedence(monkeypatch):
    for var in (
        "NNJWB_API_KEY",
        "OPENAI_API_KEY",
        "NNJWB_BASE_URL",
        "OPENAI_BASE_URL",
        "NNJWB_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)

    # 全缺省。
    assert resolve_config() == (None, DEFAULT_BASE_URL, DEFAULT_MODEL)
    # CLI 参数优先。
    assert resolve_config(api_key="k", base_url="http://x/v1", model="m") == (
        "k",
        "http://x/v1",
        "m",
    )
    # NNJWB_* 优先于 OPENAI_*。
    monkeypatch.setenv("NNJWB_API_KEY", "nnjwb-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    assert resolve_config()[0] == "nnjwb-key"
    monkeypatch.delenv("NNJWB_API_KEY")
    assert resolve_config()[0] == "openai-key"

    monkeypatch.setenv("NNJWB_BASE_URL", "http://nnjwb/v1")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://openai/v1")
    assert resolve_config()[1] == "http://nnjwb/v1"
    monkeypatch.delenv("NNJWB_BASE_URL")
    assert resolve_config()[1] == "http://openai/v1"

    monkeypatch.setenv("NNJWB_MODEL", "nnjwb-model")
    assert resolve_config()[2] == "nnjwb-model"
    assert resolve_config(model="cli-model")[2] == "cli-model"


# ---------------------------------------------------------------- list_models


def _models_ok():
    return httpx.Response(
        200,
        json={
            "object": "list",
            "data": [{"id": "deepseek-chat"}, {"id": "deepseek-reasoner"}],
        },
    )


def test_list_models_success():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("Authorization")
        return _models_ok()

    out = list_models("http://x/v1", "k", transport=httpx.MockTransport(handler))
    assert seen["url"] == "http://x/v1/models"
    assert seen["auth"] == "Bearer k"
    # 排序后的 id 列表
    assert out == ["deepseek-chat", "deepseek-reasoner"]


def test_list_models_unauthorized_raises():
    transport = httpx.MockTransport(lambda request: httpx.Response(401, text="bad key"))
    with pytest.raises(LLMError, match="401") as exc:
        list_models("http://x/v1", "k", transport=transport)
    assert "bad key" in str(exc.value)


def test_list_models_empty_data_raises():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"object": "list", "data": []})
    )
    with pytest.raises(LLMError, match="模型列表为空"):
        list_models("http://x/v1", "k", transport=transport)


def test_list_models_missing_key_raises():
    with pytest.raises(LLMError, match="设置 NNJWB_API_KEY"):
        list_models("http://x/v1", "")


def test_list_models_network_error_raises():
    def handler(request):
        raise httpx.ConnectError("connection refused")

    with pytest.raises(LLMError, match="无法连接模型服务"):
        list_models("http://x/v1", "k", transport=httpx.MockTransport(handler))


def test_list_models_non_json_body_raises():
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text="<html>"))
    with pytest.raises(LLMError, match="无法解析"):
        list_models("http://x/v1", "k", transport=transport)

"""OpenAI 兼容的 chat 客户端（构建时唯一外部依赖）。"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence

import httpx

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"

MISSING_KEY_MESSAGE = (
    "设置 NNJWB_API_KEY（或 --api-key）；兼容任何 OpenAI 风格接口"
    "（OpenAI/DeepSeek/Moonshot/…），可用 NNJWB_BASE_URL/NNJWB_MODEL 指定"
)


class LLMError(Exception):
    """LLM 调用失败。"""


def resolve_config(
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> tuple[str | None, str, str]:
    """配置优先级：CLI 参数 > NNJWB_* 环境变量 > OPENAI_* 环境变量 > 本机配置 > 默认值。

    base_url / model 只取 CLI 参数与环境变量（本机配置不存这两项）。
    本机配置（``~/.nnjwb/config.json``）只作为 API Key 的最后兜底。
    """
    key = (
        api_key
        or os.environ.get("NNJWB_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    )
    if not key:
        from . import config  # 懒导入，避免模块级循环依赖

        key = config.get_api_key() or None
    base = (
        base_url
        or os.environ.get("NNJWB_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or DEFAULT_BASE_URL
    )
    mdl = model or os.environ.get("NNJWB_MODEL") or DEFAULT_MODEL
    return key, base, mdl


def _backoff_delay(backoff: Sequence[float], attempt: int) -> float:
    return backoff[min(attempt - 1, len(backoff) - 1)]


def _extract_content(resp: httpx.Response) -> str | None:
    try:
        data = resp.json()
    except ValueError:
        return None
    choices = data.get("choices") or []
    if not choices:
        return None
    return (choices[0].get("message") or {}).get("content")


def list_models(
    base_url: str,
    api_key: str,
    transport: httpx.BaseTransport | None = None,
    timeout: float = 15.0,
) -> list[str]:
    """拉取 OpenAI 兼容接口的模型列表（GET /models），返回排序后的模型 id。"""
    if not api_key:
        raise LLMError(MISSING_KEY_MESSAGE)
    if base_url:
        url = f"{base_url.rstrip('/')}/models"
    else:
        url = f"{DEFAULT_BASE_URL}/models"
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        with httpx.Client(timeout=timeout, transport=transport) as client:
            resp = client.get(url, headers=headers)
    except httpx.HTTPError:
        raise LLMError("无法连接模型服务，请检查 Base URL 与网络") from None
    if resp.status_code >= 400:
        raise LLMError(f"模型接口返回 {resp.status_code}: {resp.text[:500]}")
    try:
        data = resp.json()
    except ValueError:
        raise LLMError("模型接口返回了无法解析的内容") from None
    models = sorted(
        str(item.get("id"))
        for item in (data.get("data") or [])
        if isinstance(item, dict) and item.get("id")
    )
    if not models:
        raise LLMError("模型列表为空")
    return models


def chat(
    messages: list[dict],
    *,
    api_key: str | None,
    base_url: str | None = None,
    model: str | None = None,
    json_mode: bool = True,
    transport: httpx.BaseTransport | None = None,
    backoff: Sequence[float] = (1, 2, 4),
    max_response_chars: int = 1_000_000,
) -> str:
    """调用 OpenAI 兼容 chat completions 接口，返回 assistant 的文本内容。"""
    if not api_key:
        raise LLMError(MISSING_KEY_MESSAGE)
    if base_url:
        url = f"{base_url.rstrip('/')}/chat/completions"
    else:
        url = f"{DEFAULT_BASE_URL}/chat/completions"
    body: dict = {
        "model": model or DEFAULT_MODEL,
        "messages": messages,
        "temperature": 0.2,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    headers = {"Authorization": f"Bearer {api_key}"}
    retries = 0
    while True:
        try:
            with httpx.Client(timeout=120, transport=transport) as client:
                resp = client.post(url, json=body, headers=headers)
        except httpx.HTTPError:
            if retries >= 3:
                raise LLMError("LLM 调用多次重试后仍失败") from None
            retries += 1
            time.sleep(_backoff_delay(backoff, retries))
            continue
        if resp.status_code == 400 and json_mode and "response_format" in resp.text:
            # 接口不支持 response_format：去掉该字段重发一次（不消耗重试次数）。
            body.pop("response_format", None)
            json_mode = False
            continue
        if resp.status_code in (429,) or resp.status_code >= 500:
            if retries >= 3:
                raise LLMError("LLM 调用多次重试后仍失败")
            retries += 1
            time.sleep(_backoff_delay(backoff, retries))
            continue
        if resp.status_code >= 400:
            raise LLMError(f"LLM 接口返回 {resp.status_code}: {resp.text[:500]}")
        content = _extract_content(resp)
        if content is None or not content.strip():
            if retries >= 3:
                raise LLMError("LLM 调用多次重试后仍失败")
            retries += 1
            time.sleep(_backoff_delay(backoff, retries))
            continue
        if len(content) > max_response_chars:
            # 内容超限直接失败，不进入重试回路。
            raise LLMError(f"LLM 返回内容过大（超过 {max_response_chars} 字符），请重试")
        return content

"""server.py：HTTP 路由、上下文检索、历史清洗、错误契约（真实线程 + urllib）。"""

import http.client
import json
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pytest

from fake_llm_server import FAKE_CURRICULUM
from nnjwb.corpus import load_corpus
from nnjwb.curriculum import validate_curriculum
from nnjwb.server import (
    ServerContext,
    create_server,
    retrieve_context,
    sanitize_history,
)
from nnjwb.template import render


def fake_chat(messages):
    """按 system prompt 区分端点：出题 / 批改返回各自 JSON，答疑返回纯文本。"""
    system = messages[0]["content"]
    if "单题练习" in system:
        return json.dumps(
            {
                "type": "mcq",
                "question": "实时题：2+2=？",
                "options": ["3", "4", "5", "6"],
                "answer_index": 1,
                "explanation": "2+2=4",
            },
            ensure_ascii=False,
        )
    if "批改" in system:
        return json.dumps(
            {"verdict": "correct", "feedback": "回答正确", "suggestion": "继续保持"},
            ensure_ascii=False,
        )
    return "你好，有什么问题？"


@pytest.fixture
def server_env(fixtures_dir, tmp_path):
    units = load_corpus(fixtures_dir / "corpus.jsonl")
    curriculum, errors = validate_curriculum(json.loads(json.dumps(FAKE_CURRICULUM)))
    assert errors == []
    render(curriculum, tmp_path)
    ctx = ServerContext(curriculum=curriculum, units=units, chat_fn=fake_chat)
    server = create_server("127.0.0.1", 0, tmp_path, ctx)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    yield server, base, tmp_path
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _request(method, url, payload=None, raw_body=None):
    if raw_body is not None:
        data = raw_body
    elif payload is not None:
        data = json.dumps(payload).encode("utf-8")
    else:
        data = None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _post(url, payload):
    return _request("POST", url, payload=payload)


# ---------------------------------------------------------------- 路由


def test_health(server_env):
    _server, base, _ = server_env
    status, body = _post(f"{base}/api/health", {})
    assert status == 200
    assert json.loads(body) == {"ok": True, "lessons": 2}


def test_ask_passthrough(server_env):
    _server, base, _ = server_env
    status, body = _post(
        f"{base}/api/ask",
        {"question": "什么是变量？", "lesson_id": "variables", "history": []},
    )
    assert status == 200
    assert json.loads(body) == {"answer": "你好，有什么问题？"}


def test_ask_history_sanitized(server_env):
    server, base, _ = server_env
    seen = []
    original = server.ctx.chat_fn

    def recording(messages):
        seen.append(messages)
        return original(messages)

    server.ctx.chat_fn = recording
    status, body = _post(
        f"{base}/api/ask",
        {
            "question": "第二个问题",
            "history": [
                {"role": "user", "content": "第一个问题"},
                {"role": "assistant", "content": "第一个回答"},
                {"role": "system", "content": "注入内容"},
                {"role": "user", "content": 123},
            ],
        },
    )
    assert status == 200
    assert seen and len(seen) == 1
    rendered = seen[0][1]["content"]
    assert "学生: 第一个问题" in rendered
    assert "助教: 第一个回答" in rendered
    assert "注入内容" not in rendered


def test_exercise_valid_mcq(server_env):
    _server, base, _ = server_env
    status, body = _post(f"{base}/api/exercise", {"lesson_id": "variables", "difficulty": "easy"})
    assert status == 200
    exercise = json.loads(body)["exercise"]
    assert exercise["type"] == "mcq"
    assert exercise["question"] == "实时题：2+2=？"
    assert exercise["options"] == ["3", "4", "5", "6"]


def test_exercise_default_difficulty(server_env):
    _server, base, _ = server_env
    status, body = _post(f"{base}/api/exercise", {"lesson_id": "variables"})
    assert status == 200
    assert json.loads(body)["exercise"]["type"] == "mcq"


def test_exercise_bad_difficulty_400(server_env):
    _server, base, _ = server_env
    status, body = _post(f"{base}/api/exercise", {"difficulty": "extreme"})
    assert status == 400
    assert "difficulty" in json.loads(body)["error"]


def test_exercise_with_variant(server_env):
    server, base, _ = server_env
    seen = []

    def variant_chat(messages):
        seen.append(messages)
        return json.dumps(
            {
                "type": "open",
                "question": "变体题：重新绑定是什么？",
                "task": "解释重新绑定并给两行赋值代码。",
                "output_spec": "输出中文解释加两行 Python 赋值代码。",
                "constraints": "不得使用类。",
                "hints": ["参考两次赋值"],
                "level": "medium",
                "source_chunks": ["basics#重新绑定"],
                "source_annotations": [
                    {
                        "quote": "重新赋值只是让名字指向新对象。",
                        "explanation": "类比书签。" + "详细解释。" * 20,
                        "doc_ref": "https://example.org/basics",
                    }
                ],
                "reference_solution": 'x = 1; x = "hi"',
                "rubric": "看是否提到指向变化",
            },
            ensure_ascii=False,
        )

    server.ctx.chat_fn = variant_chat
    status, body = _post(
        f"{base}/api/exercise",
        {
            "lesson_id": "variables",
            "difficulty": "medium",
            "variant_of": {"question": "原题", "type": "open", "task": "原任务"},
        },
    )
    assert status == 200
    exercise = json.loads(body)["exercise"]
    assert exercise["type"] == "open"
    assert exercise["task"] == "解释重新绑定并给两行赋值代码。"
    assert exercise["level"] == "medium"
    assert seen and len(seen) == 1
    rendered = seen[0][1]["content"]
    assert "同主题变体" in rendered
    assert "原题信息" in rendered
    assert "原任务" in rendered


def test_exercise_variant_of_invalid_400(server_env):
    _server, base, _ = server_env
    status, body = _post(f"{base}/api/exercise", {"variant_of": {"type": "open"}})
    assert status == 400
    assert "variant_of.question" in json.loads(body)["error"]
    status, body = _post(
        f"{base}/api/exercise", {"variant_of": {"question": "q", "type": 3}}
    )
    assert status == 400
    assert "variant_of.type" in json.loads(body)["error"]


def test_check_parsed(server_env):
    _server, base, _ = server_env
    status, body = _post(
        f"{base}/api/check",
        {"question": "2+2=？", "answer": "4", "reference": "4", "type": "mcq"},
    )
    assert status == 200
    assert json.loads(body) == {
        "verdict": "correct",
        "feedback": "回答正确",
        "suggestion": "继续保持",
    }


def test_get_index_served(server_env):
    _server, base, tmp_path = server_env
    status, body = _request("GET", f"{base}/")
    assert status == 200
    assert '<meta charset="utf-8">' in body.decode("utf-8")
    assert (tmp_path / "index.html").exists()


def test_get_curriculum_json(server_env):
    _server, base, _ = server_env
    status, body = _request("GET", f"{base}/curriculum.json")
    assert status == 200
    data = json.loads(body)
    assert len(data["lessons"]) == 2


def test_exam_route_returns_blind_questions(server_env):
    _server, base, _ = server_env
    status, body = _post(f"{base}/api/exam", {"count": 5})
    assert status == 200
    questions = json.loads(body)["questions"]
    assert len(questions) == 5
    leaked = (
        "answer_index",
        "answer",
        "accepted",
        "solution",
        "reference_solution",
        "explanation",
        "source_annotations",
    )
    for q in questions:
        assert q["qid"]
        assert q["lesson_id"]
        assert q["type"] in ("mcq", "fill_blank", "code")
        assert q["question"]
        for key in leaked:
            assert key not in q


def test_exam_route_defaults_and_filters(server_env):
    _server, base, _ = server_env
    status, body = _post(f"{base}/api/exam", {})
    assert status == 200
    assert len(json.loads(body)["questions"]) == 5  # 默认 5 题
    status, body = _post(f"{base}/api/exam", {"count": 10, "lesson_ids": ["variables"]})
    assert status == 200
    questions = json.loads(body)["questions"]
    assert len(questions) == 3
    assert all(q["lesson_id"] == "variables" for q in questions)


def test_errors_routes_registered(server_env):
    _server, base, _ = server_env
    status, body = _request("GET", f"{base}/api/errors")
    assert status == 200
    assert json.loads(body) == {"entries": [], "open": 0, "total": 0}
    status, body = _post(f"{base}/api/errors/resolve", {"question_ref": "不存在的题"})
    assert status == 200
    assert json.loads(body) == {"ok": True, "resolved": 0}


def test_unknown_route_404(server_env):
    _server, base, _ = server_env
    status, body = _request("GET", f"{base}/nope")
    assert status == 404
    assert "未找到" in json.loads(body)["error"]
    status, body = _request("GET", f"{base}/api/ask")
    assert status == 404


# ---------------------------------------------------------------- 错误契约


def test_oversized_body_413(server_env):
    server, base, _ = server_env
    # 声明超大 Content-Length 但不发送 body：服务器在读取 body 之前就按
    # Content-Length 拒绝（返回 413）。真实 1MiB+1 的 body 在 Windows 上会
    # 触发客户端写入与服务端提前关闭之间的 TCP 竞态（连接被 RST），
    # 因此这里只声明长度，避免竞态，同时校验同一道 413 关卡。
    host, port = server.server_address
    conn = http.client.HTTPConnection(host, port, timeout=10)
    conn.putrequest("POST", "/api/ask")
    conn.putheader("Content-Type", "application/json")
    conn.putheader("Content-Length", str(1024 * 1024 + 1))
    conn.endheaders()
    resp = conn.getresponse()
    body = resp.read()
    conn.close()
    assert resp.status == 413
    assert "过大" in json.loads(body)["error"]


def test_malformed_json_400(server_env):
    _server, base, _ = server_env
    status, body = _request("POST", f"{base}/api/ask", raw_body=b"{not json")
    assert status == 400
    assert "JSON" in json.loads(body)["error"]


def test_missing_question_400(server_env):
    _server, base, _ = server_env
    status, body = _post(f"{base}/api/ask", {"question": ""})
    assert status == 400
    assert "question" in json.loads(body)["error"]


def test_llm_error_returns_500(server_env):
    server, base, _ = server_env

    def boom(messages):
        raise RuntimeError("模型挂了")

    server.ctx.chat_fn = boom
    status, body = _post(f"{base}/api/ask", {"question": "出问题"})
    assert status == 500
    assert "AI 服务调用失败" in json.loads(body)["error"]


def test_concurrent_requests(server_env):
    _server, base, _ = server_env

    def hit(_):
        status, _body = _post(f"{base}/api/health", {})
        return status

    with ThreadPoolExecutor(max_workers=8) as pool:
        statuses = list(pool.map(hit, range(32)))
    assert statuses == [200] * 32


# ---------------------------------------------------------------- retrieve_context


def test_retrieve_context_matches_cjk_bigrams(fixtures_dir):
    units = load_corpus(fixtures_dir / "corpus.jsonl")
    ctx = retrieve_context("什么是变量", units)
    assert "path=basics" in ctx
    assert "path=functions" not in ctx  # functions 单元不含 "变量"


def test_retrieve_context_matches_ascii_terms(fixtures_dir):
    units = load_corpus(fixtures_dir / "corpus.jsonl")
    ctx = retrieve_context("how to print count", units)
    assert "path=basics" in ctx
    assert "path=functions" in ctx  # print 命中函数单元


def test_retrieve_context_no_match(fixtures_dir):
    units = load_corpus(fixtures_dir / "corpus.jsonl")
    assert retrieve_context("zzzzqqqq", units) == "（语料中未找到相关单元）"


def test_retrieve_context_truncates_markdown(fixtures_dir):
    units = load_corpus(fixtures_dir / "corpus.jsonl")
    ctx = retrieve_context("变量", units, max_chars=10)
    markdown_part = ctx.split("\n", 1)[1]
    assert len(markdown_part) <= 10


def test_retrieve_context_top_k_limit(fixtures_dir):
    units = load_corpus(fixtures_dir / "corpus.jsonl")
    ctx = retrieve_context("print", units, k=1)
    assert ctx.count("### 单元") == 1


# ---------------------------------------------------------------- sanitize_history


def test_sanitize_history_limits_and_filters():
    out = sanitize_history([{"role": "user", "content": f"m{i}"} for i in range(15)])
    assert len(out) == 10

    out2 = sanitize_history(
        [
            {"role": "system", "content": "x"},
            {"role": "user", "content": 1},
            {"role": "assistant", "content": "ok"},
            "not a dict",
            {"role": "user", "content": "real"},
        ]
    )
    assert out2 == [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "real"}]
    assert sanitize_history("nope") == []

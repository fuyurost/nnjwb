"""大测验（4.6）：出题会话（隐藏用例剥离）、本地沙箱真实判题、综合审查、错误本联动。"""

import json
import threading
import urllib.error
import urllib.request

import pytest

from fake_llm_server import FAKE_CURRICULUM, FAKE_GRAND_EXAM_PROBLEMS, FAKE_GRAND_REVIEW
from nnjwb import server as server_mod
from nnjwb.corpus import load_corpus
from nnjwb.curriculum import validate_curriculum
from nnjwb.server import (
    ServerContext,
    _add_error,
    create_server,
    load_error_book,
    parse_install_suggestion,
    validate_grand_exam,
    validate_grand_review,
)
from nnjwb.template import render

# 能通过 FAKE_GRAND_EXAM_PROBLEMS p1（每行整数求和）全部隐藏用例的真实 Python 解答。
SUM_SOLUTION = (
    "import sys\n"
    "for line in sys.stdin:\n"
    "    line = line.strip()\n"
    "    if line:\n"
    "        print(sum(map(int, line.split())))\n"
)


def fake_chat(messages):
    """大测验出题 / 综合审查 / 环境建议按 marker 返回固定 JSON。

    综合审查按题目标题区分：闭包计数器（p1）→ pass（走错误本 resolve 路径），
    其余 → partial（走 _add_error 路径）。
    """
    system = messages[0]["content"]
    if "大测验命题" in system:
        return json.dumps({"problems": FAKE_GRAND_EXAM_PROBLEMS}, ensure_ascii=False)
    if "大测验综合审查" in system:
        user = messages[1]["content"] if len(messages) > 1 else ""
        review = json.loads(json.dumps(FAKE_GRAND_REVIEW))
        if "闭包计数器" in user:
            review["verdict"] = "pass"
            review["concept_feedback"] = [
                {"concept": "闭包", "status": "correct", "note": "状态记忆用对了"}
            ]
        return json.dumps(review, ensure_ascii=False)
    if "环境建议" in system:
        return json.dumps({"suggestion": "请安装 Node.js 18+（参考语料）"}, ensure_ascii=False)
    return "你好，有什么问题？"


@pytest.fixture
def grand_env(fixtures_dir, tmp_path):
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


def _post(url, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _start_grand(base, count=3):
    status, body = _post(f"{base}/api/grand-exam", {"count": count})
    assert status == 200, body
    return json.loads(body)


# ---------------------------------------------------------------- 校验器


def test_validate_grand_exam_accepts_fake():
    problems, errs = validate_grand_exam({"problems": FAKE_GRAND_EXAM_PROBLEMS})
    assert errs == []
    assert len(problems) == 2
    assert problems[0]["id"] == "p1"
    assert len(problems[0]["hidden_cases"]) == 4
    assert problems[1]["required_concept"] == "迭代器"


def test_validate_grand_exam_rejects():
    assert validate_grand_exam(None)[1]
    assert validate_grand_exam({"problems": []})[1]
    assert validate_grand_exam({"problems": [{"id": ""}]})[1]
    bad = json.loads(json.dumps(FAKE_GRAND_EXAM_PROBLEMS))
    bad[0]["hidden_cases"] = [{"input": "1", "expected": "2"}]  # 只 1 个隐藏用例
    assert validate_grand_exam({"problems": bad})[1]
    bad2 = json.loads(json.dumps(FAKE_GRAND_EXAM_PROBLEMS))
    bad2[0]["hidden_cases"][0]["expected"] = 3  # expected 非字符串
    assert validate_grand_exam({"problems": bad2})[1]


def test_validate_grand_review_accepts_fake():
    review, errs = validate_grand_review(FAKE_GRAND_REVIEW)
    assert errs == []
    assert review["verdict"] == "partial"
    assert len(review["annotations"]) == 2
    assert len(review["complexity"]) == 2
    assert review["concept_feedback"][0]["status"] == "wrong"


def test_validate_grand_review_rejects():
    assert validate_grand_review({"verdict": "maybe"})[1]
    assert validate_grand_review({"verdict": "pass", "annotations": []})[1]
    assert validate_grand_review({"verdict": "pass", "annotations": [{"line": 0, "type": "x"}], "complexity": []})[1]


def test_parse_install_suggestion():
    assert parse_install_suggestion('{"suggestion": "请安装 Node.js"}') == {"suggestion": "请安装 Node.js"}
    assert parse_install_suggestion("```json\n{\"suggestion\": \"x\"}\n```") == {"suggestion": "x"}
    assert parse_install_suggestion('{"suggestion": ""}') is None
    assert parse_install_suggestion("nope") is None


# ---------------------------------------------------------------- 出题会话


def test_grand_exam_create_strips_hidden_cases(grand_env):
    _server, base, tmp_path = grand_env
    payload = _start_grand(base, count=3)
    assert payload["session_id"]
    problems = payload["problems"]
    assert len(problems) == 2
    for p in problems:
        assert "hidden_cases" not in p
        assert p["id"] and p["title"] and p["task"]
        assert p["required_concept"] in ("闭包", "迭代器")
    # 服务端会话里保留隐藏用例（判题要用）。
    session = _server.grand_sessions[payload["session_id"]]
    assert len(session["problems"][0]["hidden_cases"]) == 4


def test_grand_exam_count_clamped_and_type_validated(grand_env):
    _server, base, _ = grand_env
    payload = _start_grand(base, count=5)  # 超出上限 → 钳制为 3（fake 仍返回 2 题）
    assert len(payload["problems"]) == 2
    status, body = _post(f"{base}/api/grand-exam", {"count": "3"})
    assert status == 400
    assert "count" in json.loads(body)["error"]


def test_grand_exam_concepts_from_error_book_first(grand_env):
    server, base, tmp_path = grand_env
    _add_error(tmp_path, "生成器表达式", "旧题", "课程练习")
    payload = _start_grand(base)
    # 出题消息携带错误本 open 概念（fake 只回固定题，这里验证消息组装）。
    calls = []
    original = server.ctx.chat_fn

    def spy(messages):
        calls.append(messages)
        return original(messages)

    server.ctx.chat_fn = spy
    _start_grand(base)
    assert calls
    user = calls[0][1]["content"]
    assert "生成器表达式" in user
    assert "必用知识点" in user
    assert "变量与赋值" in user  # 语料主题


def test_grand_exam_llm_error_returns_500(grand_env):
    server, base, _ = grand_env

    def boom(messages):
        raise RuntimeError("模型挂了")

    server.ctx.chat_fn = boom
    status, body = _post(f"{base}/api/grand-exam", {"count": 2})
    assert status == 500
    assert "AI 服务调用失败" in json.loads(body)["error"]


def test_grand_exam_retries_on_bad_llm_output(grand_env):
    server, base, _ = grand_env
    calls = []

    def flaky(messages):
        calls.append(messages)
        if len(calls) == 1:
            return "not json at all"
        return json.dumps({"problems": FAKE_GRAND_EXAM_PROBLEMS}, ensure_ascii=False)

    server.ctx.chat_fn = flaky
    payload = _start_grand(base)
    assert len(payload["problems"]) == 2
    assert len(calls) == 2
    assert "未通过校验" in calls[1][2]["content"]


# ---------------------------------------------------------------- 提交判题（真实沙箱）


def test_grand_exam_submit_verified_real_sandbox(grand_env):
    server, base, tmp_path = grand_env
    # 预置一条同概念（闭包）旧错误，验证 p1 pass 会解析它。
    _add_error(tmp_path, "闭包", "旧题 变量与赋值", "课程练习")
    payload = _start_grand(base, count=3)
    session_id = payload["session_id"]
    status, body = _post(
        f"{base}/api/grand-exam/submit",
        {
            "session_id": session_id,
            "solutions": [
                {"problem_id": "p1", "language": "python", "code": SUM_SOLUTION},
                {"problem_id": "p2", "language": "python", "code": SUM_SOLUTION},
            ],
        },
    )
    assert status == 200, body
    results = json.loads(body)["results"]
    assert len(results) == 2
    by_id = {r["problem_id"]: r for r in results}

    # p1：真实运行 4/4 通过 → score 100，verified，不封顶。
    p1 = by_id["p1"]
    assert p1["run_status"] == "verified"
    assert p1["capped"] is False
    assert p1["score"] == 100
    assert [c["status"] for c in p1["case_results"]] == ["pass"] * 4
    assert p1["case_results"][0]["input"] == "1 2 3\n"
    assert p1["case_results"][0]["expected"] == "6"
    assert p1["review"]["verdict"] == "pass"
    assert p1["review"]["annotations"] and p1["review"]["complexity"]
    assert p1["review"]["solution"]

    # p2：求和解答对"正整数计数"全部判错 → score 0，review 为 partial。
    p2 = by_id["p2"]
    assert p2["run_status"] == "verified"
    assert p2["score"] == 0
    assert [c["status"] for c in p2["case_results"]] == ["fail"] * 3
    assert p2["review"]["verdict"] == "partial"

    # 错误本：p1 pass → 闭包旧记录 resolved；p2 partial → 新增迭代器（source=大测验）。
    entries = load_error_book(tmp_path)
    by_ref = {e["question_ref"]: e for e in entries}
    assert by_ref["旧题 变量与赋值"]["status"] == "resolved"
    assert by_ref["迭代器逐行计数"]["status"] == "open"
    assert by_ref["迭代器逐行计数"]["source"] == "大测验"
    assert by_ref["迭代器逐行计数"]["concept"] == "迭代器"


def test_grand_exam_submit_unverified_capped(grand_env, monkeypatch):
    server, base, tmp_path = grand_env
    payload = _start_grand(base)
    session_id = payload["session_id"]

    def all_unavailable(language, code, cases):
        return [
            {"input": c.get("input", ""), "expected": c.get("expected", ""),
             "status": "unavailable", "output": "", "error": "未找到运行环境"}
            for c in cases
        ]

    monkeypatch.setattr(server_mod, "run_cases", all_unavailable)
    status, body = _post(
        f"{base}/api/grand-exam/submit",
        {
            "session_id": session_id,
            "solutions": [{"problem_id": "p1", "language": "javascript", "code": "console.log(1)"}],
        },
    )
    assert status == 200, body
    result = json.loads(body)["results"][0]
    assert result["run_status"] == "unverified"
    assert result["capped"] is True
    assert result["label"] == "未验证运行"
    # 静态审查 partial → 50 分；可运行性按满分 50% 赋分 → min(50, 50) = 50。
    assert result["score"] == 50
    assert all(c["status"] == "unavailable" for c in result["case_results"])
    assert result["install_suggestion"] == "请安装 Node.js 18+（参考语料）"
    # 未验证不产生错误本条目（verdict pass 只解析旧记录，不新增）。
    assert load_error_book(tmp_path) == []


def test_grand_exam_submit_unverified_fail_verdict_scores_zero(grand_env, monkeypatch):
    server, base, _ = grand_env
    payload = _start_grand(base)
    session_id = payload["session_id"]

    def all_unavailable(language, code, cases):
        return [{"input": "", "expected": "", "status": "unavailable", "output": "", "error": "x"} for _ in cases]

    monkeypatch.setattr(server_mod, "run_cases", all_unavailable)

    def fail_chat(messages):
        system = messages[0]["content"]
        if "大测验综合审查" in system:
            review = json.loads(json.dumps(FAKE_GRAND_REVIEW))
            review["verdict"] = "fail"
            return json.dumps(review, ensure_ascii=False)
        return fake_chat(messages)

    server.ctx.chat_fn = fail_chat
    status, body = _post(
        f"{base}/api/grand-exam/submit",
        {
            "session_id": session_id,
            "solutions": [{"problem_id": "p2", "language": "rust", "code": "fn main() {}"}],
        },
    )
    assert status == 200, body
    result = json.loads(body)["results"][0]
    assert result["run_status"] == "unverified"
    # 静态审查 fail → 0 分，封顶 50 后仍为 0。
    assert result["score"] == 0


# ---------------------------------------------------------------- 提交校验 / 错误路径


def test_grand_exam_submit_unknown_session(grand_env):
    _server, base, _ = grand_env
    status, body = _post(
        f"{base}/api/grand-exam/submit",
        {"session_id": "nope", "solutions": [{"problem_id": "p1", "language": "python", "code": "x"}]},
    )
    assert status == 404
    assert "会话" in json.loads(body)["error"]


def test_grand_exam_submit_validation(grand_env):
    _server, base, _ = grand_env
    payload = _start_grand(base)
    session_id = payload["session_id"]

    status, body = _post(f"{base}/api/grand-exam/submit", {"solutions": []})
    assert status == 400
    assert "session_id" in json.loads(body)["error"]

    status, body = _post(f"{base}/api/grand-exam/submit", {"session_id": session_id, "solutions": "x"})
    assert status == 400
    assert "solutions" in json.loads(body)["error"]

    status, body = _post(
        f"{base}/api/grand-exam/submit",
        {"session_id": session_id, "solutions": [{"problem_id": "p9", "language": "python", "code": "x"}]},
    )
    assert status == 404
    assert "p9" in json.loads(body)["error"]

    status, body = _post(
        f"{base}/api/grand-exam/submit",
        {"session_id": session_id, "solutions": [{"problem_id": "p1", "language": "python", "code": "  "}]},
    )
    assert status == 400
    assert "code" in json.loads(body)["error"]

    status, body = _post(
        f"{base}/api/grand-exam/submit",
        {"session_id": session_id, "solutions": [{"problem_id": "p1", "language": "", "code": "x"}]},
    )
    assert status == 400
    assert "language" in json.loads(body)["error"]


def test_grand_exam_submit_review_retry_on_bad_output(grand_env):
    server, base, _ = grand_env
    payload = _start_grand(base)
    session_id = payload["session_id"]
    calls = []

    def flaky_review(messages):
        system = messages[0]["content"]
        if "大测验综合审查" in system:
            calls.append(messages)
            if len(calls) == 1:
                return '{"verdict": "partial", "annotations": []}'
            return json.dumps(FAKE_GRAND_REVIEW, ensure_ascii=False)
        return fake_chat(messages)

    server.ctx.chat_fn = flaky_review
    status, body = _post(
        f"{base}/api/grand-exam/submit",
        {
            "session_id": session_id,
            "solutions": [{"problem_id": "p2", "language": "python", "code": SUM_SOLUTION}],
        },
    )
    assert status == 200, body
    assert len(calls) == 2
    assert "未通过校验" in calls[1][2]["content"]

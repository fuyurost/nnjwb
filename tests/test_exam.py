"""考试会话 + 错题本：盲答清洗、跨课采样、提交批改、error-book 持久化与解析。"""

import json
import threading
import urllib.error
import urllib.request

import pytest

from fake_llm_server import FAKE_CURRICULUM
from nnjwb.corpus import load_corpus
from nnjwb.curriculum import validate_curriculum
from nnjwb.server import (
    ServerContext,
    _add_error,
    _resolve_concept,
    _resolve_question,
    _sample_exam_questions,
    create_server,
    load_error_book,
    parse_concept_result,
    parse_exam_result,
)
from nnjwb.template import render

EXAM_RESULTS = {
    "results": [
        {
            "qid": "Q1",
            "verdict": "correct",
            "solution": "思路正确：变量是给对象起的名字（来源：basics#变量与赋值）。",
            "concept": "闭包",
            "concept_explanation": "外层函数返回内层函数，内层记住外层变量。",
        },
        {
            "qid": "Q2",
            "verdict": "wrong",
            "solution": "正确思路：迭代器按需逐个取值（来源：functions#函数）。你的答案混淆了迭代器与可迭代对象。",
            "concept": "闭包",
            "concept_explanation": "外层函数返回内层函数，内层记住外层变量。",
        },
        {
            "qid": "Q3",
            "verdict": "partial",
            "solution": "思路部分正确，缺少对默认参数的说明（来源：functions#函数）。",
            "concept": "迭代器",
            "concept_explanation": "一次吐一个元素的取数器。",
        },
    ],
    "stats": [
        {
            "concept": "闭包",
            "wrong_count": 1,
            "total": 2,
            "percent": 50,
            "question_refs": ["Q1 变量与赋值", "Q2 变量与赋值"],
        },
        {
            "concept": "迭代器",
            "wrong_count": 1,
            "total": 1,
            "percent": 100,
            "question_refs": ["Q3 函数"],
        },
    ],
}


def fake_chat(messages):
    """考试批改 / 概念提取按 marker 返回固定 JSON，其余返回纯文本。"""
    system = messages[0]["content"]
    if "考试批改" in system:
        return json.dumps(EXAM_RESULTS, ensure_ascii=False)
    if "概念提取" in system:
        return json.dumps({"concept": "闭包"}, ensure_ascii=False)
    return "你好，有什么问题？"


@pytest.fixture
def exam_env(fixtures_dir, tmp_path):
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
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


# ---------------------------------------------------------------- 盲答清洗


def test_sample_questions_blind_no_answer_fields():
    curriculum, errors = validate_curriculum(json.loads(json.dumps(FAKE_CURRICULUM)))
    assert errors == []
    questions = _sample_exam_questions(curriculum, 5)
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
        assert q["qid"].startswith("Q")
        assert q["lesson_id"]
        assert q["type"] in ("mcq", "fill_blank", "code")
        assert q["question"]
        for key in leaked:
            assert key not in q
    mcq = [q for q in questions if q["type"] == "mcq"]
    assert mcq and all("options" in q and len(q["options"]) == 4 for q in mcq)


def test_sample_questions_round_robin_across_lessons():
    curriculum, errors = validate_curriculum(json.loads(json.dumps(FAKE_CURRICULUM)))
    assert errors == []
    questions = _sample_exam_questions(curriculum, 5)
    lesson_ids = [q["lesson_id"] for q in questions]
    assert len(set(lesson_ids)) == 2  # 两课交替取样
    assert lesson_ids[0] == "variables"
    assert lesson_ids[1] == "functions"


def test_sample_questions_count_clamp_and_filter():
    curriculum, errors = validate_curriculum(json.loads(json.dumps(FAKE_CURRICULUM)))
    assert errors == []
    assert len(_sample_exam_questions(curriculum, 999)) == 6  # 全部练习
    assert len(_sample_exam_questions(curriculum, 0)) == 1  # 下限钳制
    only = _sample_exam_questions(curriculum, 10, lesson_ids=["variables"])
    assert len(only) == 3
    assert all(q["lesson_id"] == "variables" for q in only)
    none = _sample_exam_questions(curriculum, 5, lesson_ids=["nope"])
    assert none == []


# ---------------------------------------------------------------- 批改解析


def test_parse_exam_result_valid():
    parsed = parse_exam_result(json.dumps(EXAM_RESULTS, ensure_ascii=False))
    assert parsed is not None
    assert len(parsed["results"]) == 3
    assert parsed["results"][0]["verdict"] == "correct"
    assert parsed["results"][1]["concept"] == "闭包"
    assert parsed["stats"][0]["percent"] == 50
    assert parsed["stats"][0]["question_refs"] == ["Q1 变量与赋值", "Q2 变量与赋值"]


def test_parse_exam_result_invalid():
    assert parse_exam_result("not json") is None
    assert parse_exam_result('{"results": []}') is None
    assert parse_exam_result('{"results": [{"qid": "Q1", "verdict": "maybe"}]}') is None
    assert parse_exam_result('{"results": [{"verdict": "wrong"}]}') is None  # 缺 qid
    fenced = "```json\n" + json.dumps(EXAM_RESULTS, ensure_ascii=False) + "\n```"
    assert parse_exam_result(fenced) is not None  # 围栏容错


def test_parse_concept_result():
    assert parse_concept_result('{"concept": "闭包"}') == "闭包"
    assert parse_concept_result('```json\n{"concept": "迭代器"}\n```') == "迭代器"
    assert parse_concept_result("nope") is None
    assert parse_concept_result('{"concept": ""}') is None


# ---------------------------------------------------------------- 提交流程（真实 HTTP）


def test_exam_submit_persists_session_and_errorbook(exam_env):
    server, base, tmp_path = exam_env
    status, body = _post(f"{base}/api/exam", {"count": 3})
    assert status == 200
    questions = json.loads(body)["questions"]
    assert [q["qid"] for q in questions] == ["Q1", "Q2", "Q3"]

    # 预置一条同概念（闭包）旧错误，验证 correct 结果会解析它。
    _add_error(tmp_path, "闭包", "旧题 变量与赋值", "课程练习")

    status, body = _post(
        f"{base}/api/exam/submit",
        {
            "questions": questions,
            "answers": [
                {"qid": "Q1", "answer": "x = 1"},
                {"qid": "Q2", "answer": "for x in it"},
                {"qid": "Q3", "answer": "def f(): pass"},
            ],
        },
    )
    assert status == 200
    payload = json.loads(body)
    assert len(payload["results"]) == 3
    assert payload["stats"][0]["concept"] == "闭包"

    # 会话记录落盘（含完整 request / results / stats）
    sessions = sorted((tmp_path / "sessions").glob("exam-*.json"))
    assert len(sessions) == 1
    log = json.loads(sessions[0].read_text(encoding="utf-8"))
    assert log["results"][0]["qid"] == "Q1"
    assert log["request"]["answers"][1] == {"qid": "Q2", "answer": "for x in it"}
    assert log["stats"][0]["percent"] == 50

    # 错题本：Q2 wrong（闭包）+ Q3 partial（迭代器）新增；Q1 correct 解析同概念旧记录
    entries = load_error_book(tmp_path)
    concepts = [e["concept"] for e in entries]
    assert concepts.count("闭包") == 2
    assert concepts.count("迭代器") == 1
    by_ref = {e["question_ref"]: e for e in entries}
    # count=3 轮转取样：Q1=variables, Q2=functions, Q3=variables
    assert by_ref["Q2 函数"]["status"] == "open"
    assert by_ref["Q2 函数"]["source"] == "exam"
    assert by_ref["Q3 变量与赋值"]["status"] == "open"
    assert by_ref["旧题 变量与赋值"]["status"] == "resolved"
    assert by_ref["旧题 变量与赋值"]["resolved_at"]


def test_exam_submit_missing_answer_uses_empty(exam_env):
    _server, base, tmp_path = exam_env
    status, body = _post(f"{base}/api/exam", {"count": 3})
    questions = json.loads(body)["questions"]
    status, body = _post(
        f"{base}/api/exam/submit",
        {"questions": questions, "answers": [{"qid": "Q2", "answer": "只答了 Q2"}]},
    )
    assert status == 200
    log = json.loads(
        sorted((tmp_path / "sessions").glob("exam-*.json"))[0].read_text(encoding="utf-8")
    )
    answers = {a["qid"]: a["answer"] for a in log["request"]["answers"]}
    assert answers["Q1"] == ""
    assert answers["Q3"] == ""


def test_exam_submit_validation(exam_env):
    _server, base, _ = exam_env
    status, body = _post(f"{base}/api/exam/submit", {"answers": []})
    assert status == 400
    assert "questions" in json.loads(body)["error"]
    status, body = _post(
        f"{base}/api/exam/submit", {"questions": [{"qid": "Q1", "question": "q"}], "answers": "nope"}
    )
    assert status == 400
    status, body = _post(
        f"{base}/api/exam/submit",
        {"questions": [{"qid": "Q1", "question": "q"}], "answers": [{"qid": "Q1", "answer": 42}]},
    )
    assert status == 400
    assert "answer" in json.loads(body)["error"]


def test_exam_invalid_count(exam_env):
    _server, base, _ = exam_env
    for bad in (0, 11, "5", True, []):
        status, body = _post(f"{base}/api/exam", {"count": bad})
        assert status == 400, bad
        assert "count" in json.loads(body)["error"]
    status, body = _post(f"{base}/api/exam", {"count": 5, "lesson_ids": ["不存在的课"]})
    assert status == 400
    assert "lesson_ids" in json.loads(body)["error"]


def test_exam_llm_error_returns_500(exam_env):
    server, base, _ = exam_env

    def boom(messages):
        raise RuntimeError("模型挂了")

    server.ctx.chat_fn = boom
    status, body = _post(f"{base}/api/exam", {"count": 3})
    questions = json.loads(body)["questions"]
    status, body = _post(
        f"{base}/api/exam/submit",
        {"questions": questions, "answers": [{"qid": "Q1", "answer": "x"}]},
    )
    assert status == 500
    assert "AI 服务调用失败" in json.loads(body)["error"]


def test_exam_submit_retries_on_bad_llm_output(exam_env):
    server, base, _ = exam_env
    calls = []

    def flaky(messages):
        calls.append(messages)
        if len(calls) == 1:
            return "not json at all"
        return json.dumps(EXAM_RESULTS, ensure_ascii=False)

    server.ctx.chat_fn = flaky
    status, body = _post(f"{base}/api/exam", {"count": 3})
    questions = json.loads(body)["questions"]
    status, body = _post(
        f"{base}/api/exam/submit",
        {"questions": questions, "answers": [{"qid": "Q1", "answer": "x"}]},
    )
    assert status == 200
    assert len(calls) == 2
    # 重试轮追加了第三条 user 消息（修正指令）
    assert "未通过校验" in calls[1][2]["content"]


# ---------------------------------------------------------------- /api/errors 端点


def test_errors_post_get_resolve(exam_env):
    _server, base, tmp_path = exam_env
    status, body = _post(
        f"{base}/api/errors",
        {"question": "什么是闭包？", "answer": "不知道", "explanation": "解析文本"},
    )
    assert status == 200
    assert json.loads(body)["concept"] == "闭包"

    status, body = _post(
        f"{base}/api/errors",
        {"question": "复习题：迭代器？", "answer": "写错了", "source": "滚动复习"},
    )
    assert status == 200

    with urllib.request.urlopen(f"{base}/api/errors", timeout=10) as resp:
        data = json.loads(resp.read())
    assert data["total"] == 2
    assert data["open"] == 2
    by_q = {e["question_ref"]: e for e in data["entries"]}
    assert by_q["什么是闭包？"]["source"] == "课程练习"
    assert by_q["复习题：迭代器？"]["source"] == "滚动复习"
    assert all(e["status"] == "open" for e in data["entries"])

    # 按题目文本解析（复习答对）
    status, body = _post(f"{base}/api/errors/resolve", {"question_ref": "什么是闭包？"})
    assert status == 200
    assert json.loads(body)["resolved"] == 1
    with urllib.request.urlopen(f"{base}/api/errors", timeout=10) as resp:
        data = json.loads(resp.read())
    assert data["open"] == 1
    statuses = {e["question_ref"]: e["status"] for e in data["entries"]}
    assert statuses["什么是闭包？"] == "resolved"
    assert statuses["复习题：迭代器？"] == "open"

    # 错题本文件真实落盘
    entries = load_error_book(tmp_path)
    assert len(entries) == 2
    assert entries[0]["created_at"]


def test_errors_endpoint_validation(exam_env):
    _server, base, _ = exam_env
    status, body = _post(f"{base}/api/errors", {"question": "", "answer": "a"})
    assert status == 400
    status, body = _post(f"{base}/api/errors", {"question": "q", "answer": "a", "explanation": 1})
    assert status == 400
    status, body = _post(f"{base}/api/errors", {"question": "q"})
    assert status == 400
    status, body = _post(f"{base}/api/errors/resolve", {"question_ref": "  "})
    assert status == 400


def test_errors_concept_llm_failure_500(exam_env):
    server, base, _ = exam_env

    def boom(messages):
        raise RuntimeError("模型挂了")

    server.ctx.chat_fn = boom
    status, body = _post(f"{base}/api/errors", {"question": "q", "answer": "a"})
    assert status == 500
    assert "AI 服务调用失败" in json.loads(body)["error"]


# ---------------------------------------------------------------- 模块级解析工具


def test_resolve_helpers():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        _add_error(out, "闭包", "题A", "考试")
        _add_error(out, "闭包", "题B", "课程练习")
        _add_error(out, "迭代器", "题C", "考试")
        assert _resolve_concept(out, "闭包") == 2
        entries = load_error_book(out)
        assert all(e["status"] == "resolved" for e in entries if e["concept"] == "闭包")
        assert [e for e in entries if e["concept"] == "迭代器"][0]["status"] == "open"
        assert _resolve_question(out, "题C") == 1
        assert load_error_book(out)[-1]["status"] == "resolved"

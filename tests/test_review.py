"""review.py：交互式审阅流程 + 4.2 批注式代码审查（_detect_language / validate_review_result / /api/review）。"""

import copy
import json
import threading
import urllib.error
import urllib.request

import pytest

from conftest import FakePrompter
from fake_llm_server import FAKE_CURRICULUM, FAKE_REVIEW_RESULT
from nnjwb import review as review_mod
from nnjwb.corpus import load_corpus
from nnjwb.curriculum import resolve_lesson_refs, validate_curriculum
from nnjwb.server import (
    ServerContext,
    _detect_language,
    create_server,
    validate_review_result,
)
from nnjwb.template import render

SAVE = review_mod.SAVE_AND_EXIT
ABANDON = review_mod.ABANDON_AND_EXIT
BROWSE = review_mod.MENU_BROWSE
REGENERATE = review_mod.MENU_REGENERATE
BACK = review_mod.MENU_BACK

EDIT = review_mod.STEP_ACTION_EDIT
DELETE = review_mod.STEP_ACTION_DELETE


def curriculum():
    return copy.deepcopy(FAKE_CURRICULUM)


def lesson_labels(lesson):
    return [review_mod._step_label(i, s) for i, s in enumerate(lesson["steps"])] + [BACK]


def lesson1_label(lesson):
    n_steps = len(lesson["steps"])
    n_ex = sum(1 for s in lesson["steps"] if s.get("kind") == "exercise")
    return f"1. {lesson['title']}（{n_steps} 步 · {n_ex} 练习）"


def _noop_chat(messages):
    raise AssertionError("本测试不应调用 chat")


# ---------------------------------------------------------------- 编辑 mcq


def test_edit_mcq_answer_index_valid_and_reask(tmp_path, capsys):
    work = curriculum()
    lesson = work["lessons"][0]
    labels = lesson_labels(lesson)
    mcq_label = review_mod._step_label(2, lesson["steps"][2])
    prompter = FakePrompter(
        [
            lesson1_label(lesson),
            BROWSE,
            mcq_label,
            EDIT,
            "9",      # 非法 → 报错重问
            "2",      # 合法
            "A", "B", "C", "D",
            BACK,     # 步骤操作 → 返回
            BACK,     # 步骤选择 → 返回
            BACK,     # 课程菜单 → 返回
            SAVE,
        ]
    )
    result = review_mod.review_curriculum(prompter, work, [], _noop_chat)
    out = capsys.readouterr().out
    assert result is not None
    assert "answer_index 必须是 0-3 的整数" in out
    step = result["lessons"][0]["steps"][2]
    assert step["answer_index"] == 2
    assert step["options"] == ["A", "B", "C", "D"]


# ---------------------------------------------------------------- 删除步骤


def test_delete_step_refused_when_breaking_min_constraints(tmp_path, capsys):
    work = curriculum()
    lesson = work["lessons"][0]
    labels = lesson_labels(lesson)
    mcq_label = review_mod._step_label(2, lesson["steps"][2])  # 删掉后练习 3→2
    prompter = FakePrompter(
        [
            lesson1_label(lesson),
            BROWSE,
            mcq_label,
            DELETE,   # 被拒绝
            BACK,     # 步骤操作 → 返回
            BACK,     # 步骤选择 → 返回
            BACK,     # 课程菜单 → 返回
            SAVE,
        ]
    )
    result = review_mod.review_curriculum(prompter, work, [], _noop_chat)
    out = capsys.readouterr().out
    assert "无法删除" in out
    assert len(result["lessons"][0]["steps"]) == 5  # 原样保留


def test_delete_step_refused_when_teach_below_two(tmp_path, capsys):
    work = curriculum()
    lesson = work["lessons"][0]
    labels = lesson_labels(lesson)
    teach_label = review_mod._step_label(0, lesson["steps"][0])  # teach 2→1
    prompter = FakePrompter(
        [
            lesson1_label(lesson),
            BROWSE,
            teach_label,
            DELETE,
            BACK, BACK, BACK,
            SAVE,
        ]
    )
    result = review_mod.review_curriculum(prompter, work, [], _noop_chat)
    out = capsys.readouterr().out
    assert "teach 步将低于 2" in out
    assert len(result["lessons"][0]["steps"]) == 5


def test_delete_step_accepted_when_safe(tmp_path, capsys):
    work = curriculum()
    lesson = work["lessons"][0]
    lesson["steps"].append({"kind": "teach", "markdown": "附加教学步骤"})
    lesson["steps"].append(
        {
            "kind": "exercise",
            "type": "mcq",
            "question": "附加题？",
            "options": ["1", "2", "3", "4"],
            "answer_index": 0,
            "explanation": "附加解析",
        }
    )  # 3 teach + 4 练习 = 7 步
    labels = lesson_labels(lesson)
    extra_mcq_label = review_mod._step_label(6, lesson["steps"][6])
    prompter = FakePrompter(
        [
            lesson1_label(lesson),
            BROWSE,
            extra_mcq_label,
            DELETE,
            True,   # 确认删除
            BACK, BACK, BACK,
            SAVE,
        ]
    )
    result = review_mod.review_curriculum(prompter, work, [], _noop_chat)
    out = capsys.readouterr().out
    assert "无法删除" not in out
    steps = result["lessons"][0]["steps"]
    assert len(steps) == 6
    assert all(s.get("question") != "附加题？" for s in steps)
    # 删除后仍合法
    _validated, errors = validate_curriculum(result)
    assert errors == []


# ---------------------------------------------------------------- 重新生成


REPLACEMENT_LESSON = {
    "id": "variables",
    "title": "变量与赋值（新版）",
    "summary": "重新生成的课程内容。",
    "corpus_refs": ["basics"],
    "steps": [
        {"kind": "teach", "markdown": "新教学第一步。"},
        {"kind": "teach", "markdown": "新教学第二步。"},
        {
            "kind": "exercise",
            "type": "mcq",
            "question": "新题一？",
            "options": ["1", "2", "3", "4"],
            "answer_index": 0,
            "explanation": "解析一。",
        },
        {"kind": "exercise", "type": "fill_blank", "question": "补全 ___", "answer": "x", "explanation": "解析二。"},
        {"kind": "exercise", "type": "code", "question": "写代码", "starter_code": "", "solution": "s = 1", "explanation": "解析三。"},
    ],
}


def test_regenerate_lesson_same_id(fixtures_dir, tmp_path, capsys):
    seen = []

    def fake_chat(messages):
        seen.append(messages)
        return json.dumps(REPLACEMENT_LESSON, ensure_ascii=False)

    units = load_corpus(fixtures_dir / "corpus.jsonl")
    work = curriculum()
    resolve_lesson_refs(work["lessons"][0], units)  # 真实审阅流程会先解析 references
    lesson = work["lessons"][0]
    prompter = FakePrompter(
        [
            lesson1_label(lesson),
            REGENERATE,
            BACK,
            SAVE,
        ]
    )
    result = review_mod.review_curriculum(prompter, work, units, fake_chat)
    out = capsys.readouterr().out
    assert result is not None
    assert "已重新生成「变量与赋值（新版）」" in out
    new_lesson = result["lessons"][0]
    assert new_lesson["id"] == "variables"  # id 保持不变（进度稳定）
    assert new_lesson["title"] == "变量与赋值（新版）"
    assert new_lesson["references"][0]["path"] == "basics"
    # 消息里带了原课渲染文本与语料引用
    content = seen[0][1]["content"]
    assert "当前课程内容" in content
    assert "变量是给对象起的名字" in content
    assert "相关语料引用" in content
    # 替换后整个课程仍然合法
    _validated, errors = validate_curriculum(result)
    assert errors == []


def test_regenerate_retry_after_validation_errors(fixtures_dir, tmp_path, capsys):
    calls = {"n": 0}

    def fake_chat(messages):
        calls["n"] += 1
        if calls["n"] <= 2:
            return "not json at all"
        return json.dumps(REPLACEMENT_LESSON, ensure_ascii=False)

    units = load_corpus(fixtures_dir / "corpus.jsonl")
    work = curriculum()
    resolve_lesson_refs(work["lessons"][0], units)
    lesson = work["lessons"][0]
    prompter = FakePrompter(
        [
            lesson1_label(lesson),
            REGENERATE,   # 前两次失败 → 显示错误 → 询问重试
            "重试",        # 第 3 次成功
            BACK,
            SAVE,
        ]
    )
    result = review_mod.review_curriculum(prompter, work, units, fake_chat)
    out = capsys.readouterr().out
    assert "重新生成未通过校验" in out
    assert result["lessons"][0]["title"] == "变量与赋值（新版）"


# ---------------------------------------------------------------- 保存校验 / 放弃


def test_save_validates_and_refuses_on_errors(tmp_path, capsys):
    work = curriculum()
    work["lessons"][0]["summary"] = "x" * 201  # 非法状态
    prompter = FakePrompter(
        [
            SAVE,    # 校验失败 → 拒绝保存
            ABANDON,  # 放弃退出
        ]
    )
    result = review_mod.review_curriculum(prompter, work, [], _noop_chat)
    out = capsys.readouterr().out
    assert result is None
    assert "大纲未通过校验，未保存" in out
    assert "summary" in out


def test_abandon_returns_none(tmp_path):
    prompter = FakePrompter([ABANDON])
    result = review_mod.review_curriculum(prompter, curriculum(), [], _noop_chat)
    assert result is None


def test_interrupt_returns_none(tmp_path):
    prompter = FakePrompter([""])
    result = review_mod.review_curriculum(prompter, curriculum(), [], _noop_chat)
    assert result is None


def test_review_does_not_mutate_input(tmp_path):
    work = curriculum()
    original = json.dumps(work, ensure_ascii=False)
    lesson = work["lessons"][0]
    prompter = FakePrompter(
        [
            lesson1_label(lesson),
            review_mod.MENU_SUMMARY,
            "新概述",
            BACK,
            SAVE,
        ]
    )
    result = review_mod.review_curriculum(prompter, work, [], _noop_chat)
    assert result["lessons"][0]["summary"] == "新概述"
    assert json.dumps(work, ensure_ascii=False) == original  # 原对象未被修改


# ---------------------------------------------------------------- 4.2 批注式代码审查


def test_detect_language_python():
    assert _detect_language("def foo():\n    print(1)") == "python"
    assert _detect_language("import os\nprint('hi')") == "python"
    assert _detect_language("import os\nimport sys\n") == "python"


def test_detect_language_go():
    assert _detect_language("package main\n\nfunc main() {}") == "go"
    assert _detect_language("package main") == "go"


def test_detect_language_rust():
    assert _detect_language("fn main() {\n    println!(\"hi\");\n}") == "rust"


def test_detect_language_java():
    code = "public class Main {\n    public static void main(String[] a) { System.out.println(1); }\n}"
    assert _detect_language(code) == "java"


def test_detect_language_cpp():
    assert _detect_language("#include <iostream>\nint main() { return 0; }") == "cpp"
    assert _detect_language("int main() { return 0; }") == "cpp"


def test_detect_language_javascript():
    assert _detect_language("const x = [1, 2];\nconst y = x.map(v => v * 2);") == "javascript"
    assert _detect_language("const f = () => 1;") == "javascript"


def test_detect_language_unknown():
    assert _detect_language("???") == "unknown"
    assert _detect_language("") == "unknown"
    assert _detect_language(None) == "unknown"


def test_detect_language_fence_hint_wins():
    assert _detect_language("```python\ndef f():\n    pass\n```") == "python"
    assert _detect_language("```js\nconst a = 1;\n```") == "javascript"
    # 未知围栏语言回退到关键字规则
    assert _detect_language("```weird\n???\n```") == "unknown"


# ---------------------------------------------------------------- validate_review_result


def _valid_review():
    return {
        "annotations": [
            {
                "line": 1,
                "type": "error",
                "title": "标题",
                "text": "具象解释" * 20,
                "concrete_explanation": "具体解释",
                "doc_ref": "basics#变量",
            }
        ],
        "fixed_code": "print(1)  # [修正点 1] 修正",
        "complexity": [
            {"scale": "1 万条", "ops": "10^4 次", "time": "约 1 秒"},
            {"scale": "100 万条", "ops": "10^8 次", "time": "约 100 秒"},
        ],
    }


def test_validate_review_result_valid():
    review, errs = validate_review_result(_valid_review())
    assert errs == []
    assert review["annotations"][0]["line"] == 1
    assert review["annotations"][0]["type"] == "error"
    assert review["fixed_code"]
    assert len(review["complexity"]) == 2


def test_validate_review_result_missing_annotations():
    data = _valid_review()
    del data["annotations"]
    _review, errs = validate_review_result(data)
    assert errs and any("annotations" in e for e in errs)
    data2 = _valid_review()
    data2["annotations"] = []
    _review, errs = validate_review_result(data2)
    assert errs and any("annotations" in e for e in errs)


def test_validate_review_result_bad_type():
    data = _valid_review()
    data["annotations"][0]["type"] = "warning"
    _review, errs = validate_review_result(data)
    assert errs and any("type" in e for e in errs)


def test_validate_review_result_line_below_one():
    data = _valid_review()
    data["annotations"][0]["line"] = 0
    _review, errs = validate_review_result(data)
    assert errs and any("line" in e for e in errs)
    data["annotations"][0]["line"] = "1"
    _review, errs = validate_review_result(data)
    assert errs and any("line" in e for e in errs)


def test_validate_review_result_empty_fixed_code():
    data = _valid_review()
    data["fixed_code"] = ""
    _review, errs = validate_review_result(data)
    assert errs and any("fixed_code" in e for e in errs)
    data["fixed_code"] = "   "
    _review, errs = validate_review_result(data)
    assert errs and any("fixed_code" in e for e in errs)


def test_validate_review_result_missing_text_fields():
    data = _valid_review()
    data["annotations"][0]["concrete_explanation"] = ""
    _review, errs = validate_review_result(data)
    assert errs and any("concrete_explanation" in e for e in errs)


def test_validate_review_result_bad_complexity():
    data = _valid_review()
    data["complexity"] = [{"scale": "1 万条", "ops": "10^4 次"}]  # 缺 time 且只有一档
    _review, errs = validate_review_result(data)
    assert errs and any("complexity" in e for e in errs)
    data2 = _valid_review()
    data2["complexity"] = "太多"  # 非数组
    _review, errs = validate_review_result(data2)
    assert errs and any("complexity" in e for e in errs)


def test_validate_review_result_doc_ref_null_ok_nonstr_bad():
    data = _valid_review()
    data["annotations"][0]["doc_ref"] = None
    review, errs = validate_review_result(data)
    assert errs == []
    assert review["annotations"][0]["doc_ref"] is None
    data["annotations"][0]["doc_ref"] = 123
    _review, errs = validate_review_result(data)
    assert errs and any("doc_ref" in e for e in errs)


def test_validate_review_result_not_object():
    _review, errs = validate_review_result("nope")
    assert errs
    _review, errs = validate_review_result(None)
    assert errs


# ---------------------------------------------------------------- /api/review handler


def _review_chat(messages):
    """按 system 标记返回固定合法审查 JSON；断言消息确实携带审查标记。"""
    system = messages[0]["content"]
    assert "代码审查批注" in system
    return json.dumps(FAKE_REVIEW_RESULT, ensure_ascii=False)


@pytest.fixture
def review_server_env(fixtures_dir, tmp_path):
    units = load_corpus(fixtures_dir / "corpus.jsonl")
    curriculum, errors = validate_curriculum(json.loads(json.dumps(FAKE_CURRICULUM)))
    assert errors == []
    render(curriculum, tmp_path)
    ctx = ServerContext(curriculum=curriculum, units=units, chat_fn=_review_chat)
    server = create_server("127.0.0.1", 0, tmp_path, ctx)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    yield server, base
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


SNIPPET = "def double_all(nums):\n    result = []\n    for x in nums:\n        result.append(nums.append(x))\n    return result\n"


def test_review_valid_json_200(review_server_env):
    _server, base = review_server_env
    status, body = _post(f"{base}/api/review", {"code": SNIPPET})
    assert status == 200
    data = json.loads(body)
    review = data["review"]
    # doc_ref "https://example.org/basics" 无法解析到语料单元 → 被移除；
    # "functions#函数" 可解析 → 保留
    assert data["dropped_doc_refs"] == 1
    assert len(review["annotations"]) == 1
    assert review["annotations"][0]["type"] == "error"
    assert review["annotations"][0]["line"] == 4
    assert review["annotations"][0]["doc_ref"] == "functions#函数"
    assert "# [修正点 1]" in review["fixed_code"]
    assert len(review["complexity"]) >= 2


def test_review_drops_unresolvable_doc_ref(review_server_env):
    server, base = review_server_env

    def chat(messages):
        return json.dumps(
            {
                "annotations": [
                    {
                        "line": 1,
                        "type": "explain",
                        "title": "t",
                        "text": "x" * 100,
                        "concrete_explanation": "c",
                        "doc_ref": "basics",
                    },
                    {
                        "line": 2,
                        "type": "error",
                        "title": "t",
                        "text": "y" * 100,
                        "concrete_explanation": "c",
                        "doc_ref": "ghost/unit",
                    },
                    {
                        "line": 3,
                        "type": "error",
                        "title": "t",
                        "text": "z" * 100,
                        "concrete_explanation": "c",
                        "doc_ref": None,
                    },
                ],
                "fixed_code": "print(1)",
                "complexity": [
                    {"scale": "1", "ops": "2", "time": "3"},
                    {"scale": "4", "ops": "5", "time": "6"},
                ],
            },
            ensure_ascii=False,
        )

    server.ctx.chat_fn = chat
    status, body = _post(f"{base}/api/review", {"code": "print(1)"})
    assert status == 200
    data = json.loads(body)
    assert data["dropped_doc_refs"] == 1
    assert [a["doc_ref"] for a in data["review"]["annotations"]] == ["basics", None]


def test_review_auto_detect_language_and_context(review_server_env):
    server, base = review_server_env
    seen = []

    def recording(messages):
        seen.append(messages)
        return json.dumps(FAKE_REVIEW_RESULT, ensure_ascii=False)

    server.ctx.chat_fn = recording
    status, body = _post(f"{base}/api/review", {"code": SNIPPET, "question": "把列表元素翻倍"})
    assert status == 200
    assert seen and len(seen) == 1
    user = seen[0][1]["content"]
    assert "语言：Python" in user
    assert "题目/背景：把列表元素翻倍" in user
    assert "相关语料参考" in user  # retrieve_context(question or code) 有命中
    assert "4 |         result.append(nums.append(x))" in user  # 带行号


def test_review_explicit_language_used(review_server_env):
    server, base = review_server_env
    seen = []

    def recording(messages):
        seen.append(messages)
        return json.dumps(FAKE_REVIEW_RESULT, ensure_ascii=False)

    server.ctx.chat_fn = recording
    status, body = _post(f"{base}/api/review", {"code": "x = 1", "language": "cpp"})
    assert status == 200
    assert "语言：C++" in seen[0][1]["content"]


def test_review_garbage_retries_then_500(review_server_env):
    server, base = review_server_env
    calls = {"n": 0}

    def garbage(messages):
        calls["n"] += 1
        return "not json at all"

    server.ctx.chat_fn = garbage
    status, body = _post(f"{base}/api/review", {"code": "print(1)"})
    assert status == 500
    assert calls["n"] == 2
    assert "解析失败" in json.loads(body)["error"]


def test_review_invalid_schema_retries_then_500(review_server_env):
    server, base = review_server_env
    calls = {"n": 0}

    def invalid(messages):
        calls["n"] += 1
        return json.dumps({"annotations": [{"line": 0, "type": "warning"}], "fixed_code": ""}, ensure_ascii=False)

    server.ctx.chat_fn = invalid
    status, body = _post(f"{base}/api/review", {"code": "print(1)"})
    assert status == 500
    assert calls["n"] == 2


def test_review_retry_recovers_on_second_attempt(review_server_env):
    server, base = review_server_env
    calls = {"n": 0}

    def flaky(messages):
        calls["n"] += 1
        if calls["n"] == 1:
            return "garbage"
        return json.dumps(FAKE_REVIEW_RESULT, ensure_ascii=False)

    server.ctx.chat_fn = flaky
    status, body = _post(f"{base}/api/review", {"code": "print(1)"})
    assert status == 200
    assert calls["n"] == 2


def test_review_empty_code_400(review_server_env):
    _server, base = review_server_env
    status, body = _post(f"{base}/api/review", {"code": ""})
    assert status == 400
    assert "code" in json.loads(body)["error"]
    status, body = _post(f"{base}/api/review", {"code": "   "})
    assert status == 400


def test_review_code_too_long_400(review_server_env):
    _server, base = review_server_env
    status, body = _post(f"{base}/api/review", {"code": "x" * 20001})
    assert status == 400
    assert "20000" in json.loads(body)["error"]


def test_review_bad_language_400(review_server_env):
    _server, base = review_server_env
    status, body = _post(f"{base}/api/review", {"code": "x", "language": 3})
    assert status == 400
    assert "language" in json.loads(body)["error"]

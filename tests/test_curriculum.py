"""curriculum.py：摘要预算、近似 token、schema 校验、生成回路。"""

import copy
import json

import pytest

from fake_llm_server import FAKE_CURRICULUM
from nnjwb.corpus import Unit, load_corpus
from nnjwb.curriculum import (
    CurriculumError,
    approx_tokens,
    build_excerpts,
    generate_curriculum,
    generate_live_exercise,
    generate_live_variant,
    strip_fences,
    validate_curriculum,
    validate_exercise,
    validate_live_exercise,
)


def valid_curriculum():
    return copy.deepcopy(FAKE_CURRICULUM)


def valid_open_exercise(**overrides):
    """构造一个通过 validate_live_exercise 的结构化 open 题。"""
    data = {
        "type": "open",
        "question": "解释变量是什么，并给一个赋值示例。",
        "task": "解释「变量」概念并写一行赋值代码。",
        "output_spec": "输出一段中文解释加一行可运行的 Python 赋值代码。",
        "constraints": "不得使用类与函数。",
        "hints": ["从 count = 3 出发思考"],
        "level": "medium",
        "source_chunks": ["basics", "basics#重新绑定"],
        "source_annotations": [
            {
                "quote": "变量是给对象起的名字。",
                "explanation": "类比：名字像贴标签的盒子。" + "详细解释。" * 20,
                "doc_ref": "basics#变量与赋值",
            }
        ],
    }
    data.update(overrides)
    return data


# ---------------------------------------------------------------- approx_tokens


def test_approx_tokens():
    assert approx_tokens("你好世界") == 4
    assert approx_tokens("abcdefgh") == 2
    assert approx_tokens("你好abcd") == 3
    assert approx_tokens("") == 0


# ---------------------------------------------------------------- build_excerpts


def test_build_excerpts_stats(fixtures_dir, capsys):
    units = load_corpus(fixtures_dir / "corpus.jsonl")
    excerpts, stats = build_excerpts(units)
    assert stats["site"] == "示例Python站"
    assert stats["n"] == 4
    assert stats["langs"] == "python"
    assert stats["total_tokens"] == sum(approx_tokens(u.markdown) for u in units)
    assert '### unit 0 path="basics" title="变量与赋值"' in excerpts
    assert "## 默认参数" in excerpts  # 预算充足，全部单元纳入
    assert capsys.readouterr().err == ""


def test_build_excerpts_per_unit_upper_clamp():
    long = Unit(site="s", url="u", path="p", title="t", markdown="x" * 10000)
    excerpts, _ = build_excerpts([long], max_tokens=80000)
    assert "x" * 8000 in excerpts
    assert "x" * 8001 not in excerpts


def test_build_excerpts_truncation_warning(fixtures_dir, capsys):
    units = load_corpus(fixtures_dir / "corpus.jsonl")
    full, _ = build_excerpts(units)
    tiny, _ = build_excerpts(units, max_tokens=10)
    assert len(tiny) < len(full)
    assert "已截断" in capsys.readouterr().err


# ---------------------------------------------------------------- strip_fences


def test_strip_fences():
    assert strip_fences('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_fences('{"a": 1}') == '{"a": 1}'
    assert strip_fences('```\n{"a": 1}\n```') == '{"a": 1}'


# ---------------------------------------------------------------- validate_curriculum


def test_validate_valid_strips_unknown_keys():
    data = valid_curriculum()
    data["foo"] = 1
    data["lessons"][0]["extra"] = 2
    data["lessons"][0]["steps"][0]["baz"] = 3
    out, errors = validate_curriculum(data)
    assert errors == []
    assert "foo" not in out
    assert "extra" not in out["lessons"][0]
    assert "baz" not in out["lessons"][0]["steps"][0]
    assert out["lessons"][0]["steps"][0]["kind"] == "teach"


def test_validate_root_not_object():
    out, errors = validate_curriculum(["nope"])
    assert errors == ["根对象必须是 JSON 对象"]
    assert out == {}


def test_validate_bad_exercise_type():
    data = valid_curriculum()
    data["lessons"][0]["steps"][2]["type"] = "essay"
    _, errors = validate_curriculum(data)
    assert any("type: 只能是 mcq / fill_blank / code" in e for e in errors)


def test_validate_answer_index_out_of_range():
    data = valid_curriculum()
    data["lessons"][0]["steps"][2]["answer_index"] = 4
    _, errors = validate_curriculum(data)
    assert any("answer_index: 必须是 0-3 的整数" in e for e in errors)


def test_validate_fill_blank_missing_placeholder():
    data = valid_curriculum()
    data["lessons"][0]["steps"][3]["question"] = "没有占位符的问题"
    _, errors = validate_curriculum(data)
    assert any("必须恰好包含一个 ___" in e for e in errors)


def test_validate_wrong_exercise_count():
    data = valid_curriculum()
    data["lessons"][0]["steps"] = data["lessons"][0]["steps"][:4]  # 2 teach + 2 exercise
    _, errors = validate_curriculum(data)
    assert any("练习数量须在 3-6 之间" in e for e in errors)


def test_validate_too_few_lessons():
    data = valid_curriculum()
    data["lessons"] = data["lessons"][:1]
    _, errors = validate_curriculum(data)
    assert any("lessons: 长度须在 2-30 之间" in e for e in errors)


def test_validate_duplicate_ids():
    data = valid_curriculum()
    data["lessons"][1]["id"] = data["lessons"][0]["id"]
    _, errors = validate_curriculum(data)
    assert any("与其他课程重复" in e for e in errors)


def test_validate_lessons_not_list():
    data = {"title": "课程", "tech": "python", "lessons": "nope"}
    _, errors = validate_curriculum(data)
    assert any("lessons: 必须是数组" in e for e in errors)


# ---------------------------------------------------------------- generate_curriculum

OPTS = {"title": "测试课程", "max_context_tokens": 80000, "lessons_max": 30, "exercises_per_lesson": 4}


def test_generate_valid_resolves_refs(fixtures_dir):
    units = load_corpus(fixtures_dir / "corpus.jsonl")
    curriculum, dropped = generate_curriculum(
        units, OPTS, lambda msgs: json.dumps(valid_curriculum(), ensure_ascii=False)
    )
    assert dropped == 0
    lessons = curriculum["lessons"]
    assert lessons[0]["references"][0]["path"] == "basics"
    assert lessons[0]["references"][0]["url"] == "https://example.org"
    assert "corpus_refs" not in lessons[0]
    assert lessons[1]["references"][0]["path"] == "functions"
    assert len(lessons[1]["references"]) == 1  # 两个 ref 都解析到同一单元，去重
    assert "corpus_refs" not in lessons[1]


def test_generate_fenced_json(fixtures_dir):
    units = load_corpus(fixtures_dir / "corpus.jsonl")
    payload = "```json\n" + json.dumps(valid_curriculum(), ensure_ascii=False) + "\n```"
    curriculum, dropped = generate_curriculum(units, OPTS, lambda msgs: payload)
    assert dropped == 0
    assert len(curriculum["lessons"]) == 2


def test_generate_invalid_retries_then_raises(fixtures_dir):
    units = load_corpus(fixtures_dir / "corpus.jsonl")
    calls = []

    def bad_chat(messages):
        calls.append(messages)
        return "not json at all"

    with pytest.raises(CurriculumError) as excinfo:
        generate_curriculum(units, OPTS, bad_chat)
    assert len(calls) == 2
    assert excinfo.value.errors


def test_generate_invalid_schema_retries_then_raises(fixtures_dir):
    units = load_corpus(fixtures_dir / "corpus.jsonl")
    calls = []

    def bad_chat(messages):
        calls.append(messages)
        return json.dumps({"title": "x"})  # JSON 合法但缺 lessons

    with pytest.raises(CurriculumError):
        generate_curriculum(units, OPTS, bad_chat)
    assert len(calls) == 2


# ---------------------------------------------------------------- validate_exercise


def test_validate_exercise_matches_curriculum_rules():
    step = {
        "kind": "exercise",
        "type": "mcq",
        "question": "q?",
        "options": ["1", "2", "3", "4"],
        "answer_index": 0,
        "explanation": "e",
    }
    out, errors = validate_exercise(step, "lessons[0].steps[2]")
    assert errors == []
    assert out["kind"] == "exercise"

    bad, errors = validate_exercise(
        {"kind": "exercise", "type": "fill_blank", "question": "x", "answer": "a", "explanation": "e"},
        "lessons[0].steps[3]",
    )
    assert any("必须恰好包含一个 ___" in e for e in errors)
    assert "lessons[0].steps[3]" in errors[0]


# ---------------------------------------------------------------- 实时单题练习


def test_build_excerpts_default_budget_is_50000():
    assert build_excerpts.__defaults__ == (50000,)


def test_validate_live_exercise_all_types():
    mcq = {"type": "mcq", "question": "q?", "options": ["1", "2", "3", "4"], "answer_index": 0, "explanation": "e"}
    out, errors = validate_live_exercise(mcq)
    assert errors == []
    assert out == mcq

    fill = {"type": "fill_blank", "question": "补全 ___", "answer": "x", "explanation": "e"}
    out, errors = validate_live_exercise(fill)
    assert errors == []
    assert out == fill

    code = {"type": "code", "question": "写代码", "starter_code": "", "solution": "s", "explanation": "e"}
    out, errors = validate_live_exercise(code)
    assert errors == []
    assert out == code

    open_ = valid_open_exercise(reference_solution="要点", rubric="评分")
    out, errors = validate_live_exercise(open_)
    assert errors == []
    assert out["type"] == "open"
    assert out["task"] == open_["task"]
    assert out["output_spec"] == open_["output_spec"]
    assert out["level"] == "medium"
    assert out["source_annotations"][0]["quote"] == "变量是给对象起的名字。"

    # 未知键与 kind 被剥离
    out, errors = validate_live_exercise({**mcq, "extra": 1, "kind": "exercise"})
    assert errors == []
    assert out == mcq


def test_validate_live_exercise_rejects_bad():
    _, errors = validate_live_exercise("nope")
    assert errors == ["练习必须是 JSON 对象"]

    _, errors = validate_live_exercise({"type": "essay", "question": "q"})
    assert any("type: 只能是 mcq / fill_blank / code / open" in e for e in errors)

    _, errors = validate_live_exercise(
        {"type": "mcq", "question": "q", "options": ["1", "2"], "answer_index": 0, "explanation": "e"}
    )
    assert any("options: 必须恰好 4 项" in e for e in errors)

    _, errors = validate_live_exercise(
        {"type": "fill_blank", "question": "没有占位符", "answer": "a", "explanation": "e"}
    )
    assert any("必须恰好包含一个 ___" in e for e in errors)

    _, errors = validate_live_exercise(
        valid_open_exercise(rubric="x" * 1001)
    )
    assert any("rubric: 长度须 ≤1000" in e for e in errors)

    _, errors = validate_live_exercise(
        valid_open_exercise(question="q" * 501)
    )
    assert any("question: 长度须 ≤500" in e for e in errors)


# ---------------------------------------------------------------- 开放题结构化字段


def test_validate_live_open_defaults():
    data = valid_open_exercise()
    del data["hints"]
    del data["level"]
    out, errors = validate_live_exercise(data)
    assert errors == []
    assert out["hints"] == []
    assert out["level"] == "medium"


def test_validate_live_open_missing_task():
    data = valid_open_exercise()
    del data["task"]
    _, errors = validate_live_exercise(data)
    assert any("task: 必须是非空字符串" in e for e in errors)


def test_validate_live_open_annotation_explanation_too_short():
    data = valid_open_exercise()
    data["source_annotations"][0]["explanation"] = "太短了"
    _, errors = validate_live_exercise(data)
    assert any("explanation: 长度须在 80-500 之间" in e for e in errors)


def test_validate_live_open_hints_too_many():
    data = valid_open_exercise(hints=["1", "2", "3", "4"])
    _, errors = validate_live_exercise(data)
    assert any("hints: 最多 3 项" in e for e in errors)


def test_validate_live_open_source_chunks_too_many():
    data = valid_open_exercise(source_chunks=["a", "b", "c", "d", "e", "f"])
    _, errors = validate_live_exercise(data)
    assert any("source_chunks: 最多 5 项" in e for e in errors)


def test_validate_live_open_bad_level():
    data = valid_open_exercise(level="extreme")
    _, errors = validate_live_exercise(data)
    assert any("level: 只能是 easy / medium / hard" in e for e in errors)


def test_validate_live_open_bad_chunk_format():
    data = valid_open_exercise(source_chunks=["#标题"])
    _, errors = validate_live_exercise(data)
    assert any("格式应为 path 或 path#标题" in e for e in errors)


def test_validate_live_mcq_optional_level_and_annotations():
    mcq = {
        "type": "mcq",
        "question": "q?",
        "options": ["1", "2", "3", "4"],
        "answer_index": 0,
        "explanation": "e",
        "level": "easy",
        "source_annotations": [
            {"quote": "原文", "explanation": "解释。" * 30, "doc_ref": "basics"}
        ],
    }
    out, errors = validate_live_exercise(mcq)
    assert errors == []
    assert out["level"] == "easy"
    assert out["source_annotations"][0]["doc_ref"] == "basics"


def test_validate_live_mcq_bad_optional_level():
    mcq = {
        "type": "mcq",
        "question": "q?",
        "options": ["1", "2", "3", "4"],
        "answer_index": 0,
        "explanation": "e",
        "level": "hardcore",
    }
    _, errors = validate_live_exercise(mcq)
    assert any("level: 只能是 easy / medium / hard" in e for e in errors)


def test_generate_live_variant_valid():
    payload = json.dumps(valid_open_exercise(), ensure_ascii=False)
    variant_of = {"question": "原题", "type": "open", "task": "原任务"}
    exercise = generate_live_variant("课程内容", variant_of, "medium", "变量", lambda msgs: payload)
    assert exercise["type"] == "open"
    assert exercise["task"] == "解释「变量」概念并写一行赋值代码。"
    assert exercise["level"] == "medium"


def test_generate_live_variant_retries_then_raises():
    calls = []

    def bad_chat(messages):
        calls.append(messages)
        return "not json"

    with pytest.raises(CurriculumError):
        generate_live_variant("课程", {"question": "q", "type": "open"}, "easy", None, bad_chat)
    assert len(calls) == 2


def test_generate_live_exercise_valid():
    payload = json.dumps(
        {"type": "mcq", "question": "q?", "options": ["1", "2", "3", "4"], "answer_index": 0, "explanation": "e"},
        ensure_ascii=False,
    )
    exercise = generate_live_exercise("课程内容", "medium", "变量", lambda msgs: payload)
    assert exercise["type"] == "mcq"
    assert exercise["question"] == "q?"


def test_generate_live_exercise_fenced_json():
    payload = "```json\n" + json.dumps(valid_open_exercise(reference_solution="r")) + "\n```"
    exercise = generate_live_exercise("课程", "easy", None, lambda msgs: payload)
    assert exercise["type"] == "open"
    assert exercise["level"] == "medium"


def test_generate_live_exercise_retries_then_raises():
    calls = []

    def bad_chat(messages):
        calls.append(messages)
        return "not json"

    with pytest.raises(CurriculumError):
        generate_live_exercise("课程", "easy", None, bad_chat)
    assert len(calls) == 2


def test_generate_live_exercise_schema_retries_then_raises():
    calls = []

    def bad_chat(messages):
        calls.append(messages)
        return json.dumps({"type": "mcq", "question": "q"})  # 缺 options/answer_index

    with pytest.raises(CurriculumError):
        generate_live_exercise("课程", "easy", None, bad_chat)
    assert len(calls) == 2

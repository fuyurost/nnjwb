"""prompts.py：build_messages 组装、占位符替换、prompt_file 覆盖、实时服务 prompt。"""

import re

from nnjwb.prompts import (
    CHECK_SYSTEM,
    CONCEPT_SYSTEM,
    CONCRETENESS_RULES,
    EXAM_SYSTEM,
    EXERCISE_SCHEMA,
    EXERCISE_SYSTEM,
    GRAND_EXAM_SYSTEM,
    GRAND_REVIEW_SYSTEM,
    INSTALL_SUGGESTION_SYSTEM,
    REVIEW_SYSTEM,
    TUTOR_SYSTEM,
    build_ask_messages,
    build_check_messages,
    build_concept_messages,
    build_exam_messages,
    build_exercise_messages,
    build_grand_exam_messages,
    build_grand_review_messages,
    build_install_suggestion_messages,
    build_messages,
    build_review_messages,
    build_variant_messages,
    number_code,
)

STATS = {"site": "示例Python站", "n": 4, "total_tokens": 140, "langs": "python"}
EXCERPTS = '### unit 0 path="basics" title="变量与赋值" heading_path=["变量与赋值"]\n# 变量与赋值'
TITLE = "Python 快速上手"
OPTS = {"lessons_max": 30, "exercises_per_lesson": 4}

_PLACEHOLDER = re.compile(r"\{[a-z_]+\}")


def test_build_messages_returns_two_messages():
    msgs = build_messages(STATS, EXCERPTS, TITLE, OPTS)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert all(m["content"] for m in msgs)


def test_user_content_contains_keywords():
    user = build_messages(STATS, EXCERPTS, TITLE, OPTS)[1]["content"]
    assert "语料站点" in user
    assert "输出 schema" in user
    assert "参考范例" in user
    assert "单元数：4" in user
    assert "总规模约 140 token" in user
    assert "代码语言：python" in user


def test_no_leftover_placeholders():
    system, user = build_messages(STATS, EXCERPTS, TITLE, OPTS)
    assert _PLACEHOLDER.search(system["content"]) is None
    assert _PLACEHOLDER.search(user["content"]) is None


def test_prompt_file_replaces_system_wholesale(tmp_path):
    custom = "自定义 system 内容，没有任何占位符"
    f = tmp_path / "prompt.txt"
    f.write_text(custom, encoding="utf-8")
    msgs = build_messages(STATS, EXCERPTS, TITLE, {**OPTS, "prompt_file": str(f)})
    assert msgs[0]["content"] == custom
    assert "语料站点" in msgs[1]["content"]


def test_opts_defaults():
    msgs = build_messages(STATS, EXCERPTS, TITLE, {})
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert "最多 30 课" in msgs[0]["content"]
    assert "倾向 4 个" in msgs[1]["content"]


# ---------------------------------------------------------------- 实时服务 prompt


def test_live_system_prompt_markers():
    assert "输出类型：答疑（直接输出回答文本，不要任何 JSON）" in TUTOR_SYSTEM
    assert "输出类型：单题练习（仅输出一个 JSON 对象，符合下面 schema）" in EXERCISE_SYSTEM
    assert "输出类型：批改（仅输出一个 JSON 对象，符合下面 schema）" in CHECK_SYSTEM


def test_exercise_system_difficulty_placeholder():
    assert "出一道 easy 难度的练习" in EXERCISE_SYSTEM.format(difficulty="easy")
    assert "出一道 hard 难度的练习" in EXERCISE_SYSTEM.format(difficulty="hard")


def test_ask_messages_history_rendered():
    history = [
        {"role": "user", "content": "什么是变量？"},
        {"role": "assistant", "content": "变量是名字。"},
    ]
    msgs = build_ask_messages("语料内容", "变量与赋值", history, "那函数呢？")
    assert msgs[0]["role"] == "system"
    assert msgs[0]["content"] == TUTOR_SYSTEM
    user = msgs[1]["content"]
    assert "当前课程：变量与赋值" in user
    assert "学生: 什么是变量？" in user
    assert "助教: 变量是名字。" in user
    assert "学生提问：那函数呢？" in user


def test_exercise_messages_assembled():
    msgs = build_exercise_messages("课程文本", "medium", "函数", "schema文本")
    assert msgs[0]["role"] == "system"
    assert "出一道 medium 难度的练习" in msgs[0]["content"]
    user = msgs[1]["content"]
    assert "知识点/主题：函数" in user
    assert "课程文本" in user
    assert "schema文本" in user


def test_exercise_messages_without_topic():
    msgs = build_exercise_messages("课程文本", "easy", None, "schema文本")
    user = msgs[1]["content"]
    assert "知识点/主题" not in user
    assert "课程文本" in user


def test_check_messages_assembled():
    msgs = build_check_messages("题目内容", "参考内容", "学生内容", "mcq")
    assert msgs[0]["role"] == "system"
    user = msgs[1]["content"]
    assert "题目：题目内容" in user
    assert "参考答案：参考内容" in user
    assert "学生答案：学生内容" in user
    assert "题型：mcq" in user


def test_check_messages_without_reference():
    msgs = build_check_messages("题目内容", "", "学生内容", "")
    user = msgs[1]["content"]
    assert "参考答案" not in user
    assert "题型" not in user


# ---------------------------------------------------------------- 考试批改 / 概念提取 prompt


def test_exam_system_marker_and_schema():
    assert "输出类型：考试批改" in EXAM_SYSTEM
    for field in (
        "results",
        "qid",
        "verdict",
        "solution",
        "concept",
        "concept_explanation",
        "stats",
        "wrong_count",
        "total",
        "percent",
        "question_refs",
    ):
        assert field in EXAM_SYSTEM
    for verdict in ("correct", "partial", "wrong"):
        assert verdict in EXAM_SYSTEM
    assert CONCRETENESS_RULES in EXAM_SYSTEM


def test_concept_system_marker_and_schema():
    assert "输出类型：概念提取" in CONCEPT_SYSTEM
    assert '"concept"' in CONCEPT_SYSTEM


def test_build_exam_messages_renders_qid_lists():
    msgs = build_exam_messages(
        [
            {"qid": "Q1", "type": "mcq", "question": "2+2=？"},
            {"qid": "Q2", "type": "fill_blank", "question": "补全 ___"},
        ],
        [{"qid": "Q1", "answer": "4"}, {"qid": "Q2", "answer": "count"}],
    )
    assert msgs[0]["role"] == "system"
    assert "考试批改" in msgs[0]["content"]
    user = msgs[1]["content"]
    assert "Q1（mcq）：2+2=？" in user
    assert "Q2（fill_blank）：补全 ___" in user
    assert "Q1：4" in user
    assert "Q2：count" in user


def test_build_concept_messages_assembled():
    msgs = build_concept_messages("什么是闭包？", "不知道", "闭包是外层函数返回内层函数。")
    assert msgs[0]["role"] == "system"
    assert "概念提取" in msgs[0]["content"]
    user = msgs[1]["content"]
    assert "题目：什么是闭包？" in user
    assert "学生回答：不知道" in user
    assert "讲解/解析：闭包是外层函数返回内层函数。" in user
    no_expl = build_concept_messages("q", "a")
    assert "讲解/解析" not in no_expl[1]["content"]


# ---------------------------------------------------------------- 具象化公共规则 / 开放题 schema


def test_concreteness_rules_injected_into_all_live_systems():
    assert "生活类比" in CONCRETENESS_RULES
    assert "规模推演" in CONCRETENESS_RULES
    assert "80 字" in CONCRETENESS_RULES
    assert "不转述替代" in CONCRETENESS_RULES
    for system in (TUTOR_SYSTEM, EXERCISE_SYSTEM, CHECK_SYSTEM):
        assert CONCRETENESS_RULES in system


def test_exercise_schema_has_open_fields():
    for field in ("task", "output_spec", "constraints", "hints", "level", "source_chunks", "source_annotations"):
        assert field in EXERCISE_SCHEMA


def test_exercise_system_requires_open_fields():
    assert "task / output_spec / constraints / hints / level / source_chunks / source_annotations" in EXERCISE_SYSTEM
    assert "缺字段会导致校验失败并重试" in EXERCISE_SYSTEM
    assert "原文摘录" in EXERCISE_SYSTEM


def test_tutor_system_anchored_to_corpus():
    assert "引用原文摘录" in TUTOR_SYSTEM
    assert "来源（path#标题 或 url）" in TUTOR_SYSTEM


def test_check_system_anchored():
    assert "doc_ref" in CHECK_SYSTEM
    assert "原文锚点" in CHECK_SYSTEM


def test_build_variant_messages_assembled():
    msgs = build_variant_messages(
        "课程文本",
        {"question": "原题", "type": "open", "task": "原任务", "constraints": "原约束"},
        "medium",
        "函数",
        "schema文本",
    )
    assert msgs[0]["role"] == "system"
    assert "出一道 medium 难度的练习" in msgs[0]["content"]
    user = msgs[1]["content"]
    assert "原题信息" in user
    assert "题目：原题" in user
    assert "题型：open" in user
    assert "任务：原任务" in user
    assert "约束：原约束" in user
    assert "同主题变体" in user
    assert "保持难度与知识点" in user
    assert "schema文本" in user


def test_build_variant_messages_without_lesson():
    msgs = build_variant_messages("", {"question": "q", "type": "code"}, "easy", None, "schema文本")
    user = msgs[1]["content"]
    assert "课程内容" not in user
    assert "原题信息" in user


# ---------------------------------------------------------------- 批注式代码审查（4.2）


def test_review_system_marker_and_schema():
    assert "输出类型：代码审查批注" in REVIEW_SYSTEM
    for field in (
        "annotations",
        "line",
        "type",
        "title",
        "text",
        "concrete_explanation",
        "doc_ref",
        "fixed_code",
        "complexity",
        "scale",
        "ops",
        "time",
        "修正点",
    ):
        assert field in REVIEW_SYSTEM
    for t in ("explain", "error", "improve", "complexity"):
        assert t in REVIEW_SYSTEM
    assert CONCRETENESS_RULES in REVIEW_SYSTEM
    assert "规模推演" in REVIEW_SYSTEM


def test_review_system_requires_error_three_elements():
    assert "哪里错了" in REVIEW_SYSTEM
    assert "为什么错" in REVIEW_SYSTEM
    assert "怎么改" in REVIEW_SYSTEM


def test_number_code_lines():
    assert number_code("a = 1\nb = 2") == "1 | a = 1\n2 | b = 2"
    assert number_code("") == "1 | "
    assert number_code("x") == "1 | x"


def test_build_review_messages_assembled():
    msgs = build_review_messages("print(1)", "Python", "题目内容", "语料上下文")
    assert msgs[0]["role"] == "system"
    assert "代码审查批注" in msgs[0]["content"]
    user = msgs[1]["content"]
    assert "语言：Python" in user
    assert "题目/背景：题目内容" in user
    assert "相关语料参考" in user
    assert "语料上下文" in user
    assert "1 | print(1)" in user


def test_build_review_messages_without_question_or_context():
    msgs = build_review_messages("x = 1", "未知（按通用代码审查）", None, "")
    user = msgs[1]["content"]
    assert "题目/背景" not in user
    assert "相关语料参考" not in user
    assert "语言：未知（按通用代码审查）" in user
    assert "1 | x = 1" in user


# ---------------------------------------------------------------- 大测验（4.6）


def test_grand_exam_system_marker_and_schema():
    assert "输出类型：大测验命题" in GRAND_EXAM_SYSTEM
    assert CONCRETENESS_RULES in GRAND_EXAM_SYSTEM
    for field in ("hidden_cases", "required_concept", "input_spec", "output_spec", "sample_input", "sample_output"):
        assert field in GRAND_EXAM_SYSTEM
    assert "绕不开" in GRAND_EXAM_SYSTEM  # 必用知识点设计成绕不开的必用项


def test_build_grand_exam_messages_assembled():
    msgs = build_grand_exam_messages(["闭包", "迭代器"], 2, "- 函数\n- 变量")
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert "输出类型：大测验命题" in msgs[0]["content"]
    user = msgs[1]["content"]
    assert "- 闭包" in user and "- 迭代器" in user
    assert "语料主题" in user and "- 函数" in user
    assert "出 2 道" in user


def test_build_grand_exam_messages_clamps_and_defaults():
    msgs = build_grand_exam_messages([], 9, "")
    assert "出 3 道" in msgs[1]["content"]  # 超上限钳制为 3
    msgs = build_grand_exam_messages(["闭包"], 0, "")
    assert "出 1 道" in msgs[1]["content"]
    assert "必用知识点" in msgs[1]["content"]
    assert "语料主题" not in msgs[1]["content"]  # 无主题时不带该段


def test_grand_review_system_marker_and_schema():
    assert "输出类型：大测验综合审查" in GRAND_REVIEW_SYSTEM
    assert CONCRETENESS_RULES in GRAND_REVIEW_SYSTEM
    for field in ("verdict", "annotations", "complexity", "solution", "concept_feedback"):
        assert field in GRAND_REVIEW_SYSTEM
    assert "pass" in GRAND_REVIEW_SYSTEM and "partial" in GRAND_REVIEW_SYSTEM and "fail" in GRAND_REVIEW_SYSTEM
    assert "规模推演" in GRAND_REVIEW_SYSTEM


def test_build_grand_review_messages_assembled():
    problem = {
        "id": "p1",
        "title": "闭包计数器",
        "task": "每行求和",
        "input_spec": "多行整数",
        "output_spec": "每行一个和",
        "constraints": "1-100 个整数",
        "required_concept": "闭包",
    }
    case_results = [
        {"input": "1 2\n", "expected": "3", "output": "3", "status": "pass", "error": ""},
        {"input": "1\n", "expected": "2", "output": "1", "status": "fail", "error": ""},
    ]
    msgs = build_grand_review_messages(problem, "python", "print(1 + 1)", case_results)
    assert "输出类型：大测验综合审查" in msgs[0]["content"]
    user = msgs[1]["content"]
    assert "题目：闭包计数器" in user
    assert "语言：python" in user
    assert "1 | print(1 + 1)" in user  # 带行号代码
    assert "输入：'1 2\\n'" in user  # repr 转义后的字面反斜杠
    assert "状态：pass" in user
    assert "状态：fail" in user


def test_install_suggestion_system_marker():
    assert "输出类型：环境建议" in INSTALL_SUGGESTION_SYSTEM
    assert '"suggestion"' in INSTALL_SUGGESTION_SYSTEM


def test_build_install_suggestion_messages_assembled():
    msgs = build_install_suggestion_messages({"title": "闭包计数器", "required_concept": "闭包"}, "javascript")
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert "输出类型：环境建议" in msgs[0]["content"]
    user = msgs[1]["content"]
    assert "题目：闭包计数器" in user
    assert "缺失语言环境：javascript" in user
    msgs = build_install_suggestion_messages({}, "go")
    assert "缺失语言环境：go" in msgs[1]["content"]

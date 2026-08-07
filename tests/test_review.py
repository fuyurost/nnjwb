"""review.py：交互式审阅流程（FakePrompter + 假 chat_fn，不经 questionary）。"""

import copy
import json

from conftest import FakePrompter
from fake_llm_server import FAKE_CURRICULUM
from nnjwb import review as review_mod
from nnjwb.corpus import load_corpus
from nnjwb.curriculum import resolve_lesson_refs, validate_curriculum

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

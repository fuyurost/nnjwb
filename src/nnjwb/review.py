"""交互式课程大纲审阅：浏览步骤、编辑字段、重新生成、保存。

review_curriculum 在课程副本上工作：任何编辑都先即时校验，
保存前对整个课程再跑一次 validate_curriculum，失败则拒绝保存。
"""

from __future__ import annotations

import copy
import json

from .curriculum import (
    resolve_lesson_refs,
    strip_fences,
    validate_curriculum,
)
from .server import render_lesson_text

SAVE_AND_EXIT = "保存并退出"
ABANDON_AND_EXIT = "放弃退出"

MENU_BROWSE = "查看/修改本课内容"
MENU_REGENERATE = "重新生成本课（LLM）"
MENU_SUMMARY = "修改 summary"
MENU_BACK = "返回"

STEP_ACTION_SHOW = "查看完整内容"
STEP_ACTION_EDIT = "编辑答案字段"
STEP_ACTION_DELETE = "删除该步"
STEP_ACTION_UP = "上移"
STEP_ACTION_DOWN = "下移"
STEP_ACTIONS = (STEP_ACTION_SHOW, STEP_ACTION_EDIT, STEP_ACTION_DELETE, STEP_ACTION_UP, STEP_ACTION_DOWN, MENU_BACK)

_REGENERATE_SYSTEM = (
    '你是 "NNJWB" 教学引擎的教学设计专家。任务：根据给定的课程内容与语料引用，'
    "重新设计这一课的教学内容，输出为严格 JSON（一个 lesson 对象）。不要 markdown"
    "代码围栏，不要任何 JSON 之外的文字。"
)

_REGENERATE_USER = """请基于下面的课程内容与语料引用重新设计本课（保持教学深度与练习难度）。

当前课程内容：
{lesson_text}

{refs}请按以下 schema 输出一个完整的 lesson JSON 对象：
- id: 非空字符串（必须保持为 {lesson_id}，学习进度稳定依赖它）
- title: 非空字符串
- summary: 字符串，长度 ≤200
- corpus_refs: 字符串数组，每项 "path" 或 "path#标题"，最多 5 项（可选）
- steps: 数组，长度 4-12；其中 kind="teach" 的至少 2 个、kind="exercise" 的 3-6 个
- exercise 步：type 只能是 "mcq" / "fill_blank" / "code"；mcq 需 options（恰好 4 项）
  与 answer_index（0-3 整数）；fill_blank 的 question 必须恰好包含一个 ___ 且 answer
  非空；code 需 solution 非空

只输出 JSON 对象本身。"""


# ---------------------------------------------------------------- 重新生成


def build_regenerate_messages(lesson: dict) -> list[dict]:
    """组装重写单课的消息：原课渲染文本（render_lesson_text）+ 语料引用 markdown。"""
    refs = lesson.get("references") or []
    if refs:
        blocks = []
        for ref in refs[:5]:
            path = ref.get("path", "")
            heading = ref.get("heading", "")
            md = (ref.get("markdown") or "")[:2000]
            blocks.append(f"### {path} — {heading}\n{md}")
        refs_text = "相关语料引用：\n" + "\n\n".join(blocks) + "\n\n"
    else:
        refs_text = ""
    return [
        {"role": "system", "content": _REGENERATE_SYSTEM},
        {
            "role": "user",
            "content": _REGENERATE_USER.format(
                lesson_text=render_lesson_text(lesson),
                refs=refs_text,
                lesson_id=lesson.get("id", ""),
            ),
        },
    ]


def regenerate_lesson(
    curriculum: dict,
    lesson_id: str,
    units,
    opts: dict,
    chat_fn,
) -> tuple[dict, list[str]]:
    """用 LLM 重新生成一课，替换后对整个课程调用 validate_curriculum。

    强制保持同一 lesson id（进度稳定）；LLM 未提供 corpus_refs 时保留原课
    references。返回 (新课程, 错误列表)；错误列表非空即失败（原课程不变）。
    """
    idx = next(
        (i for i, lesson in enumerate(curriculum.get("lessons", [])) if lesson.get("id") == lesson_id),
        None,
    )
    if idx is None:
        return curriculum, [f"未找到课程: {lesson_id}"]
    lesson = curriculum["lessons"][idx]
    messages = build_regenerate_messages(lesson)
    errors: list[str] = []
    for _attempt in range(2):
        content = chat_fn(messages)
        content = strip_fences(content)
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            errors = [f"JSON 解析失败: {exc}"]
            messages = messages + [
                {
                    "role": "user",
                    "content": "你的输出不是合法 JSON，请修正后重新输出完整 JSON 对象。",
                }
            ]
            continue
        if not isinstance(data, dict):
            errors = ["重新生成的课程必须是 JSON 对象"]
            messages = messages + [
                {"role": "user", "content": "输出必须是 JSON 对象，请重新输出。"}
            ]
            continue
        data["id"] = lesson_id  # 进度稳定：id 必须保持不变
        if not data.get("corpus_refs"):
            data.pop("corpus_refs", None)
            data["references"] = lesson.get("references") or []
        candidate = copy.deepcopy(curriculum)
        candidate["lessons"][idx] = data
        out, errs = validate_curriculum(
            candidate,
            lessons_max=opts.get("lessons_max", 30),
            exercises_per_lesson=opts.get("exercises_per_lesson", 4),
        )
        if errs:
            errors = errs
            messages = messages + [
                {
                    "role": "user",
                    "content": "你的输出未通过校验，错误如下，请修正后重新输出完整 JSON：\n"
                    + "\n".join(errs),
                }
            ]
            continue
        replaced = out["lessons"][idx]
        if replaced.get("corpus_refs"):
            resolve_lesson_refs(replaced, units)
        return out, []
    return curriculum, errors


# ---------------------------------------------------------------- 审阅流程


def _count_exercises(lesson: dict) -> int:
    return sum(1 for step in lesson.get("steps", []) if step.get("kind") == "exercise")


def _total_exercises(curriculum: dict) -> int:
    return sum(_count_exercises(lesson) for lesson in curriculum.get("lessons", []))


def _print_header(curriculum: dict) -> None:
    title = curriculum.get("title", "")
    n = len(curriculum.get("lessons", []))
    m = _total_exercises(curriculum)
    print(f"课程大纲审阅 — {title}（{n} 课 · {m} 练习）")


def _lesson_labels(curriculum: dict) -> list[str]:
    labels = []
    for i, lesson in enumerate(curriculum.get("lessons", []), 1):
        n_steps = len(lesson.get("steps", []))
        n_ex = _count_exercises(lesson)
        labels.append(f"{i}. {lesson.get('title', '')}（{n_steps} 步 · {n_ex} 练习）")
    return labels


def review_curriculum(
    prompter,
    curriculum: dict,
    units,
    chat_fn,
    lessons_max: int = 30,
    exercises_per_lesson: int = 4,
) -> dict | None:
    """交互式审阅课程大纲；返回修改后的课程，放弃返回 None。

    在传入 curriculum 的副本上修改（调用方原对象不受影响）。
    """
    work = copy.deepcopy(curriculum)
    while True:
        _print_header(work)
        labels = _lesson_labels(work)
        choice = prompter.select("选择课程：", labels + [SAVE_AND_EXIT, ABANDON_AND_EXIT])
        if choice == SAVE_AND_EXIT:
            validated, errors = validate_curriculum(
                work, lessons_max=lessons_max, exercises_per_lesson=exercises_per_lesson
            )
            if errors:
                print("大纲未通过校验，未保存：")
                for error in errors:
                    print(f"  - {error}")
                continue
            return validated
        if choice in (ABANDON_AND_EXIT, ""):
            return None
        if choice not in labels:
            continue
        idx = labels.index(choice)
        _lesson_menu(
            prompter,
            work,
            work["lessons"][idx],
            units,
            chat_fn,
            lessons_max,
            exercises_per_lesson,
        )


def _lesson_menu(
    prompter,
    work: dict,
    lesson: dict,
    units,
    chat_fn,
    lessons_max: int,
    exercises_per_lesson: int,
) -> None:
    while True:
        choice = prompter.select(
            f"课程「{lesson.get('title', '')}」操作：",
            [MENU_BROWSE, MENU_REGENERATE, MENU_SUMMARY, MENU_BACK],
        )
        if choice == MENU_BROWSE:
            _step_browser(prompter, work, lesson)
            _print_header(work)
        elif choice == MENU_REGENERATE:
            new_lesson = _regenerate_lesson(
                prompter,
                work,
                lesson,
                units,
                chat_fn,
                lessons_max,
                exercises_per_lesson,
            )
            if new_lesson is not None:
                lesson = new_lesson
            _print_header(work)
        elif choice == MENU_SUMMARY:
            _edit_summary(prompter, lesson)
            _print_header(work)
        else:  # MENU_BACK 或中断
            return


def _regenerate_lesson(
    prompter,
    work: dict,
    lesson: dict,
    units,
    chat_fn,
    lessons_max: int,
    exercises_per_lesson: int,
) -> dict | None:
    """重新生成一课；成功返回新 lesson（work 已整体替换），失败/放弃返回 None。"""
    while True:
        try:
            new_curriculum, errors = regenerate_lesson(
                work,
                lesson["id"],
                units,
                {"lessons_max": lessons_max, "exercises_per_lesson": exercises_per_lesson},
                chat_fn,
            )
        except Exception as exc:  # chat 层失败（缺 key / 网络等）
            print(f"重新生成失败: {exc}")
            if not prompter.confirm("是否重试？", default=True):
                return None
            continue
        if errors:
            print("重新生成未通过校验：")
            for error in errors:
                print(f"  - {error}")
            action = prompter.select("如何处理？", ["重试", "放弃"])
            if action == "重试":
                continue
            return None
        work.clear()
        work.update(new_curriculum)
        new_lesson = next(l for l in work["lessons"] if l.get("id") == lesson["id"])
        print(f"已重新生成「{new_lesson.get('title', '')}」")
        return new_lesson


def _edit_summary(prompter, lesson: dict) -> None:
    while True:
        value = prompter.text("新的 summary（≤200 字）：", default=lesson.get("summary", ""))
        if not value:
            return
        if len(value) > 200:
            print("summary 长度须 ≤200，请重新输入")
            continue
        lesson["summary"] = value
        return


# ---------------------------------------------------------------- 步骤浏览


def _step_preview(step: dict) -> str:
    if step.get("kind") == "teach":
        text = step.get("markdown", "")
    else:
        text = step.get("question", "")
    text = " ".join(text.split())
    if len(text) > 40:
        text = text[:40] + "…"
    return text


def _step_label(index: int, step: dict) -> str:
    tag = step.get("type") if step.get("kind") != "teach" else "teach"
    return f"第 {index + 1} 步 · {tag} · {_step_preview(step)}"


def _step_browser(prompter, work: dict, lesson: dict) -> None:
    while True:
        steps = lesson["steps"]
        labels = [_step_label(i, step) for i, step in enumerate(steps)] + [MENU_BACK]
        choice = prompter.select("选择步骤：", labels)
        if choice in (MENU_BACK, ""):
            return
        if choice not in labels:
            continue
        idx = labels.index(choice)
        step = steps[idx]
        action = prompter.select(f"步骤 {idx + 1} 操作：", list(STEP_ACTIONS))
        if action in ("", MENU_BACK):
            continue
        if action == STEP_ACTION_SHOW:
            _show_step(step)
        elif action == STEP_ACTION_EDIT:
            _edit_step(prompter, step)
            _print_header(work)
        elif action == STEP_ACTION_DELETE:
            if _delete_step(prompter, lesson, idx):
                _print_header(work)
        elif action == STEP_ACTION_UP:
            if idx > 0:
                steps[idx], steps[idx - 1] = steps[idx - 1], steps[idx]
                _print_header(work)
        elif action == STEP_ACTION_DOWN:
            if idx < len(steps) - 1:
                steps[idx], steps[idx + 1] = steps[idx + 1], steps[idx]
                _print_header(work)


def _show_step(step: dict) -> None:
    if step.get("kind") == "teach":
        text = step.get("markdown", "")
    else:
        lines = [f"题目：{step.get('question', '')}"]
        if step.get("type") == "mcq":
            for i, opt in enumerate(step.get("options", [])):
                lines.append(f"  {i}. {opt}")
            lines.append(f"答案下标：{step.get('answer_index')}")
        elif step.get("type") == "fill_blank":
            lines.append(f"答案：{step.get('answer', '')}")
            accepted = step.get("accepted")
            if accepted:
                lines.append("可接受：" + "、".join(accepted))
        elif step.get("type") == "code":
            lines.append(f"参考答案：\n{step.get('solution', '')}")
        if step.get("explanation"):
            lines.append(f"解析：{step.get('explanation', '')}")
        text = "\n".join(lines)
    print(text[:4000])


def _edit_step(prompter, step: dict) -> None:
    etype = step.get("type")
    if etype == "mcq":
        _edit_mcq(prompter, step)
    elif etype == "fill_blank":
        _edit_fill_blank(prompter, step)
    elif etype == "code":
        _edit_code(prompter, step)
    else:
        print("该步骤没有可编辑的答案字段")


def _edit_mcq(prompter, step: dict) -> None:
    while True:
        raw = prompter.text("正确答案下标（0-3）：", default=str(step.get("answer_index", 0)))
        if not raw:
            return
        try:
            index = int(raw)
        except ValueError:
            print("answer_index 必须是 0-3 的整数")
            continue
        if not 0 <= index <= 3:
            print("answer_index 必须是 0-3 的整数")
            continue
        break
    options = step.get("options") or []
    new_options: list[str] = []
    for i in range(4):
        current = options[i] if i < len(options) else ""
        value = prompter.text(f"选项 {i + 1}：", default=current)
        if not value:
            return
        new_options.append(value)
    step["answer_index"] = index
    step["options"] = new_options


def _edit_fill_blank(prompter, step: dict) -> None:
    while True:
        answer = prompter.text("答案：", default=step.get("answer", ""))
        if not answer:
            return
        if len(answer) > 100:
            print("answer 长度须 ≤100，请重新输入")
            continue
        break
    while True:
        raw = prompter.text(
            "可接受答案（逗号分隔，可空）：",
            default=", ".join(step.get("accepted") or []),
        )
        accepted = [item.strip() for item in raw.split(",") if item.strip()]
        if len(accepted) > 5:
            print("accepted 最多 5 项，请重新输入")
            continue
        break
    step["answer"] = answer
    step["accepted"] = accepted


def _edit_code(prompter, step: dict) -> None:
    while True:
        solution = prompter.text("参考答案：", default=step.get("solution", ""))
        if not solution:
            return
        if not solution.strip():
            print("solution 必须是非空字符串")
            continue
        break
    step["solution"] = solution


def _delete_step(prompter, lesson: dict, idx: int) -> bool:
    """删除步骤；破坏最少约束（4 步 / 2 teach / 3 练习）时拒绝。"""
    steps = lesson["steps"]
    teach = sum(1 for s in steps if s.get("kind") == "teach")
    exercises = sum(1 for s in steps if s.get("kind") == "exercise")
    if steps[idx].get("kind") == "teach":
        teach -= 1
    else:
        exercises -= 1
    problems: list[str] = []
    if len(steps) - 1 < 4:
        problems.append("步数将低于 4")
    if teach < 2:
        problems.append("teach 步将低于 2")
    if exercises < 3:
        problems.append("练习将低于 3")
    if problems:
        print("无法删除：" + "、".join(problems))
        return False
    if not prompter.confirm("确认删除该步？", default=False):
        return False
    del steps[idx]
    return True

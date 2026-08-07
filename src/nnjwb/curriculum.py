"""教学大纲生成与校验：摘要预算、schema 校验、LLM 生成回路。"""

from __future__ import annotations

import json
import re
import sys

from .corpus import resolve_refs
from .prompts import (
    EXERCISE_SCHEMA,
    build_exercise_messages,
    build_messages,
    build_variant_messages,
)

_LANG_RE = re.compile(r"^```(\w+)", re.MULTILINE)
_FENCE_RE = re.compile(r"^```(?:json)?\s*")

_TEACH_KEYS = ("kind", "markdown")
_STEP_COMMON_KEYS = ("kind", "type", "question", "explanation")
_MCQ_KEYS = _STEP_COMMON_KEYS + ("options", "answer_index")
_FILL_KEYS = _STEP_COMMON_KEYS + ("answer", "accepted")
_CODE_KEYS = _STEP_COMMON_KEYS + ("starter_code", "solution")
_EXERCISE_TYPES = ("mcq", "fill_blank", "code")


class CurriculumError(Exception):
    """校验失败（携带全部错误文本）。"""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__("\n".join(self.errors))


def approx_tokens(text: str) -> int:
    """CJK 字符 = 1 token，其他字符 ≈ 4 字符/token。"""
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return cjk + (len(text) - cjk) // 4


def build_excerpts(units, max_tokens: int = 50000) -> tuple[str, dict]:
    """按 token 预算生成语料摘要与统计信息。"""
    site = units[0].site if units else ""
    n = len(units)
    total_tokens = sum(approx_tokens(u.markdown) for u in units)
    langs = sorted({m.group(1) for u in units for m in _LANG_RE.finditer(u.markdown)})
    stats = {
        "site": site,
        "n": n,
        "total_tokens": total_tokens,
        "langs": ", ".join(langs),
    }
    per_unit = min(max(600, max_tokens // max(n, 1)), 8000)
    parts: list[str] = []
    remaining = max_tokens
    for i, unit in enumerate(units):
        header = (
            f'### unit {i} path="{unit.path}" title="{unit.title}" '
            f"heading_path={json.dumps(unit.heading_path, ensure_ascii=False)}"
        )
        excerpt = unit.markdown[:per_unit]
        cost = approx_tokens(header) + approx_tokens(excerpt)
        if remaining < cost:
            print(f"已截断 {n - i} 个单元", file=sys.stderr)
            break
        remaining -= cost
        parts.append(f"{header}\n{excerpt}")
    return "\n\n".join(parts), stats


def strip_fences(content: str) -> str:
    """去掉可能的 ```json 代码围栏。"""
    text = _FENCE_RE.sub("", content.strip())
    if text.endswith("```"):
        text = text[:-3].rstrip()
    return text


def resolve_lesson_refs(lesson: dict, units) -> int:
    """把 lesson 的 corpus_refs 解析为 references 字段；返回丢弃的 ref 数。"""
    refs = lesson.pop("corpus_refs", [])
    resolved, dropped = resolve_refs(refs, units)
    seen: set[int] = set()
    references: list[dict] = []
    for ref in refs:
        if ref in dropped:
            continue
        path, _, heading = ref.partition("#")
        for unit in resolved:
            if id(unit) in seen:
                continue
            if unit.path != path:
                continue
            if heading and heading.lower() not in {t.lower() for t in unit.heading_path}:
                continue
            seen.add(id(unit))
            references.append(
                {
                    "path": unit.path,
                    "heading": heading or unit.title,
                    "url": unit.url,
                    "markdown": unit.markdown[:4000],
                }
            )
            break
    lesson["references"] = references
    return len(dropped)


def validate_curriculum(
    data,
    lessons_max: int = 30,
    exercises_per_lesson: int = 4,
) -> tuple[dict, list[str]]:
    """按输出契约逐字段校验并归一化（剥离未知键）；errors 为空即合法。"""
    errors: list[str] = []
    if not isinstance(data, dict):
        return {}, ["根对象必须是 JSON 对象"]
    out: dict = {}

    title = data.get("title")
    if not isinstance(title, str):
        errors.append("title: 必须是字符串")
    elif not 2 <= len(title) <= 20:
        errors.append("title: 长度须在 2-20 之间")
    out["title"] = title if isinstance(title, str) else ""

    subtitle = data.get("subtitle")
    if subtitle is not None:
        if not isinstance(subtitle, str):
            errors.append("subtitle: 必须是字符串")
        elif len(subtitle) > 80:
            errors.append("subtitle: 长度须 ≤80")
        out["subtitle"] = subtitle if isinstance(subtitle, str) else ""

    tech = data.get("tech")
    if not isinstance(tech, str) or not tech:
        errors.append("tech: 必须是非空字符串")
    out["tech"] = tech if isinstance(tech, str) else ""

    lessons = data.get("lessons")
    if not isinstance(lessons, list):
        errors.append("lessons: 必须是数组")
        out["lessons"] = []
        return out, errors
    if not 2 <= len(lessons) <= lessons_max:
        errors.append(f"lessons: 长度须在 2-{lessons_max} 之间")

    out_lessons: list[dict] = []
    seen_ids: set[str] = set()
    for i, lesson in enumerate(lessons):
        prefix = f"lessons[{i}]"
        if not isinstance(lesson, dict):
            errors.append(f"{prefix}: 必须是对象")
            continue
        out_lesson: dict = {}

        lid = lesson.get("id")
        if not isinstance(lid, str) or not lid:
            errors.append(f"{prefix}.id: 必须是非空字符串")
        elif lid in seen_ids:
            errors.append(f"{prefix}.id: 与其他课程重复")
        else:
            seen_ids.add(lid)
        out_lesson["id"] = lid if isinstance(lid, str) else ""

        ltitle = lesson.get("title")
        if not isinstance(ltitle, str) or not ltitle:
            errors.append(f"{prefix}.title: 必须是非空字符串")
        out_lesson["title"] = ltitle if isinstance(ltitle, str) else ""

        summary = lesson.get("summary")
        if not isinstance(summary, str):
            errors.append(f"{prefix}.summary: 必须是字符串")
        elif len(summary) > 200:
            errors.append(f"{prefix}.summary: 长度须 ≤200")
        out_lesson["summary"] = summary if isinstance(summary, str) else ""

        refs = lesson.get("corpus_refs")
        if refs is not None:
            if not isinstance(refs, list):
                errors.append(f"{prefix}.corpus_refs: 必须是字符串数组")
            else:
                if len(refs) > 5:
                    errors.append(f"{prefix}.corpus_refs: 最多 5 项")
                for j, ref in enumerate(refs):
                    if not isinstance(ref, str):
                        errors.append(f"{prefix}.corpus_refs[{j}]: 必须是字符串")
                    elif len(ref) > 200:
                        errors.append(f"{prefix}.corpus_refs[{j}]: 长度须 ≤200")
            out_lesson["corpus_refs"] = refs if isinstance(refs, list) else []

        # references 是生成流程产出的已知字段（--from-curriculum 复用需要保留）。
        if "references" in lesson:
            out_lesson["references"] = lesson["references"]

        steps = lesson.get("steps")
        if not isinstance(steps, list):
            errors.append(f"{prefix}.steps: 必须是数组")
            out_lesson["steps"] = []
        else:
            if not 4 <= len(steps) <= 12:
                errors.append(f"{prefix}.steps: 长度须在 4-12 之间")
            out_steps: list[dict] = []
            teach_count = 0
            exercise_count = 0
            for j, step in enumerate(steps):
                sprefix = f"{prefix}.steps[{j}]"
                if not isinstance(step, dict):
                    errors.append(f"{sprefix}: 必须是对象")
                    continue
                kind = step.get("kind")
                if kind == "teach":
                    teach_count += 1
                    out_step = {k: step[k] for k in _TEACH_KEYS if k in step}
                    md = step.get("markdown")
                    if not isinstance(md, str) or not md:
                        errors.append(f"{sprefix}.markdown: 必须是非空字符串")
                    elif len(md) > 4000:
                        errors.append(f"{sprefix}.markdown: 长度须 ≤4000")
                elif kind == "exercise":
                    exercise_count += 1
                    out_step, step_errors = validate_exercise(step, sprefix)
                    errors.extend(step_errors)
                else:
                    errors.append(f"{sprefix}.kind: 只能是 teach 或 exercise")
                    out_step = {k: step[k] for k in ("kind",) if k in step}
                out_steps.append(out_step)
            if teach_count < 2:
                errors.append(f"{prefix}.steps: 至少需要 2 个 teach 步")
            if not 3 <= exercise_count <= 6:
                errors.append(f"{prefix}.steps: 练习数量须在 3-6 之间")
            out_lesson["steps"] = out_steps
        out_lessons.append(out_lesson)
    out["lessons"] = out_lessons
    return out, errors


def validate_exercise(step: dict, prefix: str) -> tuple[dict, list[str]]:
    """校验单个 exercise 步（type/question/explanation + 类型专属字段）。

    规则与 validate_curriculum 内的实现完全一致（同一套错误文本）；
    validate_curriculum 逐课调用本函数。返回 (归一化对象, 错误列表)。
    """
    errors: list[str] = []
    etype = step.get("type")
    if etype not in _EXERCISE_TYPES:
        errors.append(f"{prefix}.type: 只能是 mcq / fill_blank / code")
    allowed = {
        "mcq": _MCQ_KEYS,
        "fill_blank": _FILL_KEYS,
        "code": _CODE_KEYS,
    }.get(etype, _STEP_COMMON_KEYS)
    out_step = {k: step[k] for k in allowed if k in step}
    q = step.get("question")
    if not isinstance(q, str) or not q:
        errors.append(f"{prefix}.question: 必须是非空字符串")
    elif len(q) > 500:
        errors.append(f"{prefix}.question: 长度须 ≤500")
    expl = step.get("explanation")
    if not isinstance(expl, str):
        errors.append(f"{prefix}.explanation: 必须是字符串")
    elif len(expl) > 400:
        errors.append(f"{prefix}.explanation: 长度须 ≤400")
    if etype == "mcq":
        options = step.get("options")
        if not isinstance(options, list) or len(options) != 4:
            errors.append(f"{prefix}.options: 必须恰好 4 项")
        else:
            for k, opt in enumerate(options):
                if not isinstance(opt, str):
                    errors.append(f"{prefix}.options[{k}]: 必须是字符串")
        ai = step.get("answer_index")
        if (
            not isinstance(ai, int)
            or isinstance(ai, bool)
            or not 0 <= ai <= 3
        ):
            errors.append(f"{prefix}.answer_index: 必须是 0-3 的整数")
    elif etype == "fill_blank":
        if not isinstance(q, str) or q.count("___") != 1:
            errors.append(f"{prefix}.question: 必须恰好包含一个 ___")
        answer = step.get("answer")
        if not isinstance(answer, str) or not answer:
            errors.append(f"{prefix}.answer: 必须是非空字符串")
        elif len(answer) > 100:
            errors.append(f"{prefix}.answer: 长度须 ≤100")
        accepted = step.get("accepted")
        if accepted is not None:
            if not isinstance(accepted, list):
                errors.append(f"{prefix}.accepted: 必须是字符串数组")
            elif len(accepted) > 5:
                errors.append(f"{prefix}.accepted: 最多 5 项")
            else:
                for k, a in enumerate(accepted):
                    if not isinstance(a, str):
                        errors.append(f"{prefix}.accepted[{k}]: 必须是字符串")
    elif etype == "code":
        sc = step.get("starter_code")
        if not isinstance(sc, str):
            errors.append(f"{prefix}.starter_code: 必须是字符串")
        sol = step.get("solution")
        if not isinstance(sol, str) or not sol:
            errors.append(f"{prefix}.solution: 必须是非空字符串")
    return out_step, errors


_LIVE_OPEN_KEYS = (
    "type",
    "question",
    "task",
    "output_spec",
    "constraints",
    "hints",
    "level",
    "source_chunks",
    "source_annotations",
    "reference_solution",
    "rubric",
)
_LEVELS = ("easy", "medium", "hard")


def _validate_source_annotations(value, prefix: str) -> tuple[list, list[str]]:
    """校验 source_annotations 数组（每项 quote/explanation/doc_ref）。"""
    errors: list[str] = []
    out: list[dict] = []
    if not isinstance(value, list):
        return [], [f"{prefix}: 必须是数组"]
    if len(value) > 3:
        errors.append(f"{prefix}: 最多 3 项")
    for i, item in enumerate(value):
        iprefix = f"{prefix}[{i}]"
        if not isinstance(item, dict):
            errors.append(f"{iprefix}: 必须是对象")
            continue
        out_item: dict = {}
        quote = item.get("quote")
        if not isinstance(quote, str) or not quote:
            errors.append(f"{iprefix}.quote: 必须是非空字符串")
        elif len(quote) > 300:
            errors.append(f"{iprefix}.quote: 长度须 ≤300")
        else:
            out_item["quote"] = quote
        expl = item.get("explanation")
        if not isinstance(expl, str) or not expl:
            errors.append(f"{iprefix}.explanation: 必须是非空字符串")
        elif not 80 <= len(expl) <= 500:
            errors.append(f"{iprefix}.explanation: 长度须在 80-500 之间")
        else:
            out_item["explanation"] = expl
        doc_ref = item.get("doc_ref")
        if doc_ref is not None:
            if not isinstance(doc_ref, str):
                errors.append(f"{iprefix}.doc_ref: 必须是字符串")
            elif len(doc_ref) > 200:
                errors.append(f"{iprefix}.doc_ref: 长度须 ≤200")
            else:
                out_item["doc_ref"] = doc_ref
        out.append(out_item)
    return out, errors


def _validate_open_exercise(data: dict) -> tuple[dict, list[str]]:
    """校验 open 开放题（无唯一答案：概念解释、代码设计等）。"""
    errors: list[str] = []
    out = {k: data[k] for k in _LIVE_OPEN_KEYS if k in data}
    q = data.get("question")
    if not isinstance(q, str) or not q:
        errors.append("question: 必须是非空字符串")
    elif len(q) > 500:
        errors.append("question: 长度须 ≤500")

    task = data.get("task")
    if not isinstance(task, str) or not task:
        errors.append("task: 必须是非空字符串")
    elif len(task) > 500:
        errors.append("task: 长度须 ≤500")

    output_spec = data.get("output_spec")
    if not isinstance(output_spec, str) or not output_spec:
        errors.append("output_spec: 必须是非空字符串")
    elif len(output_spec) > 1000:
        errors.append("output_spec: 长度须 ≤1000")

    constraints = data.get("constraints")
    if constraints is None:
        errors.append("constraints: 必须是字符串")
    elif not isinstance(constraints, str):
        errors.append("constraints: 必须是字符串")
    elif len(constraints) > 800:
        errors.append("constraints: 长度须 ≤800")

    hints = data.get("hints")
    if hints is None:
        out["hints"] = []
    elif not isinstance(hints, list):
        errors.append("hints: 必须是字符串数组")
        out["hints"] = []
    else:
        if len(hints) > 3:
            errors.append("hints: 最多 3 项")
        hint_out: list[str] = []
        for i, h in enumerate(hints):
            if not isinstance(h, str):
                errors.append(f"hints[{i}]: 必须是字符串")
            elif len(h) > 200:
                errors.append(f"hints[{i}]: 长度须 ≤200")
            else:
                hint_out.append(h)
        out["hints"] = hint_out

    level = data.get("level")
    if level is None:
        out["level"] = "medium"
    elif level not in _LEVELS:
        errors.append("level: 只能是 easy / medium / hard")
    else:
        out["level"] = level

    chunks = data.get("source_chunks")
    if chunks is None:
        errors.append("source_chunks: 必须是字符串数组")
        out["source_chunks"] = []
    elif not isinstance(chunks, list):
        errors.append("source_chunks: 必须是字符串数组")
        out["source_chunks"] = []
    else:
        if len(chunks) > 5:
            errors.append("source_chunks: 最多 5 项")
        chunk_out: list[str] = []
        for i, c in enumerate(chunks):
            if not isinstance(c, str):
                errors.append(f"source_chunks[{i}]: 必须是字符串")
            elif not c or c.startswith("#") or c.count("#") > 1 or c.endswith("#"):
                errors.append(f"source_chunks[{i}]: 格式应为 path 或 path#标题")
            elif len(c) > 200:
                errors.append(f"source_chunks[{i}]: 长度须 ≤200")
            else:
                chunk_out.append(c)
        out["source_chunks"] = chunk_out

    ann = data.get("source_annotations")
    if ann is None:
        errors.append("source_annotations: 必须是数组")
        out["source_annotations"] = []
    else:
        ann_out, ann_errs = _validate_source_annotations(ann, "source_annotations")
        errors.extend(ann_errs)
        out["source_annotations"] = ann_out

    rs = data.get("reference_solution")
    if rs is not None:
        if not isinstance(rs, str):
            errors.append("reference_solution: 必须是字符串")
        elif len(rs) > 2000:
            errors.append("reference_solution: 长度须 ≤2000")
    rb = data.get("rubric")
    if rb is not None:
        if not isinstance(rb, str):
            errors.append("rubric: 必须是字符串")
        elif len(rb) > 1000:
            errors.append("rubric: 长度须 ≤1000")
    return out, errors


def _validate_optional_fields(data: dict, out: dict, errs: list[str]) -> None:
    """mcq / fill_blank / code 的可选 level 与 source_annotations。"""
    level = data.get("level")
    if level is not None:
        if level not in _LEVELS:
            errs.append("level: 只能是 easy / medium / hard")
        else:
            out["level"] = level
    ann = data.get("source_annotations")
    if ann is not None:
        ann_out, ann_errs = _validate_source_annotations(ann, "source_annotations")
        errs.extend(ann_errs)
        if not ann_errs:
            out["source_annotations"] = ann_out


def validate_live_exercise(data) -> tuple[dict, list[str]]:
    """校验实时生成的单题练习（无 kind 字段）。

    mcq / fill_blank / code 复用 validate_exercise 的同一套规则，
    另接受可选 level 与 source_annotations；open 为结构化开放题型。
    errors 为空即合法。
    """
    if not isinstance(data, dict):
        return {}, ["练习必须是 JSON 对象"]
    etype = data.get("type")
    if etype == "open":
        return _validate_open_exercise(data)
    if etype not in _EXERCISE_TYPES:
        return {}, ["type: 只能是 mcq / fill_blank / code / open"]
    step = dict(data)
    step.setdefault("kind", "exercise")
    out, errs = validate_exercise(step, "")
    _validate_optional_fields(data, out, errs)
    # 实时场景无路径前缀，去掉 "xxx." 形式的前导点。
    out.pop("kind", None)
    return out, [e[1:] if e.startswith(".") else e for e in errs]


def _exercise_loop(messages: list[dict], chat_fn) -> dict:
    """生成回路：解析失败 / 校验失败时把错误文本追加为新一轮 user 消息，重试一次。"""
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
                    "content": "你的输出未通过校验，错误如下，请修正后重新输出完整 JSON：\n"
                    + "\n".join(errors),
                }
            ]
            continue
        exercise, errs = validate_live_exercise(data)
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
        return exercise
    raise CurriculumError(errors)


def generate_live_exercise(ctx_text: str, difficulty: str, topic: str | None, chat_fn) -> dict:
    """调用 chat_fn 生成单题练习并校验；失败时重试一次，否则抛出 CurriculumError。"""
    messages = build_exercise_messages(ctx_text, difficulty, topic, EXERCISE_SCHEMA)
    return _exercise_loop(messages, chat_fn)


def generate_live_variant(
    ctx_text: str, variant_of: dict, difficulty: str, topic: str | None, chat_fn
) -> dict:
    """调用 chat_fn 生成同题变体并校验；失败时重试一次，否则抛出 CurriculumError。

    变体要求改变约束/输入规模/性能要求/错误处理/功能扩展 之一，
    保持难度与知识点，题目不得与原文重复；响应结构与单题一致。
    """
    messages = build_variant_messages(ctx_text, variant_of, difficulty, topic, EXERCISE_SCHEMA)
    return _exercise_loop(messages, chat_fn)


def generate_curriculum(units, opts: dict, chat_fn) -> tuple[dict, int]:
    """调用 chat_fn 生成课程大纲并校验；失败时重试一次，返回 (curriculum, 丢弃 ref 数)。"""
    max_tokens = opts.get("max_context_tokens", 50000)
    excerpts, stats = build_excerpts(units, max_tokens=max_tokens)
    title = opts.get("title") or stats["site"] or "技术课程"
    messages = build_messages(stats, excerpts, title, opts)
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
                    "content": "你的输出未通过校验，错误如下，请修正后重新输出完整 JSON：\n"
                    + "\n".join(errors),
                }
            ]
            continue
        curriculum, errs = validate_curriculum(
            data,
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
        dropped_total = 0
        for lesson in curriculum["lessons"]:
            if "references" not in lesson:
                dropped_total += resolve_lesson_refs(lesson, units)
        return curriculum, dropped_total
    raise CurriculumError(errors)

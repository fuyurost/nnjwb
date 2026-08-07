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


def _unit_header(index: int, unit) -> str:
    """单单元摘要头（索引为全局单元序号）。"""
    return (
        f'### unit {index} path="{unit.path}" title="{unit.title}" '
        f"heading_path={json.dumps(unit.heading_path, ensure_ascii=False)}"
    )


def _per_unit_cap(position: int, max_tokens: int, per_unit_max_chars: int) -> int:
    """批内第 position 个单元的摘录字符上限（随批增长收紧）。"""
    return min(per_unit_max_chars, max(600, max_tokens // max(position, 1)))


def partition_units(units, max_tokens: int, per_unit_max_chars: int = 4000) -> list[list]:
    """把语料单元贪心分桶，每批摘要 token 量 ≈ ≤ max_tokens。

    批内第 k 个单元的摘录字符上限 = min(per_unit_max_chars, max(600, max_tokens // k))，
    随批增长逐步收紧；累计超出预算时回滚并新开一批。
    每个单元恰好落入一个批次（任何单元都不被丢弃）。
    """
    batches: list[list] = []
    current: list = []
    current_tokens = 0
    for i, unit in enumerate(units):
        cap = _per_unit_cap(len(current) + 1, max_tokens, per_unit_max_chars)
        cost = approx_tokens(_unit_header(i, unit)) + approx_tokens(unit.markdown[:cap])
        if current and current_tokens + cost > max_tokens:
            batches.append(current)
            current = []
            current_tokens = 0
            cap = _per_unit_cap(1, max_tokens, per_unit_max_chars)
            cost = approx_tokens(_unit_header(i, unit)) + approx_tokens(unit.markdown[:cap])
        current.append(unit)
        current_tokens += cost
    if current:
        batches.append(current)
    return batches


def build_batch_excerpts(
    batch, start_index: int, max_tokens: int, per_unit_max_chars: int = 4000
) -> str:
    """渲染一个批次的语料摘要（逐单元截断规则与 partition_units 完全一致）。"""
    parts: list[str] = []
    for k, unit in enumerate(batch, 1):
        cap = _per_unit_cap(k, max_tokens, per_unit_max_chars)
        parts.append(f"{_unit_header(start_index + k - 1, unit)}\n{unit.markdown[:cap]}")
    return "\n\n".join(parts)


def _batch_stats(batch, site: str = "") -> dict:
    """单批次的语料统计（build_messages 的 corpus_stats 用）。"""
    return {
        "site": site or (batch[0].site if batch else ""),
        "n": len(batch),
        "total_tokens": sum(approx_tokens(u.markdown) for u in batch),
        "langs": ", ".join(
            sorted({m.group(1) for u in batch for m in _LANG_RE.finditer(u.markdown)})
        ),
    }


# 全覆盖分批的费用预估参数（保守上界）。
_COVERAGE_PROMPT_OVERHEAD_TOKENS = 4000  # 每批 system/user 模板 + schema + 范例的固定开销
_COVERAGE_OUTPUT_TOKENS_PER_LESSON = 2500  # 每课输出规模的保守上界


def estimate_coverage_tokens(units, opts: dict) -> tuple[int, int]:
    """预估全覆盖分批生成的输入/输出 token 量（用于生成前的费用确认）。"""
    max_tokens = opts.get("max_context_tokens", 50000)
    lessons_max = opts.get("lessons_max", 30)
    batches = partition_units(units, max_tokens=max_tokens)
    input_tokens = 0
    start_index = 0
    for batch in batches:
        input_tokens += approx_tokens(build_batch_excerpts(batch, start_index, max_tokens))
        start_index += len(batch)
    input_tokens += _COVERAGE_PROMPT_OVERHEAD_TOKENS * len(batches)
    output_tokens = lessons_max * len(batches) * _COVERAGE_OUTPUT_TOKENS_PER_LESSON
    return input_tokens, output_tokens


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
        header = _unit_header(i, unit)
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


def verify_quotes(annotations: list, units, quote_required: bool = False) -> int:
    """校验批注引用的真实性，就地移除无效项并返回移除数。

    - doc_ref（"path" 或 "path#标题"）必须能解析到语料单元（针对全部单元解析）；
    - quote 存在时，折叠空白后必须是目标单元原文的子串，否则移除；
    - quote_required=True（开放题 source_annotations，schema 要求 quote）时，
      doc_ref 缺失同样视为无效；quote_required=False（代码审查批注，doc_ref 允许 null）时，
      缺失/为 null 的 doc_ref 直接保留。
    """
    invalid = 0
    if not isinstance(annotations, list):
        return 0
    kept: list[dict] = []
    for ann in annotations:
        if not isinstance(ann, dict):
            invalid += 1
            continue
        doc_ref = ann.get("doc_ref")
        has_doc_ref = isinstance(doc_ref, str) and bool(doc_ref.strip())
        unit = None
        if has_doc_ref:
            resolved, _dropped = resolve_refs([doc_ref], units)
            unit = resolved[0] if resolved else None
            if unit is None:
                invalid += 1  # doc_ref 给出了但无法解析 → 无效
                continue
        quote = ann.get("quote")
        has_quote = isinstance(quote, str) and bool(quote.strip())
        if has_quote:
            if unit is None:
                invalid += 1  # 有 quote 但缺少 doc_ref → 无法锚定
                continue
            quote_norm = " ".join(quote.split())
            unit_norm = " ".join(unit.markdown.split())
            if quote_norm not in unit_norm:
                invalid += 1
                continue
        elif not has_doc_ref and quote_required:
            invalid += 1  # source_annotations 要求 doc_ref
            continue
        kept.append(ann)
    if len(kept) != len(annotations):
        annotations[:] = kept
    return invalid


def verify_source_annotations(lesson: dict, units) -> int:
    """校验一课中所有 source_annotations 的原文引用真实性；返回无效条数。

    无效项（doc_ref 无法解析 / quote 不在原文中 / 缺 doc_ref）就地移除；
    某步的全部批注都被移除时，删除该步的 source_annotations 键。
    """
    invalid = 0
    for step in lesson.get("steps", []):
        anns = step.get("source_annotations")
        if not isinstance(anns, list) or not anns:
            continue
        invalid += verify_quotes(anns, units, quote_required=True)
        if not anns:
            step.pop("source_annotations", None)
    return invalid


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
            verify_source_annotations(lesson, units)
        return curriculum, dropped_total
    raise CurriculumError(errors)


def _dedupe_lessons(lessons: list[dict]) -> tuple[list[dict], int]:
    """按精确 id 与归一化标题（折叠空白、小写）去重，保留首次出现；返回 (保留, 丢弃数)。"""
    seen_ids: set[str] = set()
    seen_titles: set[str] = set()
    kept: list[dict] = []
    dropped = 0
    for lesson in lessons:
        lid = lesson.get("id", "")
        ntitle = " ".join((lesson.get("title") or "").lower().split())
        if lid in seen_ids or (ntitle and ntitle in seen_titles):
            dropped += 1
            continue
        seen_ids.add(lid)
        if ntitle:
            seen_titles.add(ntitle)
        kept.append(lesson)
    return kept, dropped


def generate_curriculum_coverage(units, opts: dict, chat_fn) -> tuple[dict, int, dict]:
    """分批全覆盖生成课程大纲。

    语料按 max_context_tokens 预算分成多批，逐批调用 chat_fn 生成并校验
    （每批失败重试一次，两次失败抛 CurriculumError 并指明批次）；
    合并全部课程后按 id / 归一化标题去重、整体校验、引用解析（针对全部单元）、
    原文引用真实性校验。
    返回 (curriculum, 丢弃的 corpus_refs 数, stats)；stats 含
    batches / units_covered / lessons_total / invalid_annotations。
    """
    max_tokens = opts.get("max_context_tokens", 50000)
    lessons_max = opts.get("lessons_max", 30)
    exercises_per_lesson = opts.get("exercises_per_lesson", 4)
    site = units[0].site if units else ""
    title = opts.get("title") or site or "技术课程"
    batches = partition_units(units, max_tokens=max_tokens)
    n_batches = len(batches)
    if n_batches == 0:
        raise CurriculumError(["语料为空，无法生成课程"])
    all_lessons: list[dict] = []
    batch_curricula: list[dict] = []
    for k, batch in enumerate(batches, 1):
        start_index = sum(len(b) for b in batches[: k - 1])
        excerpts = build_batch_excerpts(batch, start_index, max_tokens)
        stats = _batch_stats(batch, site=site)
        messages = build_messages(stats, excerpts, title, opts)
        messages[-1] = {
            **messages[-1],
            "content": messages[-1]["content"]
            + f"\n\n本次为分批生成第 {k}/{n_batches} 批："
            f"请为本批语料单元设计教学大纲（2-{lessons_max} 课），题目与讲解必须基于本批语料。",
        }
        errors: list[str] = []
        ok = False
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
                lessons_max=lessons_max,
                exercises_per_lesson=exercises_per_lesson,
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
            all_lessons.extend(curriculum["lessons"])
            batch_curricula.append(curriculum)
            ok = True
            break
        if not ok:
            raise CurriculumError([f"第 {k}/{n_batches} 批生成失败"] + errors)
    kept, dropped_dupes = _dedupe_lessons(all_lessons)
    if dropped_dupes:
        print(f"批量生成去重：丢弃 {dropped_dupes} 个重复课程", file=sys.stderr)
    whole: dict = {"title": title, "lessons": kept}
    subtitle = next(
        (
            c.get("subtitle")
            for c in batch_curricula
            if isinstance(c.get("subtitle"), str) and c.get("subtitle")
        ),
        None,
    )
    if subtitle:
        whole["subtitle"] = subtitle
    whole["tech"] = next(
        (
            c.get("tech")
            for c in batch_curricula
            if isinstance(c.get("tech"), str) and c.get("tech")
        ),
        "技术课程",
    )
    curriculum, errs = validate_curriculum(
        whole,
        lessons_max=min(300, lessons_max * n_batches),
        exercises_per_lesson=exercises_per_lesson,
    )
    if errs:
        raise CurriculumError(errs)
    dropped_total = 0
    invalid_annotations = 0
    for lesson in curriculum["lessons"]:
        if "references" not in lesson:
            dropped_total += resolve_lesson_refs(lesson, units)
        invalid_annotations += verify_source_annotations(lesson, units)
    stats = {
        "batches": n_batches,
        "units_covered": len(units),
        "lessons_total": len(curriculum["lessons"]),
        "invalid_annotations": invalid_annotations,
    }
    return curriculum, dropped_total, stats

"""实时教学服务：静态页面 + 答疑 / 实时出题 / 开放题批改 API（纯标准库）。"""

from __future__ import annotations

import json
import re
import sys
import threading
import urllib.parse
import uuid
from dataclasses import dataclass
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

from .corpus import Unit
from .curriculum import (
    generate_live_exercise,
    generate_live_variant,
    strip_fences,
    verify_quotes,
)
from .prompts import (
    EXERCISE_SCHEMA,
    build_ask_messages,
    build_check_messages,
    build_concept_messages,
    build_exam_messages,
    build_exercise_messages,
    build_grand_exam_messages,
    build_grand_review_messages,
    build_install_suggestion_messages,
    build_review_messages,
)
from .sandbox import run_cases

MAX_BODY_BYTES = 1024 * 1024  # 请求体上限 1 MiB
MAX_HISTORY_MESSAGES = 10
_LESSON_TEXT_MAX_CHARS = 8000

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_WORD_RE = re.compile(r"[a-zA-Z0-9_]{2,}")
_DIFFICULTIES = ("easy", "medium", "hard")


@dataclass
class ServerContext:
    """serve 命令注入给服务器的上下文。"""

    curriculum: dict
    units: list[Unit]
    chat_fn: Callable[[list[dict]], str]


def create_server(host: str, port: int, out_dir: Path, ctx: ServerContext) -> ThreadingHTTPServer:
    """创建 ThreadingHTTPServer；port=0 时实际端口见 server.server_address。"""
    server = ThreadingHTTPServer((host, port), _Handler)
    server.out_dir = Path(out_dir)
    server.ctx = ctx
    server.error_lock = threading.Lock()
    # 大测验会话（内存态）：session_id → {problems, created_at}。
    # 单用户本地使用，内存存储足够；重启后会话自然失效。
    server.grand_sessions: dict[str, dict] = {}
    server.daemon_threads = True
    return server


def _query_terms(question: str) -> list[str]:
    """把问题拆成检索词：ASCII 词元 + CJK 相邻二元组，去重保序。

    同一术语重复出现不应放大分数，故去重。
    """
    q = question.lower()
    terms = _WORD_RE.findall(q)
    terms += [
        q[i : i + 2]
        for i in range(len(q) - 1)
        if _CJK_RE.fullmatch(q[i]) and _CJK_RE.fullmatch(q[i + 1])
    ]
    seen: set[str] = set()
    return [t for t in terms if not (t in seen or seen.add(t))]


def score_units(question: str, units) -> list[tuple[Unit, int]]:
    """关键词打分：ASCII 词元 + CJK 相邻二元组，按命中数降序（同分按 path 升序）。

    返回 [(unit, score), ...]，只含命中（score > 0）的单元。
    """
    terms = _query_terms(question)
    scored: list[tuple[Unit, int]] = []
    for unit in units:
        body = unit.markdown.lower()
        score = sum(body.count(term) for term in terms)
        if score > 0:
            scored.append((unit, score))
    scored.sort(key=lambda item: (-item[1], item[0].path))
    return scored


def retrieve_context(question: str, units, k: int = 3, max_chars: int = 1500) -> str:
    """关键词检索：按命中数取前 k 个单元，渲染成 markdown 上下文块。

    无命中时返回固定提示语。
    """
    scored = score_units(question, units)
    if not scored:
        return "（语料中未找到相关单元）"
    blocks = [
        f"### 单元 path={unit.path} title={unit.title}\n{unit.markdown[:max_chars]}"
        for unit, _score in scored[:k]
    ]
    return "\n\n".join(blocks)


_SNIPPET_CHARS = 200
_SNIPPET_LEAD = 40


def _unit_snippet(unit: Unit, terms: list[str], limit: int = _SNIPPET_CHARS) -> str:
    """围绕首个命中词取片段（约 limit 字符）；无命中时取正文开头。

    前后被截断处加省略号，保证片段包含检索命中上下文。
    """
    body = unit.markdown
    low = body.lower()
    pos = -1
    for term in terms:
        p = low.find(term)
        if p >= 0 and (pos < 0 or p < pos):
            pos = p
    if pos < 0:
        pos = 0
    start = max(0, pos - _SNIPPET_LEAD)
    snippet = body[start : start + limit]
    if start > 0:
        snippet = "…" + snippet
    if start + limit < len(body):
        snippet = snippet + "…"
    return snippet


def sanitize_history(history) -> list[dict]:
    """历史消息清洗：最多 10 条，只保留 user/assistant 角色与字符串内容。"""
    if not isinstance(history, list):
        return []
    out: list[dict] = []
    for msg in history:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            continue
        out.append({"role": role, "content": content})
        if len(out) >= MAX_HISTORY_MESSAGES:
            break
    return out


def render_lesson_text(lesson: dict) -> str:
    """把一课渲染成纯文本上下文：概述 + teach 步 markdown + 练习题目/解析。"""
    parts: list[str] = [f"标题：{lesson.get('title', '')}", f"概述：{lesson.get('summary', '')}"]
    for step in lesson.get("steps", []):
        if step.get("kind") == "teach":
            md = step.get("markdown", "")
            if md:
                parts.append(md)
        elif step.get("kind") == "exercise":
            q = step.get("question", "")
            if q:
                parts.append(f"练习题：{q}")
            expl = step.get("explanation", "")
            if expl:
                parts.append(f"解析：{expl}")
    return "\n\n".join(parts)[:_LESSON_TEXT_MAX_CHARS]


def parse_check_result(content: str) -> dict | None:
    """解析批改 JSON；verdict 非法或缺字段时返回 None。"""
    text = strip_fences(content)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    verdict = data.get("verdict")
    if verdict not in ("correct", "partial", "wrong"):
        return None
    feedback = data.get("feedback")
    suggestion = data.get("suggestion")
    if not isinstance(feedback, str):
        feedback = ""
    if not isinstance(suggestion, str):
        suggestion = ""
    return {"verdict": verdict, "feedback": feedback, "suggestion": suggestion}


def parse_exam_result(content: str) -> dict | None:
    """解析考试批改 JSON；results 为空/缺 qid/verdict 非法时返回 None。"""
    text = strip_fences(content)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    results = data.get("results")
    if not isinstance(results, list) or not results:
        return None
    out_results: list[dict] = []
    for item in results:
        if not isinstance(item, dict):
            return None
        qid = item.get("qid")
        verdict = item.get("verdict")
        if not isinstance(qid, str) or not qid:
            return None
        if verdict not in ("correct", "partial", "wrong"):
            return None
        solution = item.get("solution")
        concept = item.get("concept")
        concept_explanation = item.get("concept_explanation")
        out_results.append(
            {
                "qid": qid,
                "verdict": verdict,
                "solution": solution if isinstance(solution, str) else "",
                "concept": concept if isinstance(concept, str) else "",
                "concept_explanation": concept_explanation if isinstance(concept_explanation, str) else "",
            }
        )
    stats = data.get("stats")
    out_stats: list[dict] = []
    if isinstance(stats, list):
        for s in stats:
            if not isinstance(s, dict):
                continue
            concept = s.get("concept")
            if not isinstance(concept, str) or not concept:
                continue
            refs = s.get("question_refs")
            out_stats.append(
                {
                    "concept": concept,
                    "wrong_count": s.get("wrong_count") if isinstance(s.get("wrong_count"), int) else 0,
                    "total": s.get("total") if isinstance(s.get("total"), int) else 0,
                    "percent": s.get("percent") if isinstance(s.get("percent"), (int, float)) else 0,
                    "question_refs": refs if isinstance(refs, list) else [],
                }
            )
    return {"results": out_results, "stats": out_stats}


def parse_concept_result(content: str) -> str | None:
    """解析概念提取 JSON；concept 缺失/非字符串时返回 None。"""
    text = strip_fences(content)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    concept = data.get("concept")
    if not isinstance(concept, str) or not concept.strip():
        return None
    return concept


_LANG_ALIASES = {
    "py": "python",
    "python": "python",
    "python3": "python",
    "js": "javascript",
    "javascript": "javascript",
    "node": "javascript",
    "go": "go",
    "golang": "go",
    "rust": "rust",
    "rs": "rust",
    "java": "java",
    "cpp": "cpp",
    "c++": "cpp",
    "cc": "cpp",
    "c": "cpp",
    "cxx": "cpp",
}

_LANG_DISPLAY = {
    "python": "Python",
    "javascript": "JavaScript",
    "go": "Go",
    "rust": "Rust",
    "java": "Java",
    "cpp": "C++",
    "unknown": "未知（按通用代码审查）",
}


def _detect_language(code: str) -> str:
    """从代码围栏或关键字粗判语言；返回 python/javascript/go/rust/java/cpp/unknown。

    优先读代码围栏的 ```lang 提示，其次按语法特征顺序匹配。
    """
    text = code or ""
    fence = re.search(r"^```([A-Za-z0-9_+#-]*)", text, re.M)
    if fence:
        lang = _LANG_ALIASES.get(fence.group(1).strip().lower())
        if lang:
            return lang
    if re.search(r"^\s*(def |print\(|import )", text, re.M):
        return "python"
    if re.search(r"\bpackage main\b|\bfunc main\b", text):
        return "go"
    if re.search(r"\bfn main\b", text):
        return "rust"
    if re.search(r"\bpublic\s+class\b|\bSystem\.out\b", text):
        return "java"
    if re.search(r"#include|\bint main\b", text):
        return "cpp"
    if re.search(r"\bconst\b|=>", text):
        return "javascript"
    return "unknown"


_REVIEW_TYPES = ("explain", "error", "improve", "complexity")
_REVIEW_COMPLEXITY_FIELDS = ("scale", "ops", "time")


def validate_review_result(data) -> tuple[dict, list[str]]:
    """校验代码审查 JSON；返回 (规范化结果, 错误列表)。

    annotations 必须非空，每项 line ≥1 / type 合法 / title+text+concrete_explanation
    非空字符串；fixed_code 非空；complexity 至少两档且每项三字段均为字符串。
    """
    errs: list[str] = []
    if not isinstance(data, dict):
        return {}, ["根对象必须是 JSON 对象"]
    annotations = data.get("annotations")
    if not isinstance(annotations, list) or not annotations:
        errs.append("annotations 必须是非空数组")
        annotations = []
    out_ann: list[dict] = []
    for i, a in enumerate(annotations):
        if not isinstance(a, dict):
            errs.append(f"annotations[{i}] 必须是对象")
            continue
        line = a.get("line")
        if not isinstance(line, int) or isinstance(line, bool) or line < 1:
            errs.append(f"annotations[{i}].line 必须是 ≥1 的整数")
            line = 0
        atype = a.get("type")
        if atype not in _REVIEW_TYPES:
            errs.append(f"annotations[{i}].type 必须是 explain/error/improve/complexity")
            atype = ""
        title = a.get("title")
        if not isinstance(title, str) or not title.strip():
            errs.append(f"annotations[{i}].title 必须是非空字符串")
            title = ""
        text = a.get("text")
        if not isinstance(text, str) or not text.strip():
            errs.append(f"annotations[{i}].text 必须是非空字符串")
            text = ""
        concrete_explanation = a.get("concrete_explanation")
        if not isinstance(concrete_explanation, str) or not concrete_explanation.strip():
            errs.append(f"annotations[{i}].concrete_explanation 必须是非空字符串")
            concrete_explanation = ""
        doc_ref = a.get("doc_ref")
        if doc_ref is not None and not isinstance(doc_ref, str):
            errs.append(f"annotations[{i}].doc_ref 必须是字符串或 null")
            doc_ref = None
        out_ann.append(
            {
                "line": line,
                "type": atype,
                "title": title,
                "text": text,
                "concrete_explanation": concrete_explanation,
                "doc_ref": doc_ref,
            }
        )
    fixed_code = data.get("fixed_code")
    if not isinstance(fixed_code, str) or not fixed_code.strip():
        errs.append("fixed_code 必须是非空字符串")
        fixed_code = ""
    complexity = data.get("complexity")
    if not isinstance(complexity, list) or len(complexity) < 2:
        errs.append("complexity 必须是至少 2 项的数组（规模推演至少两档）")
        complexity = []
    out_cx: list[dict] = []
    for i, c in enumerate(complexity):
        if not isinstance(c, dict):
            errs.append(f"complexity[{i}] 必须是对象")
            continue
        row: dict = {}
        for key in _REVIEW_COMPLEXITY_FIELDS:
            val = c.get(key)
            if not isinstance(val, str) or not val.strip():
                errs.append(f"complexity[{i}].{key} 必须是非空字符串")
                row[key] = ""
            else:
                row[key] = val
        out_cx.append(row)
    return {"annotations": out_ann, "fixed_code": fixed_code, "complexity": out_cx}, errs


def _corpus_high_freq_concepts(units, top: int = 5) -> list[str]:
    """从语料单元标题提取高频概念：CJK 相邻二元组 + ASCII 词，按词频降序取前 top 个。"""
    freq: dict[str, int] = {}
    for unit in units:
        title = getattr(unit, "title", "") or ""
        for w in _WORD_RE.findall(title):
            freq[w] = freq.get(w, 0) + 1
        for i in range(len(title) - 1):
            if _CJK_RE.fullmatch(title[i]) and _CJK_RE.fullmatch(title[i + 1]):
                bigram = title[i : i + 2]
                freq[bigram] = freq.get(bigram, 0) + 1
    ranked = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
    return [c for c, _n in ranked[:top]]


def _corpus_topics(units, limit: int = 20) -> str:
    """把语料单元标题/路径渲染成出题背景可用的主题清单。"""
    lines = [f"- {u.title}（{u.path}）" for u in units[:limit] if getattr(u, "title", "")]
    return "\n".join(lines)


def validate_grand_exam(data) -> tuple[list[dict], list[str]]:
    """校验大测验出题 JSON；返回 (规范化 problems, 错误列表)。

    要求：problems 为 1-3 项的数组；每题 id/title/task/input_spec/output_spec/
    required_concept 非空；hidden_cases 为 3-5 项且每项 input/expected 均为字符串。
    """
    errs: list[str] = []
    if not isinstance(data, dict):
        return [], ["根对象必须是 JSON 对象"]
    problems = data.get("problems")
    if not isinstance(problems, list) or not problems:
        return [], ["problems 必须是非空数组"]
    if len(problems) > 3:
        return [], ["problems 最多 3 道"]
    out: list[dict] = []
    for i, p in enumerate(problems):
        if not isinstance(p, dict):
            errs.append(f"problems[{i}] 必须是对象")
            continue
        norm: dict = {}
        for key in (
            "id",
            "title",
            "background",
            "task",
            "input_spec",
            "output_spec",
            "constraints",
            "sample_input",
            "sample_output",
            "required_concept",
        ):
            val = p.get(key)
            if not isinstance(val, str):
                val = ""
            norm[key] = val
        for key in ("id", "title", "task", "input_spec", "output_spec", "required_concept"):
            if not norm[key].strip():
                errs.append(f"problems[{i}].{key} 必须是非空字符串")
        hidden = p.get("hidden_cases")
        if not isinstance(hidden, list) or not (3 <= len(hidden) <= 5):
            errs.append(f"problems[{i}].hidden_cases 必须是 3-5 项的数组")
            hidden = []
        norm_hidden: list[dict] = []
        for j, hc in enumerate(hidden):
            if not isinstance(hc, dict):
                errs.append(f"problems[{i}].hidden_cases[{j}] 必须是对象")
                continue
            inp = hc.get("input")
            exp = hc.get("expected")
            if not isinstance(inp, str) or not isinstance(exp, str):
                errs.append(f"problems[{i}].hidden_cases[{j}] 的 input/expected 必须是字符串")
                continue
            norm_hidden.append({"input": inp, "expected": exp})
        norm["hidden_cases"] = norm_hidden
        out.append(norm)
    return out, errs


def validate_grand_review(data) -> tuple[dict, list[str]]:
    """校验大测验综合审查 JSON；返回 (规范化结果, 错误列表)。

    verdict 必须 pass/partial/fail；annotations 非空且逐项锚定行；
    complexity 至少两档；solution 非空；concept_feedback 逐项 concept/status 合法。
    """
    errs: list[str] = []
    if not isinstance(data, dict):
        return {}, ["根对象必须是 JSON 对象"]
    verdict = data.get("verdict")
    if verdict not in ("pass", "partial", "fail"):
        errs.append("verdict 必须是 pass/partial/fail")
        verdict = ""
    annotations = data.get("annotations")
    if not isinstance(annotations, list) or not annotations:
        errs.append("annotations 必须是非空数组")
        annotations = []
    out_ann: list[dict] = []
    for i, a in enumerate(annotations):
        if not isinstance(a, dict):
            errs.append(f"annotations[{i}] 必须是对象")
            continue
        line = a.get("line")
        if not isinstance(line, int) or isinstance(line, bool) or line < 1:
            errs.append(f"annotations[{i}].line 必须是 ≥1 的整数")
            line = 0
        atype = a.get("type")
        if atype not in _REVIEW_TYPES:
            errs.append(f"annotations[{i}].type 必须是 explain/error/improve/complexity")
            atype = ""
        title = a.get("title")
        if not isinstance(title, str) or not title.strip():
            errs.append(f"annotations[{i}].title 必须是非空字符串")
            title = ""
        text = a.get("text")
        if not isinstance(text, str) or not text.strip():
            errs.append(f"annotations[{i}].text 必须是非空字符串")
            text = ""
        concrete_explanation = a.get("concrete_explanation")
        if not isinstance(concrete_explanation, str) or not concrete_explanation.strip():
            errs.append(f"annotations[{i}].concrete_explanation 必须是非空字符串")
            concrete_explanation = ""
        doc_ref = a.get("doc_ref")
        if doc_ref is not None and not isinstance(doc_ref, str):
            errs.append(f"annotations[{i}].doc_ref 必须是字符串或 null")
            doc_ref = None
        out_ann.append(
            {
                "line": line,
                "type": atype,
                "title": title,
                "text": text,
                "concrete_explanation": concrete_explanation,
                "doc_ref": doc_ref,
            }
        )
    complexity = data.get("complexity")
    if not isinstance(complexity, list) or len(complexity) < 2:
        errs.append("complexity 必须是至少 2 项的数组（规模推演至少两档）")
        complexity = []
    out_cx: list[dict] = []
    for i, c in enumerate(complexity):
        if not isinstance(c, dict):
            errs.append(f"complexity[{i}] 必须是对象")
            continue
        row: dict = {}
        for key in _REVIEW_COMPLEXITY_FIELDS:
            val = c.get(key)
            if not isinstance(val, str) or not val.strip():
                errs.append(f"complexity[{i}].{key} 必须是非空字符串")
                row[key] = ""
            else:
                row[key] = val
        out_cx.append(row)
    solution = data.get("solution")
    if not isinstance(solution, str) or not solution.strip():
        errs.append("solution 必须是非空字符串")
        solution = ""
    concept_feedback = data.get("concept_feedback")
    if not isinstance(concept_feedback, list):
        errs.append("concept_feedback 必须是数组")
        concept_feedback = []
    out_cf: list[dict] = []
    for i, cf in enumerate(concept_feedback):
        if not isinstance(cf, dict):
            errs.append(f"concept_feedback[{i}] 必须是对象")
            continue
        concept = cf.get("concept")
        if not isinstance(concept, str) or not concept.strip():
            errs.append(f"concept_feedback[{i}].concept 必须是非空字符串")
            concept = ""
        status = cf.get("status")
        if status not in ("correct", "wrong"):
            errs.append(f"concept_feedback[{i}].status 必须是 correct/wrong")
            status = ""
        note = cf.get("note")
        if not isinstance(note, str):
            note = ""
        out_cf.append({"concept": concept, "status": status, "note": note})
    return (
        {
            "verdict": verdict,
            "annotations": out_ann,
            "complexity": out_cx,
            "solution": solution,
            "concept_feedback": out_cf,
        },
        errs,
    )


def parse_install_suggestion(content: str) -> dict | None:
    """解析环境建议 JSON；suggestion 缺失/非字符串时返回 None。"""
    text = strip_fences(content)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    suggestion = data.get("suggestion")
    if not isinstance(suggestion, str) or not suggestion.strip():
        return None
    return {"suggestion": suggestion}


_EXAM_BLIND_STRIP = ("answer_index", "answer", "accepted", "solution", "reference_solution", "explanation", "source_annotations")


def _sample_exam_questions(curriculum: dict, count: int, lesson_ids: list[str] | None = None) -> list[dict]:
    """从课程练习步中采样考试题（跨课轮转、保持课程内顺序），并做盲答清洗。

    返回的题目只含 qid / lesson_id / type / question / options（mcq）与
    task / output_spec / constraints / hints（open/code），绝不携带答案与原文锚点。
    """
    if not isinstance(count, int) or isinstance(count, bool):
        count = 5
    count = max(1, min(count, 10))
    lessons = curriculum.get("lessons", [])
    if lesson_ids:
        ids = set(lesson_ids)
        lessons = [l for l in lessons if l.get("id") in ids]
    pools: list[tuple[str, list[dict]]] = []
    for lesson in lessons:
        steps = [s for s in lesson.get("steps", []) if s.get("kind") == "exercise"]
        if steps:
            pools.append((lesson.get("id", ""), steps))
    picked: list[tuple[str, dict]] = []
    idx = 0
    while len(picked) < count:
        progressed = False
        for lesson_id, steps in pools:
            if idx < len(steps):
                picked.append((lesson_id, steps[idx]))
                progressed = True
                if len(picked) >= count:
                    break
        if not progressed:
            break
        idx += 1
    out: list[dict] = []
    for n, (lesson_id, step) in enumerate(picked):
        q: dict = {
            "qid": f"Q{n + 1}",
            "lesson_id": lesson_id,
            "type": step.get("type"),
            "question": step.get("question", ""),
        }
        if step.get("type") == "mcq":
            q["options"] = step.get("options", [])
        if step.get("type") in ("open", "code"):
            for key in ("task", "output_spec", "constraints", "hints"):
                val = step.get(key)
                if val is not None:
                    q[key] = val
        out.append(q)
    return out


def _iso_now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_error_book(out_dir) -> list[dict]:
    """读取错题本；文件缺失/损坏时返回空列表。"""
    path = Path(out_dir) / "error_book.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, list):
        return []
    return [e for e in data if isinstance(e, dict)]


def save_error_book(out_dir, entries: list[dict]) -> None:
    """覆盖写错题本（调用方负责加锁）。"""
    path = Path(out_dir) / "error_book.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")


def _add_error(out_dir, concept: str, question_ref: str, source: str) -> None:
    """追加一条未解决错误（只增不减）。"""
    entries = load_error_book(out_dir)
    entries.append(
        {
            "id": datetime.now().strftime("%Y%m%d%H%M%S%f") + "-" + str(len(entries)),
            "concept": concept,
            "question_ref": question_ref,
            "source": source,
            "status": "open",
            "created_at": _iso_now(),
            "resolved_at": None,
        }
    )
    save_error_book(out_dir, entries)


def _resolve_concept(out_dir, concept: str) -> int:
    """把同一概念的全部未解决条目标记 resolved；返回解决的条数。"""
    entries = load_error_book(out_dir)
    now = _iso_now()
    changed = 0
    for e in entries:
        if e.get("status") == "open" and e.get("concept") == concept:
            e["status"] = "resolved"
            e["resolved_at"] = now
            changed += 1
    if changed:
        save_error_book(out_dir, entries)
    return changed


def _norm_ref(s) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


def _resolve_question(out_dir, question_ref: str) -> int:
    """按题目文本匹配未解决条目并标记 resolved；返回解决的条数。"""
    target = _norm_ref(question_ref)
    if not target:
        return 0
    entries = load_error_book(out_dir)
    now = _iso_now()
    changed = 0
    for e in entries:
        if e.get("status") != "open":
            continue
        ref = _norm_ref(e.get("question_ref"))
        if ref and (ref == target or target in ref or ref in target):
            e["status"] = "resolved"
            e["resolved_at"] = now
            changed += 1
    if changed:
        save_error_book(out_dir, entries)
    return changed


def _llm_error_message(exc: Exception) -> str:
    text = str(exc).strip() or type(exc).__name__
    if len(text) > 500:
        text = text[:500] + "…"
    return f"AI 服务调用失败: {text}"


class _Handler(BaseHTTPRequestHandler):
    server_version = "nnjwb"

    # ---- 日志：保持安静，仅错误（4xx/5xx 与底层异常）打到 stderr ----

    def log_message(self, fmt, *args):
        sys.stderr.write(
            "%s - - [%s] %s\n"
            % (self.address_string(), self.log_date_time_string(), fmt % args)
        )

    def log_request(self, code="-", size="-"):
        if isinstance(code, int) and code >= 400:
            super().log_request(code, size)

    # ---- 响应工具 ----

    def _send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._responded = True
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, code: int, message: str) -> None:
        self._send_json(code, {"error": message})

    def _read_body(self) -> str | None:
        """读取请求体；超限/无效时已发送错误响应并返回 None。"""
        raw = self.headers.get("Content-Length")
        if raw is None:
            return ""
        try:
            length = int(raw)
        except ValueError:
            self._send_error(400, "Content-Length 无效")
            return None
        if length > MAX_BODY_BYTES:
            self._send_error(413, "请求体过大（超过 1 MiB）")
            return None
        return self.rfile.read(length).decode("utf-8", errors="replace")

    def _parse_object(self) -> dict | None:
        """读取并解析 JSON 对象；失败时已发送 400/413 并返回 None。"""
        body = self._read_body()
        if body is None:
            return None
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            self._send_error(400, "请求体必须是合法 JSON")
            return None
        if not isinstance(data, dict):
            self._send_error(400, "请求体必须是 JSON 对象")
            return None
        return data

    def _serve_file(self, path: Path, content_type: str) -> None:
        try:
            data = path.read_bytes()
        except OSError:
            self._send_error(404, "未找到该资源")
            return
        self._responded = True
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    # ---- 业务辅助 ----

    def _lesson_label(self, lesson_id) -> str:
        if not isinstance(lesson_id, str) or not lesson_id:
            return ""
        for lesson in self.server.ctx.curriculum.get("lessons", []):
            if lesson.get("id") == lesson_id:
                return lesson.get("title", lesson_id)
        return ""

    def _lesson_text(self, lesson_id, topic) -> str:
        """组装出题上下文：优先指定 lesson，其次按 topic 检索语料，最后回退到课程概览。"""
        if isinstance(lesson_id, str) and lesson_id:
            for lesson in self.server.ctx.curriculum.get("lessons", []):
                if lesson.get("id") == lesson_id:
                    return render_lesson_text(lesson)
        if isinstance(topic, str) and topic.strip():
            return retrieve_context(topic, self.server.ctx.units)
        parts = [f"课程：{self.server.ctx.curriculum.get('title', '')}"]
        for lesson in self.server.ctx.curriculum.get("lessons", []):
            parts.append(f"### {lesson.get('title', '')}：{lesson.get('summary', '')}")
        return "\n\n".join(parts)

    # ---- 路由 ----

    def do_GET(self):
        try:
            if self.path == "/":
                self._serve_file(self.server.out_dir / "index.html", "text/html; charset=utf-8")
            elif self.path == "/curriculum.json":
                self._serve_file(
                    self.server.out_dir / "curriculum.json", "application/json; charset=utf-8"
                )
            elif self.path == "/api/health":
                self._send_json(
                    200,
                    {"ok": True, "lessons": len(self.server.ctx.curriculum.get("lessons", []))},
                )
            elif self.path == "/api/errors":
                self._handle_errors_get()
            elif self.path.startswith("/api/units"):
                self._handle_units_get()
            elif self.path.startswith("/api/unit"):
                self._handle_unit_get()
            else:
                self._send_error(404, "未找到该资源")
        except Exception:
            if not getattr(self, "_responded", False):
                self._send_error(500, "服务器内部错误")

    def do_POST(self):
        try:
            if self.path == "/api/health":
                self._read_body()  # 读取并丢弃请求体，保持连接状态一致
                self._send_json(
                    200,
                    {"ok": True, "lessons": len(self.server.ctx.curriculum.get("lessons", []))},
                )
            elif self.path == "/api/ask":
                self._handle_ask()
            elif self.path == "/api/exercise":
                self._handle_exercise()
            elif self.path == "/api/check":
                self._handle_check()
            elif self.path == "/api/exam":
                self._handle_exam()
            elif self.path == "/api/exam/submit":
                self._handle_exam_submit()
            elif self.path == "/api/errors":
                self._handle_errors_post()
            elif self.path == "/api/errors/resolve":
                self._handle_errors_resolve()
            elif self.path == "/api/review":
                self._handle_review()
            elif self.path == "/api/grand-exam":
                self._handle_grand_exam()
            elif self.path == "/api/grand-exam/submit":
                self._handle_grand_exam_submit()
            else:
                self._send_error(404, "未找到该资源")
        except Exception:
            if not getattr(self, "_responded", False):
                self._send_error(500, "服务器内部错误")

    # ---- 各 API 实现 ----

    def _handle_ask(self):
        data = self._parse_object()
        if data is None:
            return
        question = data.get("question")
        if not isinstance(question, str) or not question.strip():
            self._send_error(400, "question: 必须是非空字符串")
            return
        lesson_label = self._lesson_label(data.get("lesson_id"))
        history = sanitize_history(data.get("history"))
        ctx_text = retrieve_context(question, self.server.ctx.units)
        messages = build_ask_messages(ctx_text, lesson_label, history, question)
        try:
            answer = self.server.ctx.chat_fn(messages)
        except Exception as exc:
            self._send_error(500, _llm_error_message(exc))
            return
        self._send_json(200, {"answer": answer})

    def _handle_exercise(self):
        data = self._parse_object()
        if data is None:
            return
        difficulty = data.get("difficulty")
        if difficulty is None:
            difficulty = "medium"
        if difficulty not in _DIFFICULTIES:
            self._send_error(400, "difficulty: 只能是 easy / medium / hard")
            return
        topic = data.get("topic")
        if topic is not None and (not isinstance(topic, str) or not topic.strip()):
            self._send_error(400, "topic: 必须是非空字符串")
            return
        variant_of = data.get("variant_of")
        if variant_of is not None:
            if not isinstance(variant_of, dict):
                self._send_error(400, "variant_of: 必须是对象")
                return
            vq = variant_of.get("question")
            if not isinstance(vq, str) or not vq.strip():
                self._send_error(400, "variant_of.question: 必须是非空字符串")
                return
            vtype = variant_of.get("type")
            if not isinstance(vtype, str) or not vtype.strip():
                self._send_error(400, "variant_of.type: 必须是非空字符串")
                return
            for key in ("task", "output_spec", "constraints", "code", "solution"):
                val = variant_of.get(key)
                if val is not None and not isinstance(val, str):
                    self._send_error(400, f"variant_of.{key}: 必须是字符串")
                    return
        lesson_text = self._lesson_text(data.get("lesson_id"), topic)
        try:
            if variant_of is not None:
                exercise = generate_live_variant(
                    lesson_text, variant_of, difficulty, topic, self.server.ctx.chat_fn
                )
            else:
                exercise = generate_live_exercise(
                    lesson_text, difficulty, topic, self.server.ctx.chat_fn
                )
        except Exception as exc:
            self._send_error(500, _llm_error_message(exc))
            return
        self._send_json(200, {"exercise": exercise})

    def _handle_check(self):
        data = self._parse_object()
        if data is None:
            return
        question = data.get("question")
        answer = data.get("answer")
        if not isinstance(question, str) or not question.strip():
            self._send_error(400, "question: 必须是非空字符串")
            return
        if not isinstance(answer, str) or not answer.strip():
            self._send_error(400, "answer: 必须是非空字符串")
            return
        reference = data.get("reference")
        if reference is not None and not isinstance(reference, str):
            self._send_error(400, "reference: 必须是字符串")
            return
        qtype = data.get("type")
        if qtype is not None and not isinstance(qtype, str):
            self._send_error(400, "type: 必须是字符串")
            return
        messages = build_check_messages(question, reference or "", answer, qtype or "")
        try:
            content = self.server.ctx.chat_fn(messages)
        except Exception as exc:
            self._send_error(500, _llm_error_message(exc))
            return
        result = parse_check_result(content)
        if result is None:
            self._send_error(500, "批改结果解析失败，请重试")
            return
        self._send_json(200, result)

    def _handle_exam(self):
        data = self._parse_object()
        if data is None:
            return
        count = data.get("count", 5)
        if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= 10:
            self._send_error(400, "count: 必须是 1-10 的整数")
            return
        lesson_ids = data.get("lesson_ids")
        if lesson_ids is not None:
            if not isinstance(lesson_ids, list) or not all(isinstance(x, str) for x in lesson_ids):
                self._send_error(400, "lesson_ids: 必须是字符串数组")
                return
            if lesson_ids:
                known = {l.get("id") for l in self.server.ctx.curriculum.get("lessons", [])}
                if not any(x in known for x in lesson_ids):
                    self._send_error(400, "lesson_ids: 未找到指定课程")
                    return
        questions = _sample_exam_questions(self.server.ctx.curriculum, count, lesson_ids)
        if not questions:
            self._send_error(400, "课程中没有可用的练习题")
            return
        self._send_json(200, {"questions": questions})

    def _handle_exam_submit(self):
        data = self._parse_object()
        if data is None:
            return
        questions = data.get("questions")
        answers = data.get("answers")
        if not isinstance(questions, list) or not questions:
            self._send_error(400, "questions: 必须是非空数组")
            return
        if not isinstance(answers, list):
            self._send_error(400, "answers: 必须是数组")
            return
        clean_questions: list[dict] = []
        for i, q in enumerate(questions):
            if not isinstance(q, dict):
                self._send_error(400, f"questions[{i}]: 必须是对象")
                return
            qid = q.get("qid")
            qtext = q.get("question")
            if not isinstance(qid, str) or not qid:
                self._send_error(400, f"questions[{i}].qid: 必须是非空字符串")
                return
            if not isinstance(qtext, str) or not qtext.strip():
                self._send_error(400, f"questions[{i}].question: 必须是非空字符串")
                return
            clean_questions.append(
                {
                    "qid": qid,
                    "question": qtext,
                    "lesson_id": q.get("lesson_id"),
                    "type": q.get("type"),
                }
            )
        clean_answers: list[dict] = []
        for i, a in enumerate(answers):
            if not isinstance(a, dict):
                self._send_error(400, f"answers[{i}]: 必须是对象")
                return
            qid = a.get("qid")
            ans = a.get("answer")
            if not isinstance(qid, str) or not qid:
                self._send_error(400, f"answers[{i}].qid: 必须是非空字符串")
                return
            if not isinstance(ans, str):
                self._send_error(400, f"answers[{i}].answer: 必须是字符串")
                return
            clean_answers.append({"qid": qid, "answer": ans})
        by_qid = {a["qid"]: a["answer"] for a in clean_answers}
        ordered_answers = [{"qid": q["qid"], "answer": by_qid.get(q["qid"], "")} for q in clean_questions]

        messages = build_exam_messages(clean_questions, ordered_answers)
        parsed = None
        for _attempt in range(2):
            try:
                content = self.server.ctx.chat_fn(messages)
            except Exception as exc:
                self._send_error(500, _llm_error_message(exc))
                return
            parsed = parse_exam_result(content)
            if parsed is not None:
                break
            messages = messages + [
                {
                    "role": "user",
                    "content": "你的输出未通过校验（results 缺 qid/verdict，或 verdict 不是 correct/partial/wrong），请修正后重新输出完整 JSON。",
                }
            ]
        if parsed is None:
            self._send_error(500, "考试批改结果解析失败，请重试")
            return
        results = parsed["results"]
        stats = parsed["stats"]

        session_dir = Path(self.server.out_dir) / "sessions"
        session_dir.mkdir(parents=True, exist_ok=True)
        log = {
            "created_at": _iso_now(),
            "request": {"questions": clean_questions, "answers": ordered_answers},
            "results": results,
            "stats": stats,
        }
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        (session_dir / f"exam-{ts}.json").write_text(
            json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8"
        )

        title_by_qid = {q["qid"]: self._lesson_label(q.get("lesson_id")) for q in clean_questions}
        with self.server.error_lock:
            for r in results:
                qid = r.get("qid")
                title = title_by_qid.get(qid, "")
                qref = f"{qid} {title}".strip() if title else qid
                concept = r.get("concept", "")
                if r.get("verdict") in ("wrong", "partial"):
                    if concept:
                        _add_error(self.server.out_dir, concept, qref, "exam")
                elif r.get("verdict") == "correct" and concept:
                    _resolve_concept(self.server.out_dir, concept)
        self._send_json(200, {"results": results, "stats": stats})

    def _handle_errors_get(self):
        entries = load_error_book(self.server.out_dir)
        open_count = sum(1 for e in entries if e.get("status") == "open")
        self._send_json(200, {"entries": entries, "open": open_count, "total": len(entries)})

    def _unit_summary(self, unit: Unit, terms: list[str]) -> dict:
        """单元列表条目：元数据 + 命中片段（不含全文，控制列表体积）。"""
        return {
            "path": unit.path,
            "title": unit.title,
            "heading_path": unit.heading_path,
            "url": unit.url,
            "snippet": _unit_snippet(unit, terms),
        }

    def _handle_units_get(self):
        """GET /api/units?q=&page=&per_page=：全文检索 + 分页。

        无 q 时按 path 排序返回第一页；有 q 时按关键词命中数排序。
        page 至少 1，per_page 收敛到 [1, 100]。
        """
        params = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        q = (params.get("q") or [""])[0].strip()
        try:
            page = max(1, int((params.get("page") or ["1"])[0]))
        except ValueError:
            page = 1
        try:
            per_page = min(100, max(1, int((params.get("per_page") or ["20"])[0])))
        except ValueError:
            per_page = 20
        units = self.server.ctx.units
        if q:
            scored = score_units(q, units)
            terms = _query_terms(q)
            items = [self._unit_summary(unit, terms) for unit, _score in scored]
        else:
            ordered = sorted(units, key=lambda u: u.path)
            items = [self._unit_summary(unit, []) for unit in ordered]
        total = len(items)
        page_items = items[(page - 1) * per_page : page * per_page]
        self._send_json(
            200,
            {"total": total, "page": page, "per_page": per_page, "units": page_items},
        )

    def _handle_unit_get(self):
        """GET /api/unit?path=<urlencoded>：返回单个单元全文；未知 path → 404。"""
        params = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        path = (params.get("path") or [""])[0]
        if not path:
            self._send_error(400, "path: 必须是非空字符串")
            return
        for unit in self.server.ctx.units:
            if unit.path == path:
                self._send_json(
                    200,
                    {
                        "path": unit.path,
                        "title": unit.title,
                        "url": unit.url,
                        "heading_path": unit.heading_path,
                        "markdown": unit.markdown,
                    },
                )
                return
        self._send_error(404, "未找到该单元")

    def _handle_errors_post(self):
        data = self._parse_object()
        if data is None:
            return
        question = data.get("question")
        answer = data.get("answer")
        if not isinstance(question, str) or not question.strip():
            self._send_error(400, "question: 必须是非空字符串")
            return
        if not isinstance(answer, str) or not answer.strip():
            self._send_error(400, "answer: 必须是非空字符串")
            return
        explanation = data.get("explanation")
        if explanation is not None and not isinstance(explanation, str):
            self._send_error(400, "explanation: 必须是字符串")
            return
        source = data.get("source")
        if source is not None and not isinstance(source, str):
            self._send_error(400, "source: 必须是字符串")
            return
        if not source:
            source = "课程练习"
        messages = build_concept_messages(question, answer, explanation)
        try:
            content = self.server.ctx.chat_fn(messages)
        except Exception as exc:
            self._send_error(500, _llm_error_message(exc))
            return
        concept = parse_concept_result(content)
        if concept is None:
            self._send_error(500, "概念提取结果解析失败，请重试")
            return
        with self.server.error_lock:
            _add_error(self.server.out_dir, concept, question[:200], source)
        self._send_json(200, {"ok": True, "concept": concept})

    def _handle_errors_resolve(self):
        data = self._parse_object()
        if data is None:
            return
        question_ref = data.get("question_ref")
        if not isinstance(question_ref, str) or not question_ref.strip():
            self._send_error(400, "question_ref: 必须是非空字符串")
            return
        with self.server.error_lock:
            resolved = _resolve_question(self.server.out_dir, question_ref)
        self._send_json(200, {"ok": True, "resolved": resolved})

    def _handle_review(self):
        data = self._parse_object()
        if data is None:
            return
        code = data.get("code")
        if not isinstance(code, str) or not code.strip():
            self._send_error(400, "code: 必须是非空字符串")
            return
        if len(code) > 20000:
            self._send_error(400, "code: 不能超过 20000 字符")
            return
        language = data.get("language")
        if language is None or language == "auto":
            language = _detect_language(code)
        if not isinstance(language, str) or not language.strip():
            self._send_error(400, "language: 必须是字符串")
            return
        question = data.get("question")
        if question is not None and not isinstance(question, str):
            self._send_error(400, "question: 必须是字符串")
            return
        lesson_id = data.get("lesson_id")
        if lesson_id is not None and not isinstance(lesson_id, str):
            self._send_error(400, "lesson_id: 必须是字符串")
            return
        language_display = _LANG_DISPLAY.get(language, language)
        ctx_text = retrieve_context(question or code, self.server.ctx.units, k=2)
        messages = build_review_messages(code, language_display, question, ctx_text)
        review = None
        ok = False
        for _attempt in range(2):
            try:
                content = self.server.ctx.chat_fn(messages)
            except Exception as exc:
                self._send_error(500, _llm_error_message(exc))
                return
            try:
                raw = json.loads(strip_fences(content))
            except json.JSONDecodeError as exc:
                errs = [f"JSON 解析失败: {exc}"]
            else:
                review, errs = validate_review_result(raw)
            if not errs:
                ok = True
                break
            messages = messages + [
                {
                    "role": "user",
                    "content": "你的输出未通过校验，错误如下，请修正后重新输出完整 JSON：\n"
                    + "\n".join(errs),
                }
            ]
        if not ok:
            self._send_error(500, "代码审查结果解析失败，请重试")
            return
        # 原文引用真实性校验：doc_ref 必须能解析到语料单元；无法解析的批注就地移除。
        dropped_doc_refs = verify_quotes(review["annotations"], self.server.ctx.units)
        if dropped_doc_refs:
            print(
                f"代码审查：丢弃 {dropped_doc_refs} 条无法解析 doc_ref 的批注",
                file=sys.stderr,
            )
        self._send_json(200, {"review": review, "dropped_doc_refs": dropped_doc_refs})

    # ---- 4.6 大测验 ----

    def _handle_grand_exam(self):
        """出题：错误本 open 概念（无则语料高频概念）→ LLM 出题 → 存会话。

        返回的 problems 剥掉 hidden_cases（客户端不得看到隐藏用例）。
        """
        data = self._parse_object()
        if data is None:
            return
        count = data.get("count", 3)
        if not isinstance(count, int) or isinstance(count, bool):
            self._send_error(400, "count: 必须是整数")
            return
        count = max(1, min(count, 3))

        with self.server.error_lock:
            entries = load_error_book(self.server.out_dir)
        open_concepts: list[str] = []
        seen: set[str] = set()
        for e in entries:
            concept = e.get("concept")
            if e.get("status") == "open" and isinstance(concept, str) and concept and concept not in seen:
                seen.add(concept)
                open_concepts.append(concept)
        if not open_concepts:
            open_concepts = _corpus_high_freq_concepts(self.server.ctx.units, top=5)
        if not open_concepts:
            open_concepts = ["综合运用"]
        corpus_topics = _corpus_topics(self.server.ctx.units)

        messages = build_grand_exam_messages(open_concepts, count, corpus_topics)
        problems: list[dict] | None = None
        for _attempt in range(2):
            try:
                content = self.server.ctx.chat_fn(messages)
            except Exception as exc:
                self._send_error(500, _llm_error_message(exc))
                return
            try:
                raw = json.loads(strip_fences(content))
            except json.JSONDecodeError as exc:
                errs = [f"JSON 解析失败: {exc}"]
            else:
                problems, errs = validate_grand_exam(raw)
            if not errs:
                break
            messages = messages + [
                {
                    "role": "user",
                    "content": "你的输出未通过校验，错误如下，请修正后重新输出完整 JSON：\n"
                    + "\n".join(errs),
                }
            ]
        if problems is None:
            self._send_error(500, "大测验出题结果解析失败，请重试")
            return

        session_id = uuid.uuid4().hex
        self.server.grand_sessions[session_id] = {
            "problems": problems,
            "created_at": _iso_now(),
        }
        public = [{k: v for k, v in p.items() if k != "hidden_cases"} for p in problems]
        self._send_json(200, {"session_id": session_id, "problems": public})

    def _handle_grand_exam_submit(self):
        """提交判题：本地沙箱真实运行隐藏用例 → 综合审查 → 更新错误本。

        全部用例 unavailable（环境缺失）→ run_status=unverified、label=未验证运行、
        得分按静态审查分数封顶 50（可运行性按满分 50% 赋分），并请求环境安装建议。
        """
        data = self._parse_object()
        if data is None:
            return
        session_id = data.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            self._send_error(400, "session_id: 必须是非空字符串")
            return
        session = self.server.grand_sessions.get(session_id)
        if session is None:
            self._send_error(404, "未找到该大测验会话")
            return
        solutions = data.get("solutions")
        if not isinstance(solutions, list) or not solutions:
            self._send_error(400, "solutions: 必须是非空数组")
            return
        problems = {p["id"]: p for p in session["problems"]}
        clean: list[dict] = []
        for i, s in enumerate(solutions):
            if not isinstance(s, dict):
                self._send_error(400, f"solutions[{i}]: 必须是对象")
                return
            pid = s.get("problem_id")
            if not isinstance(pid, str) or not pid:
                self._send_error(400, f"solutions[{i}].problem_id: 必须是非空字符串")
                return
            if pid not in problems:
                self._send_error(404, f"未找到题目: {pid}")
                return
            code = s.get("code")
            if not isinstance(code, str) or not code.strip():
                self._send_error(400, f"solutions[{i}].code: 必须是非空字符串")
                return
            language = s.get("language")
            if not isinstance(language, str) or not language.strip():
                self._send_error(400, f"solutions[{i}].language: 必须是非空字符串")
                return
            clean.append({"problem_id": pid, "language": language, "code": code})

        results: list[dict] = []
        for sol in clean:
            problem = problems[sol["problem_id"]]
            title = problem.get("title", "")
            required_concept = problem.get("required_concept", "")
            hidden = problem.get("hidden_cases", [])
            case_results = run_cases(sol["language"], sol["code"], hidden)

            if not case_results or all(r.get("status") == "unavailable" for r in case_results):
                run_status = "unverified"
                capped = True
                label = "未验证运行"
            else:
                run_status = "verified"
                capped = False
                label = None

            # 综合审查（真实运行结果；未验证时原样传 unavailable 结果做静态审查）。
            review_messages = build_grand_review_messages(
                problem, sol["language"], sol["code"], case_results
            )
            review: dict | None = None
            for _attempt in range(2):
                try:
                    content = self.server.ctx.chat_fn(review_messages)
                except Exception as exc:
                    self._send_error(500, _llm_error_message(exc))
                    return
                try:
                    raw = json.loads(strip_fences(content))
                except json.JSONDecodeError as exc:
                    errs = [f"JSON 解析失败: {exc}"]
                else:
                    review, errs = validate_grand_review(raw)
                if not errs:
                    break
                review_messages = review_messages + [
                    {
                        "role": "user",
                        "content": "你的输出未通过校验，错误如下，请修正后重新输出完整 JSON：\n"
                        + "\n".join(errs),
                    }
                ]
            if review is None:
                self._send_error(500, "大测验综合审查结果解析失败，请重试")
                return

            if run_status == "unverified":
                # 可运行性按满分 50% 赋分：静态审查分（pass=100/partial=50/fail=0）封顶 50。
                static_score = {"pass": 100, "partial": 50, "fail": 0}.get(review["verdict"], 0)
                score = min(static_score, 50)
                suggestion = None
                try:
                    sug_content = self.server.ctx.chat_fn(
                        build_install_suggestion_messages(problem, sol["language"])
                    )
                    parsed = parse_install_suggestion(sug_content)
                    if parsed is not None:
                        suggestion = parsed["suggestion"]
                except Exception:
                    suggestion = None
            else:
                passed = sum(1 for r in case_results if r.get("status") == "pass")
                score = round(100 * passed / len(case_results)) if case_results else 0
                suggestion = None

            with self.server.error_lock:
                if required_concept:
                    if review["verdict"] in ("fail", "partial"):
                        _add_error(self.server.out_dir, required_concept, title, "大测验")
                    elif review["verdict"] == "pass":
                        _resolve_concept(self.server.out_dir, required_concept)

            item: dict = {
                "problem_id": sol["problem_id"],
                "title": title,
                "required_concept": required_concept,
                "run_status": run_status,
                "capped": capped,
                "score": score,
                "case_results": [
                    {
                        "input": r.get("input", ""),
                        "expected": r.get("expected", ""),
                        "output": r.get("output", ""),
                        "status": r.get("status", ""),
                    }
                    for r in case_results
                ],
                "review": review,
            }
            if label is not None:
                item["label"] = label
            if suggestion is not None:
                item["install_suggestion"] = suggestion
            results.append(item)

        self._send_json(200, {"results": results})

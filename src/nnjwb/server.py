"""实时教学服务：静态页面 + 答疑 / 实时出题 / 开放题批改 API（纯标准库）。"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

from .corpus import Unit
from .curriculum import generate_live_exercise, generate_live_variant, strip_fences
from .prompts import (
    EXERCISE_SCHEMA,
    build_ask_messages,
    build_check_messages,
    build_exercise_messages,
)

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
    server.daemon_threads = True
    return server


def retrieve_context(question: str, units, k: int = 3, max_chars: int = 1500) -> str:
    """关键词检索：ASCII 词元 + CJK 相邻二元组，按命中数取前 k 个单元。

    返回 markdown 块列表；无命中时返回固定提示语。
    """
    q = question.lower()
    terms = _WORD_RE.findall(q)
    terms += [
        q[i : i + 2]
        for i in range(len(q) - 1)
        if _CJK_RE.fullmatch(q[i]) and _CJK_RE.fullmatch(q[i + 1])
    ]
    # 去重（同一术语重复出现不应放大分数）。
    seen: set[str] = set()
    terms = [t for t in terms if not (t in seen or seen.add(t))]
    scored: list[tuple[int, Unit]] = []
    for unit in units:
        body = unit.markdown.lower()
        score = sum(body.count(term) for term in terms)
        if score > 0:
            scored.append((score, unit))
    if not scored:
        return "（语料中未找到相关单元）"
    scored.sort(key=lambda item: (-item[0], item[1].path))
    blocks = [
        f"### 单元 path={unit.path} title={unit.title}\n{unit.markdown[:max_chars]}"
        for _score, unit in scored[:k]
    ]
    return "\n\n".join(blocks)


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

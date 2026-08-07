"""E2E 测试用的假 LLM 服务器。

独立运行：python tests/fake_llm_server.py  →  127.0.0.1:8099
POST /v1/chat/completions 按 system prompt 中的输出类型标记路由：
- 输出类型：单题练习 → 有状态轮换的单题 JSON（第 1 次 mcq、第 2 次 open、之后重复 mcq）
- 输出类型：批改     → 固定的 partial 批改 JSON
- 输出类型：答疑     → 纯文本回答（无 JSON）
- 其他（课程生成）   → 固定的合法 curriculum JSON（内容通过 validate_curriculum，
  corpus_refs 可解析到 tests/fixtures/corpus.jsonl）。
GET /__stats 返回各端点的累计请求数（用于 E2E 验证 serve 复用路径）。
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer

HOST = "127.0.0.1"
PORT = 8099

# 必须通过 nnjwb.curriculum.validate_curriculum（默认参数）；
# lesson1 的 corpus_refs 解析到 path="basics"，lesson2 解析到 "functions" / "functions#函数"。
FAKE_CURRICULUM = {
    "title": "Python 快速上手",
    "subtitle": "变量、函数与动手练习",
    "tech": "Python",
    "lessons": [
        {
            "id": "variables",
            "title": "变量与赋值",
            "summary": "变量是给对象起的名字，赋值改变指向。",
            "corpus_refs": ["basics"],
            "steps": [
                {
                    "kind": "teach",
                    "markdown": (
                        "变量是给对象起的名字。`=` 把右边的对象绑定到左边的名字：\n\n"
                        "```python\ncount = 3\nprint(count)  # 3\n```\n\n"
                        "变量本身没有类型限制，重新赋值可以指向任何对象。"
                    ),
                },
                {
                    "kind": "teach",
                    "markdown": (
                        "重新赋值只是让名字指向新对象：\n\n"
                        "```python\nx = 1\nx = \"hi\"\nprint(x)  # hi\n```"
                    ),
                },
                {
                    "kind": "exercise",
                    "type": "mcq",
                    "question": "执行 `count = 3; print(count)` 会输出什么？",
                    "options": ["3", "count", "报错", "None"],
                    "answer_index": 0,
                    "explanation": "`=` 把右边的 3 绑定到名字 count，print 输出 3。",
                },
                {
                    "kind": "exercise",
                    "type": "fill_blank",
                    "question": "补全代码，使输出为 3：\n\n```python\n___ = 3\nprint(count)\n```",
                    "answer": "count",
                    "explanation": "变量名 count 被绑定到 3。",
                },
                {
                    "kind": "exercise",
                    "type": "code",
                    "question": "写一行代码，把整数 42 赋给变量 age。",
                    "starter_code": "# 在这里写\n",
                    "solution": "age = 42",
                    "explanation": "`=` 把 42 绑定到名字 age。",
                },
            ],
        },
        {
            "id": "functions",
            "title": "函数",
            "summary": "用 def 定义函数，参数可以有默认值。",
            "corpus_refs": ["functions", "functions#函数"],
            "steps": [
                {
                    "kind": "teach",
                    "markdown": (
                        "用 `def` 定义函数，`return` 返回值：\n\n"
                        "```python\ndef add(a, b):\n    return a + b\n\n"
                        "print(add(1, 2))  # 3\n```"
                    ),
                },
                {
                    "kind": "teach",
                    "markdown": (
                        "参数可以有默认值，调用时可省略：\n\n"
                        "```python\ndef greet(name, greeting=\"你好\"):\n"
                        "    return greeting + \", \" + name\n\n"
                        "greet(\"小明\")  # '你好, 小明'\n```"
                    ),
                },
                {
                    "kind": "exercise",
                    "type": "mcq",
                    "question": "`add(1, 2)` 的返回值是？",
                    "options": ["3", "12", "None", "报错"],
                    "answer_index": 0,
                    "explanation": "add 返回 a + b = 3。",
                },
                {
                    "kind": "exercise",
                    "type": "fill_blank",
                    "question": "调用 `greet(\"小明\")` 返回 ___",
                    "answer": "'你好, 小明'",
                    "accepted": ["你好, 小明", "你好，小明"],
                    "explanation": "greeting 使用默认值 \"你好\"，与 name 拼接。",
                },
                {
                    "kind": "exercise",
                    "type": "code",
                    "question": "定义函数 double，返回输入的两倍。",
                    "starter_code": "def double(x):\n    pass\n",
                    "solution": "def double(x):\n    return x * 2",
                    "explanation": "return 返回计算结果。",
                },
            ],
        },
    ],
}


# ---- 实时模式端点（按 system prompt 中的输出类型标记路由）----

# 通过 nnjwb.curriculum.validate_live_exercise。
FAKE_EXERCISE_MCQ = {
    "type": "mcq",
    "question": "下面代码输出什么？\n\n```python\nprint(3 + 4)\n```",
    "options": ["7", "34", "报错", "无法确定"],
    "answer_index": 0,
    "explanation": "3 + 4 等于 7。",
}

FAKE_EXERCISE_OPEN = {
    "type": "open",
    "question": "请用一句话解释变量是什么，并给一个赋值示例。",
    "reference_solution": "变量是给对象起的名字；示例：x = 1",
    "rubric": "看是否提到命名与赋值",
}

# 通过 src/nnjwb/server.py:parse_check_result。
FAKE_CHECK_RESULT = {
    "verdict": "partial",
    "feedback": "思路基本正确，但缺少赋值示例。",
    "suggestion": "补充一行 x = 1 的示例。",
}

# 答疑端点返回纯文本（不包 JSON）。
FAKE_ASK_ANSWER = "变量是给对象起的名字，用 = 赋值：x = 1。"

_MARKER_EXERCISE = "输出类型：单题练习"
_MARKER_CHECK = "输出类型：批改"
_MARKER_ASK = "输出类型：答疑"

# 有状态路由：单题练习按调用次数轮换 1st=mcq / 2nd=open / 之后=mcq。
_exercise_calls = 0
# 请求统计（E2E 用 GET /__stats 验证 serve 复用路径不重新生成课程）。
_stats = {"total": 0, "curriculum": 0, "exercise": 0, "check": 0, "ask": 0}


def _next_exercise() -> str:
    global _exercise_calls
    _exercise_calls += 1
    if _exercise_calls == 2:
        return json.dumps(FAKE_EXERCISE_OPEN, ensure_ascii=False)
    return json.dumps(FAKE_EXERCISE_MCQ, ensure_ascii=False)


def _system_content(data) -> str:
    """从请求体取 system 消息文本；取不到时返回 ""（当作课程生成）。"""
    try:
        for msg in data.get("messages") or []:
            if isinstance(msg, dict) and msg.get("role") == "system":
                content = msg.get("content")
                if isinstance(content, str):
                    return content
    except AttributeError:
        pass
    return ""


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        # 兼容无 /v1 与带 /v1 的 base_url（POST 路由按 /v1/chat/completions）。
        if self.path in ("/models", "/v1/models"):
            body = json.dumps(
                {
                    "object": "list",
                    "data": [{"id": "deepseek-chat"}, {"id": "deepseek-reasoner"}],
                },
                ensure_ascii=False,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/__stats":
            body = json.dumps(_stats, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(length) if length else b""
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        try:
            data = json.loads(raw.decode("utf-8") or "{}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            data = {}
        system = _system_content(data)
        _stats["total"] += 1
        if _MARKER_EXERCISE in system:
            _stats["exercise"] += 1
            content = _next_exercise()
        elif _MARKER_CHECK in system:
            _stats["check"] += 1
            content = json.dumps(FAKE_CHECK_RESULT, ensure_ascii=False)
        elif _MARKER_ASK in system:
            _stats["ask"] += 1
            content = FAKE_ASK_ANSWER
        else:
            # 课程生成：无输出类型标记 → 固定合法 curriculum。
            _stats["curriculum"] += 1
            content = json.dumps(FAKE_CURRICULUM, ensure_ascii=False)
        payload = {"choices": [{"message": {"content": content}}]}
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # 不输出任何日志
        pass


if __name__ == "__main__":
    HTTPServer((HOST, PORT), _Handler).serve_forever()

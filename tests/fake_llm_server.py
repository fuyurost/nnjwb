"""E2E 测试用的假 LLM 服务器。

独立运行：python tests/fake_llm_server.py  →  127.0.0.1:8099
POST /v1/chat/completions 按 system prompt 中的输出类型标记路由：
- 输出类型：单题练习 → 有状态轮换的单题 JSON（第 1 次 mcq、第 2 次 open、之后重复 mcq）
- 同主题变体（携带单题练习 marker）→ 固定的合法变体 open 题 JSON（含新字段）
- 输出类型：批改     → 固定的 partial 批改 JSON
- 输出类型：考试批改 → 按请求题号逐题批改（Q 奇数 correct / 偶数 wrong，
  概念 闭包/迭代器 交替，stats 按概念聚合；找不到题号时回退 Q1/Q2 两道）
- 输出类型：概念提取 → {"concept": "闭包"}
- 输出类型：代码审查批注 → 固定的合法代码审查 JSON（error+complexity 两条批注、
  fixed_code 含 # [修正点 1]、复杂度两档，通过 validate_review_result）
- 输出类型：大测验命题     → 固定的 2 道合法大测验题 JSON（p1 闭包/求和、p2 迭代器/计数，
  各含 3-4 个隐藏用例，通过 validate_grand_exam）
- 输出类型：大测验综合审查 → 固定的合法综合审查 JSON（verdict partial、2 条批注、
  复杂度两档、题解、概念反馈，通过 validate_grand_review）
- 输出类型：环境建议     → {"suggestion": "请安装 Node.js 18+..."}（通过 parse_install_suggestion）
- 输出类型：答疑     → 纯文本回答（无 JSON，含 markdown）
- 其他（课程生成）   → 固定的合法 curriculum JSON（内容通过 validate_curriculum，
  corpus_refs 可解析到 tests/fixtures/corpus.jsonl）。
GET /__stats 返回各端点的累计请求数（用于 E2E 验证 serve 复用路径）。
"""

from __future__ import annotations

import json
import re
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
    "question": "请解释变量是什么，并给出一个赋值示例。",
    "task": "解释「变量」这一概念，并写一行赋值代码。",
    "output_spec": "输出一段中文解释（不超过 200 字）加一行可运行的 Python 赋值代码；解释需说明名字与对象的绑定关系。",
    "constraints": "不得使用类与函数；代码必须能在 Python 3 中直接运行。",
    "hints": ["可以从 count = 3 这种形式出发思考"],
    "level": "medium",
    "source_chunks": ["basics", "basics#重新绑定"],
    "source_annotations": [
        {
            "quote": "变量是给对象起的名字。`=` 把右边的对象绑定到左边的名字。",
            "explanation": "这句话把「变量」解释成「名字」，就像书架上贴着标签的盒子：名字（标签）指向对象（盒子里的东西）。例如 count = 3 相当于把标签 count 贴到装着 3 的盒子上，之后 print(count) 会输出 3。",
            "doc_ref": "basics#变量与赋值",
        }
    ],
    "reference_solution": "变量是给对象起的名字；示例：x = 1",
    "rubric": "看是否提到命名与赋值",
}

# 变体请求（同主题变体）返回另一个合法 open 题；doc_ref 用 https 链接以便前端可点。
FAKE_EXERCISE_OPEN_VARIANT = {
    "type": "open",
    "question": "请解释「重新绑定」与首次赋值的区别，并给出一个两次赋值的示例。",
    "task": "说明重新赋值与首次赋值的区别，并写两行赋值代码演示。",
    "output_spec": "输出一段中文解释（不超过 200 字）加两行 Python 赋值代码；解释需说明名字如何指向新对象。",
    "constraints": "代码必须能在 Python 3 中直接运行；不得使用类。",
    "hints": ["参考 x = 1 之后再执行 x = \"hi\" 会发生什么"],
    "level": "medium",
    "source_chunks": ["basics#重新绑定"],
    "source_annotations": [
        {
            "quote": "重新赋值只是让名字指向新对象。",
            "explanation": "类比书签：书签从一本书挪到另一本书，书签本身没有变，指向的书变了。x = 1 之后执行 x = \"hi\"，名字 x 仍是一个名字，但指向的对象从整数 1 换成字符串 \"hi\"，所以 print(x) 输出 hi。",
            "doc_ref": "https://example.org/basics",
        }
    ],
    "reference_solution": "重新赋值让名字指向新对象；示例：x = 1; x = \"hi\"",
    "rubric": "看是否提到指向变化与对象切换",
}

# 通过 src/nnjwb/server.py:parse_check_result。
FAKE_CHECK_RESULT = {
    "verdict": "partial",
    "feedback": "思路基本正确，但缺少赋值示例。",
    "suggestion": "补充一行 x = 1 的示例。",
}

# 答疑端点返回纯文本（不包 JSON）；含 markdown 以验证前端渲染（加粗 / 链接）。
FAKE_ASK_ANSWER = (
    "变量是给对象起的**名字**，用 `=` 赋值：`x = 1`。\n\n"
    "详细说明见[示例文档](https://example.org/basics)。"
)

# 通过 src/nnjwb/server.py:validate_review_result。针对 E2E 粘贴的
# def double_all(nums): ... 片段（第 3 行 for 循环 / 第 4 行错误 append）锚定批注。
FAKE_REVIEW_RESULT = {
    "annotations": [
        {
            "line": 3,
            "type": "complexity",
            "title": "O(n) 线性遍历",
            "text": "这个 for 循环对 nums 做一次线性扫描，每个元素只处理一次，复杂度为 O(n)。"
            "规模推演：nums 有 1 万条时约执行 10^4 次、1 秒以内完成；100 万条时约 10^6 次、约 1 秒量级，"
            "依然属于可接受范围，但要注意别在循环里再套一层循环，否则会退化成 O(n²)。",
            "concrete_explanation": "第 3 行 `for x in nums:` 遍历 nums 全部 n 个元素，循环体内只有常数次操作，整体 O(n)。",
            "doc_ref": "https://example.org/basics",
        },
        {
            "line": 4,
            "type": "error",
            "title": "误用 append 的返回值",
            "text": "第 4 行把 append 的返回值（None）追加进结果列表，最终得到 [None, None, None] 而不是翻倍后的元素。"
            "就像往收纳盒里放「盒子本身」而不是「盒子里的东西」：list.append 是原地修改并返回 None，"
            "把它作为参数再传给外层 append 就把 None 存了进去。",
            "concrete_explanation": "第 4 行 `result.append(nums.append(x))` 中内层 `nums.append(x)` 返回 None，"
            "因此 result 里全是 None，且 nums 被意外改写；应直接 `result.append(x * 2)`。",
            "doc_ref": "functions#函数",
        },
    ],
    "fixed_code": (
        "def double_all(nums):\n"
        "    result = []\n"
        "    for x in nums:\n"
        "        result.append(x * 2)  # [修正点 1] 直接 append 元素本身，而不是 append 的返回值\n"
        "    return result\n"
    ),
    "complexity": [
        {"scale": "1 万条", "ops": "10^4 次", "time": "约 1 秒"},
        {"scale": "100 万条", "ops": "10^6 次", "time": "约 100 秒"},
    ],
}

# 通过 src/nnjwb/server.py:validate_grand_exam。p1 隐藏用例为"每行整数求和"，
# E2E 用真实 Python 解答可全部通过（真实沙箱判题证据）；p2 为"每行正整数个数"。
FAKE_GRAND_EXAM_PROBLEMS = [
    {
        "id": "p1",
        "title": "闭包计数器",
        "background": (
            "在函数式编程中，闭包是外层函数返回内层函数、内层函数记住外层变量的结构"
            "（来源：functions#函数）。本题目把「状态记忆」包装成累加统计场景。"
        ),
        "task": "从标准输入读取多行，每行包含若干空格分隔的整数；对每一行输出该行整数的和。",
        "input_spec": "多行文本，每行若干个空格分隔的整数。",
        "output_spec": "每行输入对应一行输出：该行整数的和。",
        "constraints": "每行整数个数 1-100，绝对值 ≤10^9。",
        "sample_input": "1 2\n3 4 5\n",
        "sample_output": "3\n12\n",
        "required_concept": "闭包",
        "hidden_cases": [
            {"input": "1 2 3\n", "expected": "6"},
            {"input": "10 20 30 40\n", "expected": "100"},
            {"input": "-1 -2 -3\n", "expected": "-6"},
            {"input": "0 0 0 0\n", "expected": "0"},
        ],
    },
    {
        "id": "p2",
        "title": "迭代器逐行计数",
        "background": (
            "迭代器按需逐个产出元素（惰性求值），for 循环背后就是迭代器（来源：functions#函数）。"
            "本题目要求用流式处理思路逐行消费输入。"
        ),
        "task": "从标准输入读取多行；每行是若干空格分隔的整数；对每一行输出该行中正整数的个数。",
        "input_spec": "多行文本，每行若干个空格分隔的整数。",
        "output_spec": "每行输入对应一行输出：该行正整数的个数。",
        "constraints": "每行整数个数 1-100。",
        "sample_input": "1 -2 3\n-1 -2\n",
        "sample_output": "2\n0\n",
        "required_concept": "迭代器",
        "hidden_cases": [
            {"input": "1 2 3\n", "expected": "3"},
            {"input": "-1 -2\n", "expected": "0"},
            {"input": "5 -5 0 7\n", "expected": "2"},
        ],
    },
]

# 通过 src/nnjwb/server.py:validate_grand_review（verdict partial、2 条批注、
# 复杂度两档、solution 非空、concept_feedback 合法）。E2E 中锚定到提交的
# 求和解答（第 1 行 import sys / 第 2 行 for line in sys.stdin）。
FAKE_GRAND_REVIEW = {
    "verdict": "partial",
    "annotations": [
        {
            "line": 1,
            "type": "explain",
            "title": "导入标准输入",
            "text": (
                "import sys 引入标准输入输出模块，程序从这里读取 stdin。就像在厨房里先把水龙头接好："
                "sys.stdin 是输入流，按行迭代即可逐个取出数据行。这里用 sys.stdin 逐行处理，"
                "符合判题约定（程序只读 stdin、写 stdout）。"
            ),
            "concrete_explanation": "第 1 行 `import sys` 提供 sys.stdin/sys.stdout，后续 for 循环从 sys.stdin 读取每一行输入。",
            "doc_ref": "basics#变量与赋值",
        },
        {
            "line": 2,
            "type": "complexity",
            "title": "逐行线性处理 O(N)",
            "text": (
                "for 循环对输入流做一次线性扫描，每行内 split 后求和，整体复杂度 O(N)（N 为输入总字符数）。"
                "规模推演：1 万行、每行 100 个数时约 10^6 次操作、1 秒内完成；100 万行时约 10^8 次、"
                "约 100 秒量级，对单文件判题仍在可接受范围。"
            ),
            "concrete_explanation": "第 2 行 `for line in sys.stdin:` 每轮消费一行，不把整个文件读进内存，适合大输入。",
            "doc_ref": "functions#函数",
        },
    ],
    "complexity": [
        {"scale": "1 万行 × 100 个数", "ops": "10^6 次", "time": "约 1 秒"},
        {"scale": "100 万行 × 100 个数", "ops": "10^8 次", "time": "约 100 秒"},
    ],
    "solution": (
        "正确思路：逐行读取 stdin（生成器式迭代，惰性消费不占内存），每行 split 后求和输出"
        "（来源：functions#函数）。判题按行比对输出，空白差异不影响判对。"
    ),
    "concept_feedback": [
        {
            "concept": "闭包",
            "status": "wrong",
            "note": "本题要求体会闭包/状态记忆，当前实现未显式使用闭包；可把累加状态封装进外层函数返回的内层函数中。",
        }
    ],
}

# 通过 src/nnjwb/server.py:parse_install_suggestion。
FAKE_INSTALL_SUGGESTION = {
    "suggestion": "请安装 Node.js 18+（参考语料中关于运行环境的说明），或改用已就绪的 Python 环境重新提交本题。"
}

_MARKER_EXERCISE = "输出类型：单题练习"
_MARKER_CHECK = "输出类型：批改"
_MARKER_ASK = "输出类型：答疑"
_MARKER_EXAM = "输出类型：考试批改"
_MARKER_CONCEPT = "输出类型：概念提取"
_MARKER_REVIEW = "输出类型：代码审查批注"
_MARKER_GRAND_EXAM = "输出类型：大测验命题"
_MARKER_GRAND_REVIEW = "输出类型：大测验综合审查"
_MARKER_INSTALL = "输出类型：环境建议"
# 同主题变体：变体请求同时携带单题练习 marker，须先于 _MARKER_EXERCISE 判断。
_MARKER_VARIANT = "同主题变体"

# 有状态路由：单题练习按调用次数轮换 1st=mcq / 2nd=open / 之后=mcq。
_exercise_calls = 0
# 请求统计（E2E 用 GET /__stats 验证 serve 复用路径不重新生成课程）。
_stats = {
    "total": 0,
    "curriculum": 0,
    "exercise": 0,
    "variant": 0,
    "check": 0,
    "ask": 0,
    "exam": 0,
    "concept": 0,
    "review": 0,
    "grand_exam": 0,
    "grand_review": 0,
    "install": 0,
}


def _exam_results(data):
    """考试批改：按请求中的题号逐题返回（Q 奇数 correct / 偶数 wrong，
    概念 闭包/迭代器 交替，stats 按概念聚合）；找不到题号时回退 Q1/Q2 两道。"""
    import re

    qids = []
    for msg in data.get("messages") or []:
        if isinstance(msg, dict) and msg.get("role") == "user":
            for m in re.finditer(r"Q(\d+)（", str(msg.get("content", ""))):
                n = int(m.group(1))
                if f"Q{n}" not in qids:
                    qids.append(f"Q{n}")
    if not qids:
        qids = ["Q1", "Q2"]
    results = []
    for i, qid in enumerate(qids):
        wrong = i % 2 == 1
        concept = "迭代器" if wrong else "闭包"
        if wrong:
            solution = (
                "正确思路：迭代器是按需逐个产出元素的惰性对象，for x in it 每轮调用 __next__ 取一个元素，"
                "与一次性取完的列表不同（来源：functions#函数）。你的答案把迭代器与可迭代对象混为一谈，"
                "需要区分两者：列表是 iterable 但不是 iterator。建议用 for 循环遍历生成器来体会惰性求值。"
                "这道题考察迭代器的惰性取值与遍历协议，答错说明对逐元素消费的模型还不熟。"
            )
            concept_explanation = "能一次一个地按顺序吐出元素的取数器，for 循环背后就是迭代器。"
        else:
            solution = (
                "思路正确。闭包是外层函数返回内层函数、内层函数记住外层作用域变量的一种结构"
                "（来源：functions#函数）。例如 def outer(x): def inner(): return x; return inner 中，"
                "inner 记住了 x。这一题考察对变量绑定与作用域的理解，你的答案完整覆盖了要点。"
            )
            concept_explanation = "外层函数返回内层函数，内层函数记住外层变量，这样的函数叫闭包。"
        results.append(
            {
                "qid": qid,
                "verdict": "wrong" if wrong else "correct",
                "solution": solution,
                "concept": concept,
                "concept_explanation": concept_explanation,
            }
        )
    by_concept = {}
    for r in results:
        agg = by_concept.setdefault(
            r["concept"], {"concept": r["concept"], "wrong_count": 0, "total": 0, "question_refs": []}
        )
        agg["total"] += 1
        agg["question_refs"].append(r["qid"])
        if r["verdict"] != "correct":
            agg["wrong_count"] += 1
    stats = []
    for agg in by_concept.values():
        agg["percent"] = round(agg["wrong_count"] / agg["total"] * 100)
        stats.append(agg)
    return json.dumps({"results": results, "stats": stats}, ensure_ascii=False)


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


# 全覆盖分批生成的批号标记（curriculum.py 在 user prompt 追加 "本次为分批生成第 k/n 批"）。
_BATCH_RE = re.compile(r"第 (\d+)/(\d+) 批")


def _batch_number(data) -> int:
    """从 user 消息解析分批批号；非分批生成返回 0。"""
    try:
        for msg in data.get("messages") or []:
            if isinstance(msg, dict) and msg.get("role") == "user":
                m = _BATCH_RE.search(str(msg.get("content", "")))
                if m:
                    return int(m.group(1))
    except AttributeError:
        pass
    return 0


def _curriculum_for_batch(k: int) -> str:
    """第 k 批的课程 JSON：lesson id 与标题带批号，使批量拼接与去重可观测。"""
    cur = json.loads(json.dumps(FAKE_CURRICULUM, ensure_ascii=False))
    for lesson in cur["lessons"]:
        lesson["id"] = f"b{k}-{lesson['id']}"
        lesson["title"] = f"第{k}批-{lesson['title']}"
    return json.dumps(cur, ensure_ascii=False)


def _any_message_contains(data, needle: str) -> bool:
    """判断任意消息内容是否包含指定文本（变体请求检测用）。"""
    try:
        for msg in data.get("messages") or []:
            if isinstance(msg, dict) and needle in str(msg.get("content", "")):
                return True
    except AttributeError:
        pass
    return False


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
        if _any_message_contains(data, _MARKER_VARIANT):
            _stats["variant"] += 1
            content = json.dumps(FAKE_EXERCISE_OPEN_VARIANT, ensure_ascii=False)
        elif _MARKER_EXERCISE in system:
            _stats["exercise"] += 1
            content = _next_exercise()
        elif _MARKER_CHECK in system:
            _stats["check"] += 1
            content = json.dumps(FAKE_CHECK_RESULT, ensure_ascii=False)
        elif _MARKER_EXAM in system:
            _stats["exam"] += 1
            content = _exam_results(data)
        elif _MARKER_CONCEPT in system:
            _stats["concept"] += 1
            content = json.dumps({"concept": "闭包"}, ensure_ascii=False)
        elif _MARKER_REVIEW in system:
            _stats["review"] += 1
            content = json.dumps(FAKE_REVIEW_RESULT, ensure_ascii=False)
        elif _MARKER_GRAND_EXAM in system:
            _stats["grand_exam"] += 1
            content = json.dumps({"problems": FAKE_GRAND_EXAM_PROBLEMS}, ensure_ascii=False)
        elif _MARKER_GRAND_REVIEW in system:
            _stats["grand_review"] += 1
            content = json.dumps(FAKE_GRAND_REVIEW, ensure_ascii=False)
        elif _MARKER_INSTALL in system:
            _stats["install"] += 1
            content = json.dumps(FAKE_INSTALL_SUGGESTION, ensure_ascii=False)
        elif _MARKER_ASK in system:
            _stats["ask"] += 1
            content = FAKE_ASK_ANSWER
        else:
            # 课程生成：无输出类型标记 → 固定合法 curriculum；
            # 分批生成时按批号回显 id/标题（b{k}-variables 等），让拼接与去重可观测。
            _stats["curriculum"] += 1
            k = _batch_number(data)
            content = _curriculum_for_batch(k) if k else json.dumps(FAKE_CURRICULUM, ensure_ascii=False)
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

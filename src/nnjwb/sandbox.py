"""本地沙箱判题：在隔离临时目录中真实运行学生代码，逐用例比对输出（纯标准库）。

Windows 安全说明（记录在案的局限）：
- 本沙箱只做进程级隔离：每次提交使用独立的临时目录（tempfile.mkdtemp），
  运行设超时（subprocess timeout），运行结束后清理目录。
- **不设内存上限、不阻断网络访问**。nnjwb 面向单用户本地使用
  （localhost 教学环境），只会运行学习者自己提交的代码，不会执行
  不可信的多租户负载；如需多租户隔离，应换用容器/虚拟机方案。

判题语义：
- pass      ：程序正常退出且归一化输出与期望一致
- fail      ：程序正常退出但输出不一致
- error     ：编译失败或运行期错误（语法错误/异常/非零退出码）
- timeout   ：编译或运行超时
- unavailable：缺少语言运行时/编译器（不尝试编译）
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# 语言 → 源文件名（写在隔离目录里）。
_LANG_SOURCE = {
    "python": "main.py",
    "javascript": "main.js",
    "go": "main.go",
    "rust": "main.rs",
    "cpp": "main.cpp",
    "java": "Main.java",
}

# 语言 → 编译命令（命令里的工具名会被替换为运行时路径；None = 无需编译）。
# 编译类语言统一产出 prog(.exe)；java 产出 Main.class，运行时用 java Main。
_LANG_COMPILE = {
    "go": ["go", "build", "-o", "prog", "main.go"],
    "rust": ["rustc", "main.rs", "-o", "prog"],
    "cpp": ["g++", "main.cpp", "-o", "prog"],
    "java": ["javac", "Main.java"],
}

# 语言 → 运行命令（"prog" 会被替换为编译产物路径）。
_LANG_RUN = {
    "python": ["python", "main.py"],
    "javascript": ["node", "main.js"],
    "go": ["prog"],
    "rust": ["prog"],
    "cpp": ["prog"],
    "java": ["java", "Main"],
}

# 语言 → 必需的运行时/编译器工具。python 固定用 sys.executable。
_LANG_NEEDS = {
    "python": ("python",),
    "javascript": ("node",),
    "go": ("go",),
    "rust": ("rustc",),
    "cpp": ("g++",),
    "java": ("javac", "java"),
}


def normalize(output: str) -> str:
    """输出归一化（用于判题比对）：逐行 strip 首尾空白，丢弃末尾空行。"""
    lines = [line.strip() for line in (output or "").splitlines()]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


def _runtime_paths(language: str) -> dict[str, str] | None:
    """解析语言运行时；缺任一必需工具返回 None（该语言整体不可用）。"""
    needs = _LANG_NEEDS.get(language)
    if needs is None:
        return None
    paths: dict[str, str] = {}
    for tool in needs:
        path = sys.executable if tool == "python" else shutil.which(tool)
        if not path:
            return None
        paths[tool] = path
    return paths


def _fill(cmd: list[str], paths: dict[str, str], prog: str) -> list[str]:
    """把命令模板里的工具名/占位符替换成实际路径。"""
    out: list[str] = []
    for tok in cmd:
        if tok in paths:
            out.append(paths[tok])
        elif tok == "prog":
            out.append(prog)
        else:
            out.append(tok)
    return out


def _prog_path(tmp: Path) -> str:
    """编译产物路径：Windows 下 go/rustc/g++ 产出带 .exe 后缀。"""
    return str(tmp / ("prog.exe" if os.name == "nt" else "prog"))


def run_cases(
    language: str,
    code: str,
    cases: list[dict],
    timeout_s: float = 5.0,
) -> list[dict]:
    """对一份代码依次运行多个判题用例（共享一个隔离临时目录，编译只做一次）。

    cases: [{input, expected}, ...]；返回逐用例结果
    {input, expected, status, output, error}。
    """
    lang = (language or "").strip().lower()
    if not isinstance(cases, list):
        cases = []
    cleaned = [c for c in cases if isinstance(c, dict)]
    if lang not in _LANG_SOURCE:
        return [
            {
                "input": c.get("input", ""),
                "expected": c.get("expected", ""),
                "status": "error",
                "output": "",
                "error": f"不支持的语言: {language}",
            }
            for c in cleaned
        ]
    paths = _runtime_paths(lang)
    if paths is None:
        return [
            {
                "input": c.get("input", ""),
                "expected": c.get("expected", ""),
                "status": "unavailable",
                "output": "",
                "error": f"未找到 {lang} 运行环境",
            }
            for c in cleaned
        ]
    tmp = Path(tempfile.mkdtemp(prefix="nnjwb-sandbox-"))
    try:
        source = _LANG_SOURCE[lang]
        (tmp / source).write_text(code or "", encoding="utf-8")
        prog = _prog_path(tmp)

        compile_cmd = _LANG_COMPILE.get(lang)
        if compile_cmd is not None:
            try:
                proc = subprocess.run(
                    _fill(compile_cmd, paths, prog),
                    cwd=str(tmp),
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                return [_unavailable_case(c, "编译超时") for c in cleaned]
            except OSError as exc:
                return [_unavailable_case(c, f"无法启动编译器: {exc}") for c in cleaned]
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "").strip()[:2000]
                return [
                    {
                        "input": c.get("input", ""),
                        "expected": c.get("expected", ""),
                        "status": "error",
                        "output": "",
                        "error": detail or f"编译失败（退出码 {proc.returncode}）",
                    }
                    for c in cleaned
                ]

        run_cmd = _fill(_LANG_RUN.get(lang, []), paths, prog)
        results: list[dict] = []
        for c in cleaned:
            input_text = c.get("input", "")
            expected = c.get("expected", "")
            try:
                proc = subprocess.run(
                    run_cmd,
                    cwd=str(tmp),
                    input=input_text,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                results.append(
                    {
                        "input": input_text,
                        "expected": expected,
                        "status": "timeout",
                        "output": "",
                        "error": f"运行超时（{timeout_s}s）",
                    }
                )
                continue
            except OSError as exc:
                results.append(
                    {
                        "input": input_text,
                        "expected": expected,
                        "status": "unavailable",
                        "output": "",
                        "error": f"无法启动运行时: {exc}",
                    }
                )
                continue
            output = proc.stdout or ""
            if proc.returncode != 0:
                results.append(
                    {
                        "input": input_text,
                        "expected": expected,
                        "status": "error",
                        "output": output,
                        "error": (proc.stderr or "").strip()[:2000] or f"程序退出码 {proc.returncode}",
                    }
                )
                continue
            results.append(
                {
                    "input": input_text,
                    "expected": expected,
                    "status": "pass" if normalize(output) == normalize(expected) else "fail",
                    "output": output,
                    "error": "",
                }
            )
        return results
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _unavailable_case(case: dict, message: str) -> dict:
    return {
        "input": case.get("input", ""),
        "expected": case.get("expected", ""),
        "status": "unavailable",
        "output": "",
        "error": message,
    }


def run_case(
    language: str,
    code: str,
    stdin_text: str,
    timeout_s: float = 5.0,
    expected: str = "",
) -> dict:
    """在隔离临时目录中运行一份代码（单个用例），返回判题结果。

    status: pass / fail / error / timeout / unavailable（语义见模块 docstring）。
    """
    results = run_cases(
        language, code, [{"input": stdin_text, "expected": expected}], timeout_s=timeout_s
    )
    if not results:
        return {"status": "error", "output": "", "expected": expected, "error": "无用例"}
    res = dict(results[0])
    res.pop("input", None)
    return res

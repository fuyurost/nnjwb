"""sandbox.py：本地沙箱判题（隔离目录 + 超时 + 输出比对 + 环境探测）。"""

import shutil

import pytest

from nnjwb import sandbox
from nnjwb.sandbox import normalize, run_case, run_cases

# 编译类语言对应的必需工具（与 sandbox._LANG_NEEDS 对应，供本机探测）。
_COMPILER_TOOL = {
    "go": "go",
    "rust": "rustc",
    "cpp": "g++",
    "java": "javac",
}

# 各编译类语言的最小可判题程序：读 stdin 若干整数，输出其和。
_COMPILED_PROGRAMS = {
    "go": (
        'package main\n'
        'import "fmt"\n'
        'func main() {\n'
        '  var a, b int\n'
        '  fmt.Scan(&a, &b)\n'
        '  fmt.Println(a + b)\n'
        '}\n'
    ),
    "rust": (
        'use std::io::{self, Read};\n'
        'fn main() {\n'
        '  let mut s = String::new();\n'
        '  io::stdin().read_to_string(&mut s).unwrap();\n'
        '  let sum: i64 = s.split_whitespace().map(|t| t.parse::<i64>().unwrap()).sum();\n'
        '  println!("{}", sum);\n'
        '}\n'
    ),
    "cpp": (
        '#include <iostream>\n'
        'int main() {\n'
        '  int a, b;\n'
        '  std::cin >> a >> b;\n'
        '  std::cout << (a + b) << std::endl;\n'
        '  return 0;\n'
        '}\n'
    ),
    "java": (
        'import java.util.Scanner;\n'
        'public class Main {\n'
        '  public static void main(String[] args) {\n'
        '    Scanner sc = new Scanner(System.in);\n'
        '    int a = sc.nextInt();\n'
        '    int b = sc.nextInt();\n'
        '    System.out.println(a + b);\n'
        '  }\n'
        '}\n'
    ),
}


def test_normalize():
    assert normalize("  a  \n\n  b \n") == "a\n\nb"
    assert normalize("a\nb\n\n\n") == "a\nb"
    assert normalize("") == ""
    assert normalize(None) == ""


# ---------------------------------------------------------------- python 判题


def test_python_correct_pass():
    res = run_case("python", "print(1 + 1)", "", expected="2")
    assert res["status"] == "pass"
    assert res["output"].strip() == "2"
    assert res["expected"] == "2"
    assert res["error"] == ""


def test_python_wrong_output_fail():
    res = run_case("python", "print(1 + 1)", "", expected="3")
    assert res["status"] == "fail"
    assert res["output"].strip() == "2"


def test_python_stdin_used():
    res = run_case("python", "import sys\nprint(sum(map(int, sys.stdin.read().split())))", "1 2 3\n", expected="6")
    assert res["status"] == "pass"


def test_python_trailing_blank_lines_ignored():
    # 输出末尾多一个空行不应判错（归一化丢弃末尾空行）。
    res = run_case("python", "print('hi')\nprint()", "", expected="hi")
    assert res["status"] == "pass"


def test_python_infinite_loop_timeout():
    res = run_case("python", "while True: pass", "", timeout_s=0.5)
    assert res["status"] == "timeout"
    assert res["error"]


def test_python_syntax_error():
    res = run_case("python", "def broken(:\n    pass", "", expected="")
    assert res["status"] == "error"
    assert res["error"]


def test_python_runtime_crash_is_error():
    res = run_case("python", "raise RuntimeError('boom')", "", expected="")
    assert res["status"] == "error"
    assert "boom" in res["error"]


def test_unsupported_language_is_error():
    res = run_case("brainfuck", "x", "", expected="")
    assert res["status"] == "error"


# ---------------------------------------------------------------- 环境缺失 → unavailable


def test_javascript_unavailable_when_node_missing(monkeypatch):
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: None)
    res = run_case("javascript", "console.log(1)", "", expected="1")
    assert res["status"] == "unavailable"
    assert res["error"]


def test_run_cases_unavailable_when_node_missing(monkeypatch):
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: None)
    results = run_cases("javascript", "console.log(1)", [{"input": "", "expected": "1"}])
    assert len(results) == 1
    assert results[0]["status"] == "unavailable"
    assert results[0]["input"] == ""
    assert results[0]["expected"] == "1"


def test_run_cases_empty_cases_returns_empty():
    assert run_cases("python", "print(1)", []) == []
    assert run_cases("python", "print(1)", "not-a-list") == []


# ---------------------------------------------------------------- 编译类语言


@pytest.mark.parametrize("language", ["go", "rust", "cpp", "java"])
def test_compiled_language_run_or_unavailable(language):
    code = _COMPILED_PROGRAMS[language]
    if shutil.which(_COMPILER_TOOL[language]) is None:
        # 本机无编译器 → 走 unavailable 路径（不尝试编译）。
        res = run_case(language, code, "1 2\n", expected="3")
        assert res["status"] == "unavailable"
        return
    res = run_case(language, code, "3 4\n", expected="7")
    # 编译器存在：完整工具链可编译运行 → pass；缺链接器等环节 → 编译失败 error。
    # 两者都证明走了真实编译路径，绝不可能是 unavailable（不尝试编译）。
    assert res["status"] in ("pass", "error")
    if res["status"] == "pass":
        assert res["output"].strip() == "7"


def test_compiled_language_compile_error():
    if shutil.which("rustc") is None:
        pytest.skip("本机没有 rustc")
    res = run_case("rust", "fn main() { this is not rust }", "", expected="")
    assert res["status"] == "error"
    assert res["error"]


# ---------------------------------------------------------------- run_cases 共享目录


def test_run_cases_multiple_cases_shared_dir():
    code = "import sys\nfor line in sys.stdin:\n    line = line.strip()\n    if line:\n        print(sum(map(int, line.split())))"
    cases = [
        {"input": "1 2 3\n", "expected": "6"},
        {"input": "-1 -2\n", "expected": "-3"},
        {"input": "0 0 0\n", "expected": "1"},  # 故意错误期望 → fail
    ]
    results = run_cases("python", code, cases)
    assert [r["status"] for r in results] == ["pass", "pass", "fail"]
    assert results[0]["output"].strip() == "6"
    assert results[2]["output"].strip() == "0"
    # 逐用例结果带 input/expected 便于回显。
    assert results[1]["input"] == "-1 -2\n"
    assert results[1]["expected"] == "-3"


def test_run_case_wraps_run_cases():
    res = run_case("python", "print('ok')", "", expected="ok")
    assert set(res) == {"status", "output", "expected", "error"}
    assert res["status"] == "pass"

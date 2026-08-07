"""共享测试夹具。"""

from pathlib import Path

import pytest

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES


class FakePrompter:
    """脚本化答案的 Prompter 替身：按调用顺序消费答案，记录全部调用。"""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def select(self, message, choices, default=None):
        self.calls.append(("select", message, list(choices), default))
        return self._next()

    def text(self, message, default="", secret=False):
        self.calls.append(("text", message, default, secret))
        return self._next()

    def confirm(self, message, default=True):
        self.calls.append(("confirm", message, default))
        return self._next()

    def _next(self):
        if not self.answers:
            raise AssertionError("答案不足：prompter 调用超出脚本")
        return self.answers.pop(0)

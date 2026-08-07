"""cli.py：build 全流程、缺 key、--dump-prompt、--from-curriculum、serve、--version、clamp。"""

import json
import socket

from typer.testing import CliRunner

from fake_llm_server import FAKE_CURRICULUM
from nnjwb import __version__
from nnjwb.cli import app
from nnjwb.llm import MISSING_KEY_MESSAGE

runner = CliRunner()


def curriculum_json():
    return json.dumps(FAKE_CURRICULUM, ensure_ascii=False)


def _streams(result):
    return (result.stdout or "") + (result.stderr or "")


def test_build_full_flow(fixtures_dir, tmp_path, monkeypatch):
    def fake_chat(messages, **kwargs):
        return curriculum_json()

    monkeypatch.setattr("nnjwb.cli.chat", fake_chat)
    out_dir = tmp_path / "out"
    result = runner.invoke(
        app,
        ["build", str(fixtures_dir / "corpus.jsonl"), "--out", str(out_dir)],
    )
    assert result.exit_code == 0, _streams(result)
    assert (out_dir / "index.html").exists()
    assert (out_dir / "curriculum.json").exists()
    stdout = _streams(result)
    assert "语料单元" in stdout
    assert "课程数" in stdout
    assert "练习数" in stdout
    assert "已生成" in stdout
    saved = json.loads((out_dir / "curriculum.json").read_text(encoding="utf-8"))
    assert len(saved["lessons"]) == 2
    assert saved["lessons"][0]["references"][0]["path"] == "basics"


def test_build_missing_key(fixtures_dir, tmp_path, monkeypatch):
    monkeypatch.delenv("NNJWB_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result = runner.invoke(
        app,
        ["build", str(fixtures_dir / "corpus.jsonl"), "--out", str(tmp_path / "out")],
    )
    assert result.exit_code == 1
    assert MISSING_KEY_MESSAGE in _streams(result)


def test_dump_prompt(fixtures_dir):
    result = runner.invoke(app, ["build", str(fixtures_dir / "corpus.jsonl"), "--dump-prompt"])
    assert result.exit_code == 0, _streams(result)
    messages = json.loads(result.output)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "语料站点" in messages[1]["content"]


def test_build_from_curriculum(fixtures_dir, tmp_path, monkeypatch):
    curriculum_file = tmp_path / "curriculum.json"
    curriculum_file.write_text(curriculum_json(), encoding="utf-8")

    def boom(*args, **kwargs):
        raise AssertionError("chat 不应被调用")

    monkeypatch.setattr("nnjwb.cli.chat", boom)
    out_dir = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "build",
            str(fixtures_dir / "corpus.jsonl"),
            "--from-curriculum",
            str(curriculum_file),
            "--out",
            str(out_dir),
        ],
    )
    assert result.exit_code == 0, _streams(result)
    assert (out_dir / "index.html").exists()
    assert (out_dir / "curriculum.json").exists()


def test_build_quiet_suppresses_summary(fixtures_dir, tmp_path, monkeypatch):
    def fake_chat(messages, **kwargs):
        return curriculum_json()

    monkeypatch.setattr("nnjwb.cli.chat", fake_chat)
    result = runner.invoke(
        app,
        [
            "build",
            str(fixtures_dir / "corpus.jsonl"),
            "--out",
            str(tmp_path / "out"),
            "--quiet",
        ],
    )
    assert result.exit_code == 0, _streams(result)
    assert "课程数" not in _streams(result)
    assert "已生成" not in _streams(result)
    assert (tmp_path / "out" / "index.html").exists()


# ---------------------------------------------------------------- 版本 / clamp


def test_version_flag():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == f"nnjwb {__version__}"


def test_build_clamps_exercises_per_lesson(fixtures_dir, tmp_path, monkeypatch):
    def fake_chat(messages, **kwargs):
        return curriculum_json()

    monkeypatch.setattr("nnjwb.cli.chat", fake_chat)
    result = runner.invoke(
        app,
        [
            "build",
            str(fixtures_dir / "corpus.jsonl"),
            "--out",
            str(tmp_path / "low"),
            "--exercises-per-lesson",
            "2",
        ],
    )
    assert result.exit_code == 0, _streams(result)
    assert "已按范围 [3,6] 调整练习数: 2 → 3" in _streams(result)
    result = runner.invoke(
        app,
        [
            "build",
            str(fixtures_dir / "corpus.jsonl"),
            "--out",
            str(tmp_path / "high"),
            "--exercises-per-lesson",
            "9",
        ],
    )
    assert result.exit_code == 0, _streams(result)
    assert "已按范围 [3,6] 调整练习数: 9 → 6" in _streams(result)


def test_dump_prompt_uses_clamped_value(fixtures_dir):
    result = runner.invoke(
        app,
        [
            "build",
            str(fixtures_dir / "corpus.jsonl"),
            "--dump-prompt",
            "--exercises-per-lesson",
            "2",
        ],
    )
    assert result.exit_code == 0, _streams(result)
    assert "已按范围 [3,6] 调整练习数: 2 → 3" in _streams(result)
    messages = json.loads(result.stdout)
    assert "倾向 3 个" in messages[1]["content"]


def test_build_help_shows_50000_default():
    result = runner.invoke(app, ["build", "--help"])
    assert result.exit_code == 0
    assert "50000" in result.output


# ---------------------------------------------------------------- serve


def test_serve_smoke_with_from_curriculum(fixtures_dir, tmp_path, monkeypatch):
    def fake_chat(messages, **kwargs):
        return "你好"

    monkeypatch.setattr("nnjwb.cli.chat", fake_chat)
    monkeypatch.setattr("http.server.ThreadingHTTPServer.serve_forever", lambda self: None)
    curriculum_file = tmp_path / "curriculum.json"
    curriculum_file.write_text(curriculum_json(), encoding="utf-8")
    out_dir = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "serve",
            str(fixtures_dir / "corpus.jsonl"),
            "--from-curriculum",
            str(curriculum_file),
            "--out",
            str(out_dir),
            "--port",
            "0",
        ],
    )
    assert result.exit_code == 0, _streams(result)
    stdout = _streams(result)
    assert "已启动教学环境: http://127.0.0.1:0/" in stdout
    assert "AI 助教已就绪：答疑 / 实时出题 / 开放题批改（Ctrl+C 退出）" in stdout
    assert (out_dir / "index.html").exists()
    assert (out_dir / "curriculum.json").exists()


def test_serve_reuses_existing_curriculum(fixtures_dir, tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("chat 不应被调用（复用了已有 curriculum.json）")

    monkeypatch.setattr("nnjwb.cli.chat", boom)
    monkeypatch.setattr("http.server.ThreadingHTTPServer.serve_forever", lambda self: None)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "curriculum.json").write_text(curriculum_json(), encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "serve",
            str(fixtures_dir / "corpus.jsonl"),
            "--out",
            str(out_dir),
            "--port",
            "0",
        ],
    )
    assert result.exit_code == 0, _streams(result)
    assert "已启动教学环境" in _streams(result)


def test_serve_port_busy_exits_1(fixtures_dir, tmp_path, monkeypatch):
    monkeypatch.setattr("http.server.ThreadingHTTPServer.serve_forever", lambda self: None)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    port = sock.getsockname()[1]
    try:
        curriculum_file = tmp_path / "curriculum.json"
        curriculum_file.write_text(curriculum_json(), encoding="utf-8")
        result = runner.invoke(
            app,
            [
                "serve",
                str(fixtures_dir / "corpus.jsonl"),
                "--from-curriculum",
                str(curriculum_file),
                "--out",
                str(tmp_path / "out"),
                "--port",
                str(port),
            ],
        )
        assert result.exit_code == 1
        assert "已启动教学环境" not in _streams(result)
    finally:
        sock.close()


def test_serve_command_in_help():
    result = runner.invoke(app, ["serve", "--help"])
    assert result.exit_code == 0
    assert "--rebuild" in result.output
    assert "--port" in result.output
    assert "--host" in result.output


# ---------------------------------------------------------------- 裸启动 / review


def test_bare_invocation_runs_wizard(monkeypatch):
    called = []
    monkeypatch.setattr("nnjwb.cli.run_wizard", lambda prompter=None: called.append(prompter))
    result = runner.invoke(app, [])
    assert result.exit_code == 0
    assert len(called) == 1  # run_wizard 被调用


def test_review_command_abandon(fixtures_dir, tmp_path, monkeypatch):
    curriculum_file = tmp_path / "curriculum.json"
    curriculum_file.write_text(curriculum_json(), encoding="utf-8")
    monkeypatch.setattr("nnjwb.cli.review_curriculum", lambda *args, **kwargs: None)
    result = runner.invoke(
        app,
        ["review", str(fixtures_dir / "corpus.jsonl"), "--curriculum", str(curriculum_file)],
    )
    assert result.exit_code == 0, _streams(result)
    assert "已放弃，未保存" in _streams(result)


def test_review_command_saves(fixtures_dir, tmp_path, monkeypatch):
    curriculum_file = tmp_path / "curriculum.json"
    curriculum_file.write_text(curriculum_json(), encoding="utf-8")

    def fake_review(*args, **kwargs):
        data = json.loads(curriculum_json())
        data["title"] = "审阅后标题"
        return data

    monkeypatch.setattr("nnjwb.cli.review_curriculum", fake_review)
    result = runner.invoke(
        app,
        ["review", str(fixtures_dir / "corpus.jsonl"), "--curriculum", str(curriculum_file)],
    )
    assert result.exit_code == 0, _streams(result)
    assert "已保存" in _streams(result)
    saved = json.loads(curriculum_file.read_text(encoding="utf-8"))
    assert saved["title"] == "审阅后标题"


def test_review_in_help():
    result = runner.invoke(app, ["review", "--help"])
    assert result.exit_code == 0
    assert "--curriculum" in result.output

"""cli.py：build 全流程、缺 key、--dump-prompt、--from-curriculum、serve、--version、clamp、dev。"""

import json
import socket

import pytest
from typer.testing import CliRunner

from conftest import FakePrompter
from fake_llm_server import FAKE_CURRICULUM
from nnjwb import __version__, config
from nnjwb.cli import (
    DEV_MENU_CLEAR_DATA,
    DEV_MENU_CLEAR_KEY,
    DEV_MENU_CLEAN_OUT,
    DEV_MENU_CONFIG_PATH,
    DEV_MENU_EXIT,
    DEV_MENU_VIEW,
    DEV_MENU_ZONES,
    _dev_menu,
    app,
)
from nnjwb.llm import MISSING_KEY_MESSAGE

runner = CliRunner()


@pytest.fixture(autouse=True)
def _isolated_config_dir(tmp_path, monkeypatch):
    """隔离本机配置，避免测试写入真实 ~/.nnjwb。"""
    monkeypatch.setenv("NNJWB_CONFIG_DIR", str(tmp_path / "nnjwb-cfg"))


def curriculum_json():
    return json.dumps(FAKE_CURRICULUM, ensure_ascii=False)


def batch_curriculum_json(k):
    """第 k 批的课程 JSON：id/title 带批号，避免跨批去重。"""
    c = json.loads(curriculum_json())
    for lesson in c["lessons"]:
        lesson["id"] = f"b{k}-{lesson['id']}"
        lesson["title"] = f"第{k}批-{lesson['title']}"
    return json.dumps(c, ensure_ascii=False)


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


# ---------------------------------------------------------------- --coverage 分批生成


def test_build_coverage_flow(fixtures_dir, tmp_path, monkeypatch):
    calls = []

    def fake_chat(messages, **kwargs):
        calls.append(messages)
        return batch_curriculum_json(len(calls))

    monkeypatch.setattr("nnjwb.cli.chat", fake_chat)
    monkeypatch.setattr("nnjwb.cli.typer.confirm", lambda *a, **kw: True)
    out_dir = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "build",
            str(fixtures_dir / "corpus.jsonl"),
            "--out",
            str(out_dir),
            "--coverage",
            "--max-context-tokens",
            "10",
        ],
    )
    assert result.exit_code == 0, _streams(result)
    stdout = _streams(result)
    assert "预计输入约" in stdout  # 费用预估
    assert "分批: 4 批 · 覆盖单元 4/4" in stdout
    assert "课程数: 8" in stdout
    assert len(calls) == 4  # 每批一次 LLM 调用
    saved = json.loads((out_dir / "curriculum.json").read_text(encoding="utf-8"))
    assert len(saved["lessons"]) == 8


def test_build_coverage_yes_skips_confirm(fixtures_dir, tmp_path, monkeypatch):
    calls = []

    def fake_chat(messages, **kwargs):
        calls.append(messages)
        return batch_curriculum_json(len(calls))

    monkeypatch.setattr("nnjwb.cli.chat", fake_chat)

    def boom(*a, **kw):
        raise AssertionError("confirm 不应被调用（--yes）")

    monkeypatch.setattr("nnjwb.cli.typer.confirm", boom)
    result = runner.invoke(
        app,
        [
            "build",
            str(fixtures_dir / "corpus.jsonl"),
            "--out",
            str(tmp_path / "out"),
            "--coverage",
            "--max-context-tokens",
            "10",
            "--yes",
        ],
    )
    assert result.exit_code == 0, _streams(result)
    assert "预计输入约" in _streams(result)
    assert len(calls) == 4


def test_build_coverage_confirm_declined_aborts(fixtures_dir, tmp_path, monkeypatch):
    calls = []

    def fake_chat(messages, **kwargs):
        calls.append(messages)
        return curriculum_json()

    monkeypatch.setattr("nnjwb.cli.chat", fake_chat)
    monkeypatch.setattr("nnjwb.cli.typer.confirm", lambda *a, **kw: False)
    out_dir = tmp_path / "out"
    result = runner.invoke(
        app,
        ["build", str(fixtures_dir / "corpus.jsonl"), "--out", str(out_dir), "--coverage"],
    )
    assert result.exit_code == 0
    assert calls == []  # 拒绝后不调用 LLM
    assert not (out_dir / "curriculum.json").exists()


# ---------------------------------------------------------------- 语料哈希缓存


def test_build_cache_hit_reuses_without_llm(fixtures_dir, tmp_path, monkeypatch):
    calls = []

    def fake_chat(messages, **kwargs):
        calls.append(messages)
        return curriculum_json()

    monkeypatch.setattr("nnjwb.cli.chat", fake_chat)
    out_dir = tmp_path / "out"
    r1 = runner.invoke(app, ["build", str(fixtures_dir / "corpus.jsonl"), "--out", str(out_dir)])
    assert r1.exit_code == 0, _streams(r1)
    assert len(calls) == 1
    assert (out_dir / ".nnjwb-cache.json").exists()
    # 语料与选项未变 → 复用，不再调用 LLM
    r2 = runner.invoke(app, ["build", str(fixtures_dir / "corpus.jsonl"), "--out", str(out_dir)])
    assert r2.exit_code == 0, _streams(r2)
    assert "语料未变化，复用已有课程（0 token）" in _streams(r2)
    assert len(calls) == 1


def test_build_cache_miss_on_corpus_change(fixtures_dir, tmp_path, monkeypatch):
    calls = []

    def fake_chat(messages, **kwargs):
        calls.append(messages)
        return curriculum_json()

    monkeypatch.setattr("nnjwb.cli.chat", fake_chat)
    corpus_file = fixtures_dir / "corpus.jsonl"
    out_dir = tmp_path / "out"
    r1 = runner.invoke(app, ["build", str(corpus_file), "--out", str(out_dir)])
    assert r1.exit_code == 0, _streams(r1)
    assert len(calls) == 1
    # 语料字节变化 → key 变化 → 重新生成
    modified = tmp_path / "corpus.jsonl"
    modified.write_text(corpus_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    r2 = runner.invoke(app, ["build", str(modified), "--out", str(out_dir)])
    assert r2.exit_code == 0, _streams(r2)
    assert len(calls) == 2
    assert "语料未变化" not in _streams(r2)


def test_build_cache_no_cache_flag(fixtures_dir, tmp_path, monkeypatch):
    calls = []

    def fake_chat(messages, **kwargs):
        calls.append(messages)
        return curriculum_json()

    monkeypatch.setattr("nnjwb.cli.chat", fake_chat)
    out_dir = tmp_path / "out"
    r1 = runner.invoke(app, ["build", str(fixtures_dir / "corpus.jsonl"), "--out", str(out_dir)])
    assert r1.exit_code == 0, _streams(r1)
    assert len(calls) == 1
    r2 = runner.invoke(
        app,
        ["build", str(fixtures_dir / "corpus.jsonl"), "--out", str(out_dir), "--no-cache"],
    )
    assert r2.exit_code == 0, _streams(r2)
    assert len(calls) == 2


def test_build_coverage_cache_hit(fixtures_dir, tmp_path, monkeypatch):
    calls = []

    def fake_chat(messages, **kwargs):
        calls.append(messages)
        return batch_curriculum_json(len(calls))

    monkeypatch.setattr("nnjwb.cli.chat", fake_chat)
    out_dir = tmp_path / "out"
    args = [
        "build",
        str(fixtures_dir / "corpus.jsonl"),
        "--out",
        str(out_dir),
        "--coverage",
        "--max-context-tokens",
        "10",
    ]
    r1 = runner.invoke(app, args + ["--yes"])
    assert r1.exit_code == 0, _streams(r1)
    assert len(calls) == 4
    r2 = runner.invoke(app, args + ["--yes"])
    assert r2.exit_code == 0, _streams(r2)
    assert "语料未变化，复用已有课程（0 token）" in _streams(r2)
    assert len(calls) == 4  # 未再调用 LLM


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
    assert "--coverage" in result.output
    assert "--embed-corpus" in result.output
    assert "--yes" in result.output
    assert "--no-cache" in result.output


def test_build_embed_corpus_flag(fixtures_dir, tmp_path, monkeypatch):
    def fake_chat(messages, **kwargs):
        return curriculum_json()

    monkeypatch.setattr("nnjwb.cli.chat", fake_chat)
    out_dir = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "build",
            str(fixtures_dir / "corpus.jsonl"),
            "--out",
            str(out_dir),
            "--embed-corpus",
        ],
    )
    assert result.exit_code == 0, _streams(result)
    streams = _streams(result)
    assert "已嵌入语料 4 单元（约 0.0 MB）" in streams
    saved = json.loads((out_dir / "curriculum.json").read_text(encoding="utf-8"))
    assert len(saved["units"]) == 4
    assert saved["units"][0]["path"] == "basics"
    html = (out_dir / "index.html").read_text(encoding="utf-8")
    assert '<a class="nav-link" href="#/corpus">语料库</a>' in html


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


# ---------------------------------------------------------------- 开发者模式


def test_dev_help():
    result = runner.invoke(app, ["dev", "--help"])
    assert result.exit_code == 0
    assert "开发者模式" in result.output


def test_dev_view_config_masks_key(capsys):
    config.set_api_key("sk-abcdefghij")
    _dev_menu(FakePrompter([DEV_MENU_VIEW, DEV_MENU_EXIT]))
    out = capsys.readouterr().out
    assert "API Key: sk-a…ghij" in out  # 打码显示，不露完整 key
    assert "sk-abcdefghij" not in out
    assert "配置文件" in out


def test_dev_clear_api_key(capsys):
    config.set_api_key("sk-abcdefghij")
    _dev_menu(FakePrompter([DEV_MENU_CLEAR_KEY, True, DEV_MENU_EXIT]))
    out = capsys.readouterr().out
    assert "已清空本机 API Key" in out
    assert config.get_api_key() == ""


def test_dev_clear_api_key_declined_keeps_key(capsys):
    config.set_api_key("sk-abcdefghij")
    _dev_menu(FakePrompter([DEV_MENU_CLEAR_KEY, False, DEV_MENU_EXIT]))
    assert config.get_api_key() == "sk-abcdefghij"


def test_dev_manage_zones_removes_registration(tmp_path, capsys):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "index.html").write_text("x", encoding="utf-8")
    config.add_zone(name="示例站", title="示例站", out_dir=str(out_dir), corpus="c.jsonl")
    label = f"1. 示例站（{out_dir}）"
    _dev_menu(FakePrompter([DEV_MENU_ZONES, label, True, DEV_MENU_EXIT]))
    out = capsys.readouterr().out
    assert "已删除注册" in out
    assert config.list_zones() == []
    assert (out_dir / "index.html").exists()  # 只删注册，不删文件


def test_dev_manage_zones_empty(capsys):
    _dev_menu(FakePrompter([DEV_MENU_ZONES, DEV_MENU_EXIT]))
    assert "暂无学习区" in capsys.readouterr().out


def test_dev_clean_output_dirs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "out-real"
    target.mkdir()
    (target / "index.html").write_text("x", encoding="utf-8")
    (tmp_path / "keep.txt").write_text("keep", encoding="utf-8")
    _dev_menu(FakePrompter([DEV_MENU_CLEAN_OUT, "1", True, DEV_MENU_EXIT]))
    out = capsys.readouterr().out
    assert "out-real" in out
    assert "已删除" in out
    assert not target.exists()
    assert (tmp_path / "keep.txt").exists()  # 绝不误删其他文件


def test_dev_clean_output_dirs_none_found(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    _dev_menu(FakePrompter([DEV_MENU_CLEAN_OUT, DEV_MENU_EXIT]))
    assert "未找到以 out 开头的输出目录" in capsys.readouterr().out


def test_dev_clean_output_dirs_skips_confirm_declined(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "out-xss"
    target.mkdir()
    _dev_menu(FakePrompter([DEV_MENU_CLEAN_OUT, "1", False, DEV_MENU_EXIT]))
    assert "已取消" in capsys.readouterr().out
    assert target.exists()


def test_dev_clear_learning_data(tmp_path, capsys):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "error-book.json").write_text("{}", encoding="utf-8")
    (out_dir / "sessions").mkdir()
    (out_dir / "sessions" / "s1.json").write_text("{}", encoding="utf-8")
    (out_dir / "curriculum.json").write_text("{}", encoding="utf-8")
    config.add_zone(name="站", title="站", out_dir=str(out_dir), corpus="c.jsonl")
    _dev_menu(FakePrompter([DEV_MENU_CLEAR_DATA, True, DEV_MENU_EXIT]))
    out = capsys.readouterr().out
    assert "已清空学习数据" in out
    assert not (out_dir / "error-book.json").exists()
    assert not (out_dir / "sessions").exists()
    assert (out_dir / "curriculum.json").exists()  # 课程文件不受影响


def test_dev_clear_learning_data_none_found(tmp_path, capsys):
    _dev_menu(FakePrompter([DEV_MENU_CLEAR_DATA, DEV_MENU_EXIT]))
    assert "未找到学习数据" in capsys.readouterr().out


def test_dev_print_config_path(capsys):
    _dev_menu(FakePrompter([DEV_MENU_CONFIG_PATH, DEV_MENU_EXIT]))
    assert str(config.config_path()) in capsys.readouterr().out


def test_build_registers_zone(fixtures_dir, tmp_path, monkeypatch):
    def fake_chat(messages, **kwargs):
        return curriculum_json()

    monkeypatch.setattr("nnjwb.cli.chat", fake_chat)
    out_dir = tmp_path / "out"
    result = runner.invoke(
        app,
        ["build", str(fixtures_dir / "corpus.jsonl"), "--out", str(out_dir), "--title", "CLI课程"],
    )
    assert result.exit_code == 0, _streams(result)
    zones = config.list_zones()
    assert len(zones) == 1
    assert zones[0]["out_dir"] == str(out_dir)
    assert zones[0]["title"] == "CLI课程"
    assert zones[0]["corpus"] == str(fixtures_dir / "corpus.jsonl")

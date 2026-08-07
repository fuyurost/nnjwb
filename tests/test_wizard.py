"""wizard.py：FakePrompter 驱动的端到端交互流（不经 questionary）。"""

import json
from pathlib import Path

from conftest import FakePrompter
from fake_llm_server import FAKE_CURRICULUM
from nnjwb import wizard as wz
from nnjwb.curriculum import validate_curriculum

MODE_BUILD = wz.MODE_BUILD
MODE_SERVE = wz.MODE_SERVE
MODE_REVIEW = wz.MODE_REVIEW
MODE_EXIT = wz.MODE_EXIT

FAKE_BASE = "http://127.0.0.1:8099/v1"


def _fake_json():
    return json.dumps(FAKE_CURRICULUM, ensure_ascii=False)


def _messages(calls):
    return [c[1] for c in calls]


# ---------------------------------------------------------------- 退出


def test_exit_flow(capsys):
    prompter = FakePrompter([MODE_EXIT])
    wz.run_wizard(prompter)
    out = capsys.readouterr().out
    assert wz.BANNER in out
    assert "再见！" in out


def test_interrupt_at_mode_select_exits(capsys):
    prompter = FakePrompter([""])
    wz.run_wizard(prompter)
    assert "再见！" in capsys.readouterr().out


# ---------------------------------------------------------------- build 流程


def test_build_flow(fixtures_dir, tmp_path, monkeypatch, capsys):
    chat_calls = []

    def fake_chat(messages, **kwargs):
        chat_calls.append(messages)
        return _fake_json()

    monkeypatch.setattr("nnjwb.wizard.chat", fake_chat)
    monkeypatch.setattr("nnjwb.wizard.list_models", lambda base_url, api_key: [])
    out_dir = tmp_path / "out"
    prompter = FakePrompter(
        [
            MODE_BUILD,
            str(fixtures_dir / "corpus.jsonl"),
            "测试课程",
            FAKE_BASE,
            "test-key",
            "deepseek-chat",
            False,  # 是否现在审阅大纲？
            False,  # 是否现在启动实时教学环境？
            MODE_EXIT,
        ]
    )
    wz.run_wizard(prompter, out=out_dir)
    out = capsys.readouterr().out

    # 提示按顺序出现（base/key 在模型之前，模型选择最后）
    msgs = _messages(prompter.calls)
    assert msgs[0] == "请选择模式："
    assert msgs[1] == "语料路径（corpus.jsonl / corpus.json / corpus.md）："
    assert msgs[2] == "课程标题："
    assert msgs[3] == "Base URL："
    assert msgs[4] == "API Key（留空则使用环境变量）："
    assert msgs[5] == "请选择模型："
    assert msgs[6] == "是否现在审阅大纲？"
    assert msgs[7] == "是否现在启动实时教学环境（localhost）？"
    # 标题默认值来自语料 site
    assert prompter.calls[2][2] == "示例Python站"
    # 模型选择默认 deepseek-chat（拉取为空 → 内置列表）
    assert prompter.calls[5][3] == "deepseek-chat"

    # 生成进度与摘要
    assert "正在生成课程大纲（约 10-30 秒）…" in out
    assert "语料单元: 4" in out
    assert "课程数: 2" in out
    assert "练习数: 6" in out
    assert "丢弃的 corpus_refs: 0" in out
    assert f"已生成: {out_dir}/index.html" in out

    # 输出目录
    assert (out_dir / "index.html").exists()
    assert (out_dir / "curriculum.json").exists()
    saved = json.loads((out_dir / "curriculum.json").read_text(encoding="utf-8"))
    assert len(saved["lessons"]) == 2

    # 只做了一次生成调用
    assert len(chat_calls) == 1


def test_build_invalid_corpus_reasks(fixtures_dir, tmp_path, monkeypatch, capsys):
    def fake_chat(messages, **kwargs):
        return _fake_json()

    monkeypatch.setattr("nnjwb.wizard.chat", fake_chat)
    monkeypatch.setattr("nnjwb.wizard.list_models", lambda base_url, api_key: [])
    out_dir = tmp_path / "out"
    prompter = FakePrompter(
        [
            MODE_BUILD,
            "bogus_path",  # 第一个答案无效 → 报错重问
            str(fixtures_dir / "corpus.jsonl"),
            "测试课程",
            FAKE_BASE,
            "test-key",
            "deepseek-chat",
            False,
            False,
            MODE_EXIT,
        ]
    )
    wz.run_wizard(prompter, out=out_dir)
    out = capsys.readouterr().out
    assert "语料文件不存在: bogus_path" in out
    assert f"已生成: {out_dir}/index.html" in out
    msgs = _messages(prompter.calls)
    assert msgs.count("语料路径（corpus.jsonl / corpus.json / corpus.md）：") == 2


def test_build_missing_key_warns(fixtures_dir, tmp_path, monkeypatch, capsys):
    def fake_chat(messages, **kwargs):
        return _fake_json()

    monkeypatch.setattr("nnjwb.wizard.chat", fake_chat)
    prompter = FakePrompter(
        [
            MODE_BUILD,
            str(fixtures_dir / "corpus.jsonl"),
            "测试课程",
            FAKE_BASE,
            "",  # 空 key
            "deepseek-chat",
            False,
            False,
            MODE_EXIT,
        ]
    )
    wz.run_wizard(prompter, out=tmp_path / "out")
    assert wz.MISSING_KEY_WARNING in capsys.readouterr().out


# ---------------------------------------------------------------- build → review → serve 链


def test_build_review_serve_chain(fixtures_dir, tmp_path, monkeypatch, capsys):
    def fake_chat(messages, **kwargs):
        return _fake_json()

    monkeypatch.setattr("nnjwb.wizard.chat", fake_chat)
    monkeypatch.setattr("nnjwb.wizard.list_models", lambda base_url, api_key: [])

    def boom(*args, **kwargs):
        raise AssertionError("serve 复用已有课程时不应调用 chat")

    monkeypatch.setattr("nnjwb.cli.chat", boom)

    def fake_review(prompter, curriculum, units, chat_fn, lessons_max, exercises_per_lesson):
        reviewed = json.loads(_fake_json())
        reviewed["title"] = "审阅后标题"
        return reviewed

    monkeypatch.setattr("nnjwb.wizard.review_curriculum", fake_review)

    class FakeServer:
        def serve_forever(self):
            pass

        def server_close(self):
            pass

    monkeypatch.setattr("nnjwb.cli.create_server", lambda host, port, out_dir, ctx: FakeServer())

    out_dir = tmp_path / "out"
    prompter = FakePrompter(
        [
            MODE_BUILD,
            str(fixtures_dir / "corpus.jsonl"),
            "测试课程",
            FAKE_BASE,
            "test-key",
            "deepseek-chat",
            True,   # 是否现在审阅大纲？ → 进入 review（fake）
            True,   # 是否现在启动实时教学环境？ → serve（复用审阅后的课程）
            MODE_EXIT,
        ]
    )
    wz.run_wizard(prompter, out=out_dir)
    out = capsys.readouterr().out
    assert "已生成" not in out  # 启动 serve 后不再打印 已生成
    # 审阅修改已重新渲染，serve 复用的是审阅后的课程
    saved = json.loads((out_dir / "curriculum.json").read_text(encoding="utf-8"))
    assert saved["title"] == "审阅后标题"


# ---------------------------------------------------------------- serve 流程复用


def test_serve_flow_reuses_existing_curriculum(fixtures_dir, tmp_path, monkeypatch, capsys):
    def boom(*args, **kwargs):
        raise AssertionError("serve 复用已有 curriculum.json 时不应调用 chat")

    monkeypatch.setattr("nnjwb.wizard.chat", boom)
    monkeypatch.setattr("nnjwb.cli.chat", boom)
    monkeypatch.setattr("http.server.ThreadingHTTPServer.serve_forever", lambda self: None)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "curriculum.json").write_text(_fake_json(), encoding="utf-8")

    prompter = FakePrompter(
        [
            MODE_SERVE,
            str(fixtures_dir / "corpus.jsonl"),
            FAKE_BASE,
            "",    # 空 key：复用路径不需要生成 → 不应出现缺 key 警告
            "deepseek-chat",
            "0",   # 端口
            False,  # 重新生成课程？→ 复用
            MODE_EXIT,
        ]
    )
    wz.run_wizard(prompter, out=out_dir)
    out = capsys.readouterr().out
    assert "已启动教学环境" in out
    assert wz.MISSING_KEY_WARNING not in out


def test_serve_flow_regenerate_calls_chat(fixtures_dir, tmp_path, monkeypatch, capsys):
    def fake_chat(messages, **kwargs):
        return _fake_json()

    # serve 生成路径走 cli.run_serve 内部的 chat 调用器
    monkeypatch.setattr("nnjwb.cli.chat", fake_chat)
    monkeypatch.setattr("nnjwb.wizard.list_models", lambda base_url, api_key: [])
    monkeypatch.setattr("http.server.ThreadingHTTPServer.serve_forever", lambda self: None)

    out_dir = tmp_path / "out"
    prompter = FakePrompter(
        [
            MODE_SERVE,
            str(fixtures_dir / "corpus.jsonl"),
            FAKE_BASE,
            "test-key",
            "deepseek-chat",
            "0",
            True,  # 重新生成课程？→ 走 LLM 生成
            MODE_EXIT,
        ]
    )
    wz.run_wizard(prompter, out=out_dir)
    out = capsys.readouterr().out
    assert "已启动教学环境" in out
    saved = json.loads((out_dir / "curriculum.json").read_text(encoding="utf-8"))
    assert len(saved["lessons"]) == 2


# ---------------------------------------------------------------- 语料提示


def test_ask_corpus_prints_omwb_tip(tmp_path, capsys):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("{}", encoding="utf-8")
    prompter = FakePrompter([str(corpus)])
    assert wz._ask_corpus(prompter) == str(corpus)
    out = capsys.readouterr().out
    assert "oh-my-wikibro" in out
    assert "https://github.com/fuyurost/oh-my-wikibro" in out
    assert "\x1b]8;;" in out
    assert out.count("提示：如需把文档提取为语料") == 1


def test_ask_corpus_tip_not_repeated_on_retry(tmp_path, capsys):
    missing = tmp_path / "missing.jsonl"
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("{}", encoding="utf-8")
    prompter = FakePrompter([str(missing), str(corpus)])
    assert wz._ask_corpus(prompter) == str(corpus)
    out = capsys.readouterr().out
    assert out.count("提示：如需把文档提取为语料") == 1


# ---------------------------------------------------------------- 模型自动拉取


def test_ask_model_fetch_success(monkeypatch, capsys):
    def fake_list_models(base_url, api_key):
        assert base_url == FAKE_BASE
        assert api_key == "test-key"
        return ["alpha-model", "beta-model"]

    monkeypatch.setattr("nnjwb.wizard.list_models", fake_list_models)
    prompter = FakePrompter(["alpha-model"])
    chosen = wz._ask_model(prompter, FAKE_BASE, "test-key")
    assert chosen == "alpha-model"
    out = capsys.readouterr().out
    assert "已从接口拉取 2 个模型" in out
    # select 使用拉取列表 + 自定义…
    select_call = prompter.calls[0]
    assert select_call[0] == "select"
    assert select_call[2] == ["alpha-model", "beta-model", wz.MODEL_CUSTOM]
    # 默认标记第一个模型
    assert select_call[3] == "alpha-model"


def test_ask_model_fetch_success_default_from_env(monkeypatch, capsys):
    monkeypatch.setenv("NNJWB_MODEL", "beta-model")
    monkeypatch.setattr(
        "nnjwb.wizard.list_models", lambda base_url, api_key: ["alpha-model", "beta-model"]
    )
    prompter = FakePrompter(["beta-model"])
    assert wz._ask_model(prompter, FAKE_BASE, "test-key") == "beta-model"
    # 命中 NNJWB_MODEL 时以其为默认
    assert prompter.calls[0][3] == "beta-model"


def test_ask_model_fetch_success_custom(monkeypatch, capsys):
    monkeypatch.setattr("nnjwb.wizard.list_models", lambda base_url, api_key: ["alpha-model"])
    prompter = FakePrompter([wz.MODEL_CUSTOM, "my-model"])
    chosen = wz._ask_model(prompter, FAKE_BASE, "test-key")
    assert chosen == "my-model"
    # 自定义文本提问带 deepseek-chat 默认值
    assert prompter.calls[1] == ("text", "模型名称：", "deepseek-chat", False)


def test_ask_model_fetch_failure_falls_back(monkeypatch, capsys):
    def boom(base_url, api_key):
        raise wz.LLMError("接口 500")

    monkeypatch.setattr("nnjwb.wizard.list_models", boom)
    prompter = FakePrompter(["gpt-4o-mini"])
    chosen = wz._ask_model(prompter, FAKE_BASE, "test-key")
    assert chosen == "gpt-4o-mini"
    out = capsys.readouterr().out
    assert "模型列表拉取失败: 接口 500" in out
    # 回退到内置列表
    select_call = prompter.calls[0]
    assert select_call[2] == [wz.MODEL_DEEPSEEK, wz.MODEL_GPT, wz.MODEL_CUSTOM]
    assert select_call[3] == wz.MODEL_DEEPSEEK


def test_ask_model_no_key_skips_fetch(monkeypatch):
    calls = []

    def spy(base_url, api_key):
        calls.append((base_url, api_key))
        return ["alpha-model"]

    monkeypatch.setattr("nnjwb.wizard.list_models", spy)
    prompter = FakePrompter(["deepseek-chat"])
    chosen = wz._ask_model(prompter, FAKE_BASE, "")
    assert chosen == "deepseek-chat"
    assert calls == []  # 无 key 时不调用 list_models
    # 直接走内置列表
    assert prompter.calls[0][2] == [wz.MODEL_DEEPSEEK, wz.MODEL_GPT, wz.MODEL_CUSTOM]


def test_build_flow_fetched_model_used(fixtures_dir, tmp_path, monkeypatch, capsys):
    def fake_chat(messages, **kwargs):
        return _fake_json()

    monkeypatch.setattr("nnjwb.wizard.chat", fake_chat)
    monkeypatch.setattr(
        "nnjwb.wizard.list_models",
        lambda base_url, api_key: ["alpha-model", "beta-model"],
    )
    prompter = FakePrompter(
        [
            MODE_BUILD,
            str(fixtures_dir / "corpus.jsonl"),
            "测试课程",
            FAKE_BASE,
            "test-key",
            "beta-model",  # 从拉取列表选择
            False,
            False,
            MODE_EXIT,
        ]
    )
    out_dir = tmp_path / "out"
    wz.run_wizard(prompter, out=out_dir)
    out = capsys.readouterr().out
    assert "已从接口拉取 2 个模型" in out
    assert f"已生成: {out_dir}/index.html" in out
    # 模型 select 的 choices 来自接口
    select_call = next(c for c in prompter.calls if c[0] == "select" and c[1] == "请选择模型：")
    assert select_call[2] == ["alpha-model", "beta-model", wz.MODEL_CUSTOM]


def test_build_flow_base_and_key_prompted_before_model(fixtures_dir, tmp_path, monkeypatch, capsys):
    def fake_chat(messages, **kwargs):
        return _fake_json()

    monkeypatch.setattr("nnjwb.wizard.chat", fake_chat)
    monkeypatch.setattr("nnjwb.wizard.list_models", lambda base_url, api_key: [])
    prompter = FakePrompter(
        [
            MODE_BUILD,
            str(fixtures_dir / "corpus.jsonl"),
            "测试课程",
            FAKE_BASE,
            "test-key",
            "deepseek-chat",
            False,
            False,
            MODE_EXIT,
        ]
    )
    wz.run_wizard(prompter, out=tmp_path / "out")
    msgs = _messages(prompter.calls)
    base_idx = msgs.index("Base URL：")
    key_idx = msgs.index("API Key（留空则使用环境变量）：")
    model_idx = msgs.index("请选择模型：")
    assert base_idx < key_idx < model_idx

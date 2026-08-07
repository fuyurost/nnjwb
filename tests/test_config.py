"""config.py：本机配置与学习区注册表的读写、损坏容错与 ACL best-effort。"""

import json
import os
import subprocess
from pathlib import Path

import pytest

from nnjwb import config


@pytest.fixture(autouse=True)
def _isolated_config_dir(tmp_path, monkeypatch):
    """每个测试使用独立的配置目录，绝不触碰真实 ~/.nnjwb。"""
    cfg_dir = tmp_path / "nnjwb-cfg"
    monkeypatch.setenv("NNJWB_CONFIG_DIR", str(cfg_dir))
    return cfg_dir


# ---------------------------------------------------------------- 目录与读写


def test_config_dir_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("NNJWB_CONFIG_DIR", str(tmp_path / "custom"))
    assert config.config_dir() == tmp_path / "custom"


def test_config_dir_default_home(tmp_path, monkeypatch):
    monkeypatch.delenv("NNJWB_CONFIG_DIR", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert config.config_dir() == tmp_path / ".nnjwb"


def test_config_path_joins_file():
    assert config.config_path() == config.config_dir() / config.CONFIG_FILE_NAME


def test_load_config_missing_returns_defaults(_isolated_config_dir):
    cfg = config.load_config()
    assert cfg == {"api_key": "", "zones": []}
    assert not config.config_path().exists()


def test_load_config_corrupt_returns_defaults(_isolated_config_dir):
    path = config.config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not valid json", encoding="utf-8")
    assert config.load_config() == {"api_key": "", "zones": []}
    path.write_text("[1, 2, 3]", encoding="utf-8")
    assert config.load_config() == {"api_key": "", "zones": []}


def test_save_config_writes_utf8_and_dir(_isolated_config_dir):
    config.save_config({"api_key": "sk-中文密钥", "zones": []})
    path = config.config_path()
    assert path.exists()
    raw = path.read_text(encoding="utf-8")
    assert "sk-中文密钥" in raw  # ensure_ascii=False：中文不被转义
    assert "\\u" not in raw
    assert config.load_config() == {"api_key": "sk-中文密钥", "zones": []}


def test_save_config_acl_best_effort(_isolated_config_dir, monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((list(cmd), kwargs))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(config.os, "name", "nt")
    monkeypatch.setattr(config.subprocess, "run", fake_run)
    config.save_config({"api_key": "k", "zones": []})
    assert config.config_path().exists()
    cmd, kwargs = calls[0]
    assert cmd[0] == "icacls"
    assert cmd[1] == str(config.config_path())
    assert "/inheritance:r" in cmd
    assert "/grant:r" in cmd
    assert kwargs["capture_output"] is True


def test_save_config_acl_failure_still_saves(_isolated_config_dir, monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("icacls 不存在")

    monkeypatch.setattr(config.os, "name", "nt")
    monkeypatch.setattr(config.subprocess, "run", boom)
    config.save_config({"api_key": "k", "zones": []})
    assert config.config_path().exists()
    assert config.load_config()["api_key"] == "k"


def test_save_config_skips_acl_off_windows(_isolated_config_dir, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("非 Windows 不应调用 icacls")

    # 模拟非 Windows：os.name 会被 pathlib 用于选择 Path 实现，
    # 因此同时把 config_path 固定下来，避免在此处构造 Path。
    target = _isolated_config_dir / "config.json"
    monkeypatch.setattr(config.os, "name", "posix")
    monkeypatch.setattr(config, "config_path", lambda: target)
    monkeypatch.setattr(config.subprocess, "run", boom)
    config.save_config({"api_key": "k", "zones": []})
    assert target.exists()


# ---------------------------------------------------------------- API Key


def test_get_api_key_default_empty(_isolated_config_dir):
    assert config.get_api_key() == ""


def test_set_and_get_api_key(_isolated_config_dir):
    config.set_api_key("sk-abc123")
    assert config.get_api_key() == "sk-abc123"
    assert config.load_config()["api_key"] == "sk-abc123"


def test_set_api_key_none_or_blank_clears(_isolated_config_dir):
    config.set_api_key("sk-abc123")
    config.set_api_key(None)
    assert config.get_api_key() == ""
    config.set_api_key("sk-abc123")
    config.set_api_key("")
    assert config.get_api_key() == ""


def test_clear_api_key(_isolated_config_dir):
    config.set_api_key("sk-abc123")
    config.clear_api_key()
    assert config.get_api_key() == ""
    assert config.load_config()["api_key"] == ""


# ---------------------------------------------------------------- 学习区


def _add_zone(out_dir: str, name="示例站", corpus="corpus.jsonl") -> dict:
    config.add_zone(name=name, title=name, out_dir=out_dir, corpus=corpus)
    return next(z for z in config.list_zones() if z["out_dir"] == out_dir)


def test_add_zone_creates_entry(_isolated_config_dir):
    zone = _add_zone("D:/out", corpus="D:/corpus.jsonl")
    assert zone["name"] == "示例站"
    assert zone["title"] == "示例站"
    assert zone["out_dir"] == "D:/out"
    assert zone["corpus"] == "D:/corpus.jsonl"
    assert zone["created_at"]
    assert zone["last_opened_at"]


def test_add_zone_upsert_by_out_dir(_isolated_config_dir):
    first = _add_zone("out-a")
    second = config.add_zone(name="新名字", title="新标题", out_dir="out-a", corpus="new.jsonl")
    zones = config.list_zones()
    assert len(zones) == 1
    z = zones[0]
    assert z["name"] == "新名字"
    assert z["corpus"] == "new.jsonl"
    assert z["created_at"] == first["created_at"]  # created_at 只记首次
    assert z["last_opened_at"] >= first["last_opened_at"]


def test_touch_zone_updates_last_opened_at(_isolated_config_dir):
    zone = _add_zone("out-a")
    config.touch_zone("out-a")
    assert config.list_zones()[0]["last_opened_at"] >= zone["last_opened_at"]


def test_touch_zone_unknown_ignored(_isolated_config_dir):
    config.touch_zone("never-registered")
    assert config.list_zones() == []


def test_remove_zone_by_out_dir(_isolated_config_dir):
    _add_zone("out-a")
    _add_zone("out-b", name="另一站")
    assert config.remove_zone("out-a") is True
    remaining = config.list_zones()
    assert [z["out_dir"] for z in remaining] == ["out-b"]


def test_remove_zone_by_name(_isolated_config_dir):
    _add_zone("out-a", name="同名")
    _add_zone("out-b", name="同名")
    assert config.remove_zone("同名") is True
    assert config.list_zones() == []


def test_remove_zone_unknown_returns_false(_isolated_config_dir):
    _add_zone("out-a")
    assert config.remove_zone("out-zzz") is False
    assert len(config.list_zones()) == 1


def test_remove_zone_never_deletes_files(_isolated_config_dir, tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "curriculum.json").write_text("{}", encoding="utf-8")
    config.add_zone(name="站", title="站", out_dir=str(out_dir), corpus="c.jsonl")
    config.remove_zone(str(out_dir))
    assert out_dir.exists()  # 只删注册，不删文件
    assert (out_dir / "curriculum.json").exists()


def test_list_zones_order(_isolated_config_dir):
    _add_zone("out-a", name="A")
    _add_zone("out-b", name="B")
    assert [z["name"] for z in config.list_zones()] == ["A", "B"]

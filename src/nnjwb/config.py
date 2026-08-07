"""本机配置与学习区注册表。

配置文件位于用户目录（默认 ``~/.nnjwb/config.json``，可用环境变量
``NNJWB_CONFIG_DIR`` 覆盖），只在本机使用，绝不进入仓库或被分发。
保存时尽力用 ``icacls`` 收紧 Windows ACL（仅当前用户可读写）；该步骤是
best-effort，失败不影响保存结果。

Schema::

    {
        "api_key": "",
        "zones": [
            {
                "name": str,          # 学习区名（通常为标题或输出目录名）
                "title": str,         # 课程标题
                "out_dir": str,       # 输出目录（唯一键，upsert 依据）
                "corpus": str,        # 语料路径
                "created_at": str,    # ISO 时间（首次注册）
                "last_opened_at": str # ISO 时间（最近一次打开/注册）
            }
        ]
    }
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

CONFIG_FILE_NAME = "config.json"


def config_dir() -> Path:
    """返回配置目录；``NNJWB_CONFIG_DIR`` 环境变量优先，否则为 ``~/.nnjwb``。"""
    override = os.environ.get("NNJWB_CONFIG_DIR")
    if override:
        return Path(override)
    return Path.home() / ".nnjwb"


def config_path() -> Path:
    """返回配置文件完整路径（``config_dir() / config.json``）。"""
    return config_dir() / CONFIG_FILE_NAME


def _now_iso() -> str:
    """生成 UTC ISO-8601 时间戳。"""
    return datetime.now(timezone.utc).isoformat()


def _normalize(data: object) -> dict:
    """把任意读取结果收敛为合法配置结构（缺字段补默认，坏类型丢弃）。"""
    if not isinstance(data, dict):
        return {"api_key": "", "zones": []}
    api_key = data.get("api_key", "")
    zones = data.get("zones", [])
    return {
        "api_key": api_key if isinstance(api_key, str) else "",
        "zones": [z for z in zones if isinstance(z, dict)],
    }


def load_config() -> dict:
    """读取本机配置；文件缺失或损坏时返回默认值（绝不抛异常）。"""
    try:
        raw = json.loads(config_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"api_key": "", "zones": []}
    return _normalize(raw)


def save_config(cfg: dict) -> None:
    """写回配置：自动创建目录，UTF-8 无转义输出，并尽力收紧 Windows ACL。

    ACL 收紧是 best-effort（``icacls /inheritance:r /grant:r``）：失败时配置
    仍然已保存，不会抛异常。配置文件位于用户目录而非仓库。
    """
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    if os.name != "nt":
        return
    user = os.environ.get("USERNAME", "")
    try:
        subprocess.run(
            ["icacls", str(path), "/inheritance:r", "/grant:r", f"{user}:F"],
            capture_output=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        pass


# ---------------------------------------------------------------- API Key


def get_api_key() -> str:
    """返回本机保存的 API Key；未保存时返回空字符串。"""
    return load_config().get("api_key", "")


def set_api_key(key: str | None) -> None:
    """保存 API Key 到本机；传入 ``None`` 或空字符串等价于清除。"""
    cfg = load_config()
    cfg["api_key"] = (key or "").strip()
    save_config(cfg)


def clear_api_key() -> None:
    """清空本机保存的 API Key。"""
    set_api_key(None)


# ---------------------------------------------------------------- 学习区


def list_zones() -> list[dict]:
    """返回已注册学习区列表（按注册顺序）；没有时返回空列表。"""
    return [z for z in load_config().get("zones", []) if isinstance(z, dict)]


def _find_zone_index(zones: list[dict], out_dir: str) -> int | None:
    """按 out_dir 查找学习区下标；未找到返回 None。"""
    for i, zone in enumerate(zones):
        if zone.get("out_dir") == out_dir:
            return i
    return None


def add_zone(name: str, title: str, out_dir: str, corpus: str) -> None:
    """注册学习区（按 ``out_dir`` 去重的 upsert）。

    首次注册记录 ``created_at``；已有注册只刷新 name/title/corpus 与
    ``last_opened_at``，保留原始 ``created_at``。
    """
    cfg = load_config()
    zones = cfg.setdefault("zones", [])
    now = _now_iso()
    idx = _find_zone_index(zones, out_dir)
    if idx is None:
        zones.append(
            {
                "name": name,
                "title": title,
                "out_dir": out_dir,
                "corpus": corpus,
                "created_at": now,
                "last_opened_at": now,
            }
        )
    else:
        zones[idx]["name"] = name
        zones[idx]["title"] = title
        zones[idx]["corpus"] = corpus
        zones[idx]["last_opened_at"] = now
    save_config(cfg)


def touch_zone(out_dir: str) -> None:
    """刷新学习区 ``last_opened_at``（未注册时忽略，不抛异常）。"""
    cfg = load_config()
    zones = cfg.get("zones", [])
    idx = _find_zone_index(zones, out_dir)
    if idx is None:
        return
    zones[idx]["last_opened_at"] = _now_iso()
    save_config(cfg)


def remove_zone(identifier: str) -> bool:
    """按 ``out_dir`` 或 ``name`` 删除学习区注册（只删注册，绝不删文件）。

    返回是否删除了任何条目；确认由调用方负责。
    """
    cfg = load_config()
    zones = cfg.get("zones", [])
    kept = [z for z in zones if z.get("out_dir") != identifier and z.get("name") != identifier]
    if len(kept) == len(zones):
        return False
    cfg["zones"] = kept
    save_config(cfg)
    return True

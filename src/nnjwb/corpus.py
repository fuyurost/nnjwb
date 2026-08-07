"""语料加载与归一化：corpus.jsonl / corpus.json / corpus.md → Unit 列表。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_FORMATS = ("corpus.jsonl", "corpus.json", "corpus.md")


class CorpusError(Exception):
    """语料加载失败。"""


@dataclass
class Unit:
    site: str = ""
    url: str = ""
    path: str = ""
    title: str = ""
    heading_path: list[str] = field(default_factory=list)
    markdown: str = ""


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


def parse_headings(markdown: str) -> list[str]:
    """按出现顺序收集 markdown 中的标题文本。"""
    return [m.group(2).strip() for m in _HEADING_RE.finditer(markdown)]


def slugify(title: str) -> str:
    """标题 → path；保留 CJK 字符，空则回退 "index"。"""
    slug = re.sub(r"[^\w\u4e00-\u9fff-]+", "-", title.lower()).strip("-")
    return slug or "index"


def load_corpus(corpus_arg: str | Path) -> list[Unit]:
    """从文件或目录加载语料，返回归一化后的 Unit 列表。"""
    path = Path(corpus_arg)
    if path.is_dir():
        by_name = {p.name.lower(): p for p in path.iterdir() if p.is_file()}
        for fname in SUPPORTED_FORMATS:
            if fname in by_name:
                path = by_name[fname]
                break
        else:
            raise CorpusError(f"目录中未找到语料文件（{', '.join(SUPPORTED_FORMATS)}）")
    if not path.exists():
        raise CorpusError(f"语料文件不存在: {path}")
    ext = path.suffix.lower()
    if ext == ".jsonl":
        units = _load_jsonl(path)
    elif ext == ".json":
        units = _load_json(path)
    elif ext == ".md":
        units = _load_md(path)
    elif _first_non_space_char(path) == "{":
        units = _load_json(path)
    else:
        raise CorpusError("不支持的语料格式，仅支持 .jsonl / .json / .md")
    if not units:
        raise CorpusError("语料为空")
    return units


def resolve_refs(refs: list[str], units: list[Unit]) -> tuple[list[Unit], list[str]]:
    """把 "path" 或 "path#标题" 引用解析为 Unit；无匹配的引用作为 dropped 返回。"""
    resolved: list[Unit] = []
    dropped: list[str] = []
    for ref in refs:
        path, _, heading = ref.partition("#")
        match = None
        for unit in units:
            if unit.path != path:
                continue
            if heading and heading.lower() not in {t.lower() for t in unit.heading_path}:
                continue
            match = unit
            break
        if match is None:
            dropped.append(ref)
        elif not any(match is u for u in resolved):
            resolved.append(match)
    return resolved, dropped


def _first_non_space_char(path: Path) -> str:
    with open(path, encoding="utf-8") as f:
        head = f.read(65536)
    for ch in head:
        if not ch.isspace():
            return ch
    return ""


def _load_jsonl(path: Path) -> list[Unit]:
    units: list[Unit] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CorpusError(f"{path.name} 第 {lineno} 行不是合法 JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise CorpusError(f"{path.name} 第 {lineno} 行不是 JSON 对象")
            hp = obj.get("heading_path")
            units.append(
                Unit(
                    site=obj.get("site", ""),
                    url=obj.get("url", ""),
                    path=obj.get("path", ""),
                    title=obj.get("title", ""),
                    heading_path=list(hp) if isinstance(hp, list) else [],
                    markdown=obj.get("text", ""),
                )
            )
    return units


def _load_json(path: Path) -> list[Unit]:
    try:
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
    except json.JSONDecodeError as exc:
        raise CorpusError(f"JSON 解析失败: {exc}") from exc
    if not isinstance(obj, dict) or "pages" not in obj:
        raise CorpusError("corpus.json 缺少 pages 键")
    pages = obj["pages"]
    if not isinstance(pages, list):
        raise CorpusError("corpus.json 的 pages 不是数组")
    units: list[Unit] = []
    for page in pages:
        if not isinstance(page, dict):
            continue
        markdown = page.get("markdown", "")
        units.append(
            Unit(
                site=obj.get("site", ""),
                url=page.get("url", ""),
                path=page.get("path", ""),
                title=page.get("title", ""),
                heading_path=parse_headings(markdown),
                markdown=markdown,
            )
        )
    return units


def _load_md(path: Path) -> list[Unit]:
    text = path.read_text(encoding="utf-8")
    pages = re.split(r"\n\n---\n\n", text)
    units: list[Unit] = []
    seen: set[str] = set()
    for raw in pages:
        raw = raw.strip()
        if not raw:
            continue
        lines = raw.split("\n")
        title = ""
        url = ""
        idx = 0
        if lines[0].startswith("# "):
            title = lines[0][2:].strip()
            idx = 1
            while idx < len(lines) and not lines[idx].strip():
                idx += 1
            if idx < len(lines) and lines[idx].startswith("来源: "):
                url = lines[idx][4:].strip()
                idx += 1
        markdown = "\n".join(lines[idx:]).strip()
        base = slugify(title)
        unit_path = base
        suffix = 2
        while unit_path in seen:
            unit_path = f"{base}-{suffix}"
            suffix += 1
        seen.add(unit_path)
        units.append(
            Unit(
                site="",
                url=url,
                path=unit_path,
                title=title,
                heading_path=parse_headings(markdown),
                markdown=markdown,
            )
        )
    return units

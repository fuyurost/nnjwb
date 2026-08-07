"""corpus.py：三格式加载、目录探测、坏输入、parse_headings、resolve_refs。"""

import pytest

from nnjwb.corpus import CorpusError, load_corpus, parse_headings, resolve_refs, slugify


def test_jsonl_loads_four_units(fixtures_dir):
    units = load_corpus(fixtures_dir / "corpus.jsonl")
    assert len(units) == 4
    u0 = units[0]
    assert u0.site == "示例Python站"
    assert u0.url == "https://example.org"
    assert u0.path == "basics"
    assert u0.title == "变量与赋值"
    assert u0.heading_path == ["变量与赋值"]
    assert "# 变量与赋值" in u0.markdown
    assert "count = 3" in u0.markdown
    assert units[1].heading_path == ["变量与赋值", "重新绑定"]
    assert units[2].path == "functions"
    assert units[2].heading_path == ["函数", "定义函数"]
    assert units[3].heading_path == ["函数", "默认参数"]
    assert "greet(\"小明\")" in units[3].markdown


def test_json_loads_two_units(fixtures_dir):
    units = load_corpus(fixtures_dir / "corpus.json")
    assert len(units) == 2
    u0, u1 = units
    assert u0.url == "https://example.org/basics"
    assert u0.path == "basics"
    assert u0.title == "变量与赋值"
    assert u0.heading_path == ["变量与赋值", "重新绑定"]
    assert u1.url == "https://example.org/functions"
    assert u1.path == "functions"
    assert u1.title == "函数"
    assert u1.heading_path == ["函数", "定义函数", "默认参数"]


def test_md_loads_two_units(fixtures_dir):
    units = load_corpus(fixtures_dir / "corpus.md")
    assert len(units) == 2
    u0, u1 = units
    assert u0.title == "变量与赋值"
    assert u0.url == "https://example.org/basics"
    assert u0.path == slugify("变量与赋值")
    assert u0.heading_path == ["重新绑定"]
    assert "count = 3" in u0.markdown
    assert u1.title == "函数"
    assert u1.url == "https://example.org/functions"
    assert u1.path == slugify("函数")
    assert u1.heading_path == ["定义函数", "默认参数"]


def test_dir_autodetect_prefers_jsonl(tmp_path, fixtures_dir):
    for name in ("corpus.jsonl", "corpus.md"):
        (tmp_path / name).write_text(
            (fixtures_dir / name).read_text(encoding="utf-8"), encoding="utf-8"
        )
    units = load_corpus(tmp_path)
    assert len(units) == 4


def test_dir_autodetect_md(tmp_path, fixtures_dir):
    (tmp_path / "corpus.md").write_text(
        (fixtures_dir / "corpus.md").read_text(encoding="utf-8"), encoding="utf-8"
    )
    units = load_corpus(tmp_path)
    assert len(units) == 2


def test_dir_without_corpus_raises(tmp_path):
    (tmp_path / "other.txt").write_text("x", encoding="utf-8")
    with pytest.raises(CorpusError, match="未找到语料文件"):
        load_corpus(tmp_path)


def test_missing_file_raises(tmp_path):
    with pytest.raises(CorpusError, match="不存在"):
        load_corpus(tmp_path / "nope.jsonl")


def test_unknown_extension_raises(tmp_path):
    p = tmp_path / "corpus.xyz"
    p.write_text("hello world", encoding="utf-8")
    with pytest.raises(CorpusError, match="不支持的语料格式"):
        load_corpus(p)


def test_unknown_extension_sniffs_json(tmp_path, fixtures_dir):
    p = tmp_path / "corpus.xyz"
    p.write_text(
        (fixtures_dir / "corpus.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    units = load_corpus(p)
    assert len(units) == 2


def test_empty_corpus_raises(tmp_path):
    p = tmp_path / "empty.jsonl"
    p.write_text("", encoding="utf-8")
    with pytest.raises(CorpusError, match="语料为空"):
        load_corpus(p)


def test_parse_headings():
    md = "# 标题一\n\n正文\n## 标题二\n### 标题三\n\n#### 标题四"
    assert parse_headings(md) == ["标题一", "标题二", "标题三", "标题四"]
    assert parse_headings("无标题的正文") == []


def test_slugify():
    assert slugify("变量与赋值") == "变量与赋值"
    assert slugify("Hello World!") == "hello-world"
    assert slugify("") == "index"


def test_resolve_refs(fixtures_dir):
    units = load_corpus(fixtures_dir / "corpus.jsonl")

    resolved, dropped = resolve_refs(["basics"], units)
    assert [u.path for u in resolved] == ["basics"]
    assert dropped == []

    resolved, dropped = resolve_refs(["functions#函数"], units)
    assert [u.path for u in resolved] == ["functions"]
    assert dropped == []

    resolved, dropped = resolve_refs(["nope"], units)
    assert resolved == []
    assert dropped == ["nope"]

    resolved, dropped = resolve_refs(["basics", "functions#函数", "nope"], units)
    assert [u.path for u in resolved] == ["basics", "functions"]
    assert dropped == ["nope"]

    # 同一 path 的第二个单元（heading 不匹配）不作为命中。
    resolved, dropped = resolve_refs(["basics#不存在的标题"], units)
    assert resolved == []
    assert dropped == ["basics#不存在的标题"]

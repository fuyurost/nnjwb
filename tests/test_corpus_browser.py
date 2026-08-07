"""语料库浏览：/api/units 分页与关键词检索、/api/unit 全文、--embed-corpus 嵌入。"""

import copy
import json
import threading
import urllib.error
import urllib.parse
import urllib.request

import pytest
from typer.testing import CliRunner

from fake_llm_server import FAKE_CURRICULUM
from nnjwb.cli import app
from nnjwb.corpus import Unit, load_corpus
from nnjwb.curriculum import validate_curriculum
from nnjwb.server import ServerContext, create_server, score_units
from nnjwb.template import render

runner = CliRunner()


@pytest.fixture(autouse=True)
def _isolated_config_dir(tmp_path, monkeypatch):
    """隔离本机配置，避免 build 注册学习区写入真实 ~/.nnjwb。"""
    monkeypatch.setenv("NNJWB_CONFIG_DIR", str(tmp_path / "nnjwb-cfg"))


def fake_chat(messages):
    return "你好，有什么问题？"


@pytest.fixture
def server_env(fixtures_dir, tmp_path):
    units = load_corpus(fixtures_dir / "corpus.jsonl")
    curriculum, errors = validate_curriculum(json.loads(json.dumps(FAKE_CURRICULUM)))
    assert errors == []
    render(curriculum, tmp_path)
    ctx = ServerContext(curriculum=curriculum, units=units, chat_fn=fake_chat)
    server = create_server("127.0.0.1", 0, tmp_path, ctx)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    yield server, base
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _get(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


# ---------------------------------------------------------------- /api/units


def test_units_no_query_pagination(server_env, fixtures_dir):
    _, base = server_env
    units = load_corpus(fixtures_dir / "corpus.jsonl")
    total = len(units)  # 4 个单元
    status, data = _get(f"{base}/api/units?page=1&per_page=2")
    assert status == 200
    assert data["total"] == total
    assert data["page"] == 1
    assert data["per_page"] == 2
    assert [u["path"] for u in data["units"]] == ["basics", "basics"]  # 按 path 排序
    status, data = _get(f"{base}/api/units?page=2&per_page=2")
    assert [u["path"] for u in data["units"]] == ["functions", "functions"]
    # 默认参数：第一页全量
    status, data = _get(f"{base}/api/units")
    assert data["total"] == total
    assert data["page"] == 1
    assert data["per_page"] == 20
    assert len(data["units"]) == total
    first = data["units"][0]
    assert set(first) == {"path", "title", "heading_path", "url", "snippet"}
    assert first["snippet"]  # 无命中词时 snippet 取正文开头
    # 越界页码返回空列表而非报错
    status, data = _get(f"{base}/api/units?page=99")
    assert status == 200
    assert data["units"] == []


def test_units_per_page_capped(server_env):
    _, base = server_env
    status, data = _get(f"{base}/api/units?per_page=999")
    assert status == 200
    assert data["per_page"] == 100
    status, data = _get(f"{base}/api/units?page=0&per_page=0")
    assert data["page"] == 1
    assert data["per_page"] == 1
    assert len(data["units"]) == 1


def test_units_bad_params_fall_back(server_env):
    _, base = server_env
    status, data = _get(f"{base}/api/units?page=abc&per_page=xyz")
    assert status == 200
    assert data["page"] == 1
    assert data["per_page"] == 20


def test_units_search_cjk_ranks_basics(server_env):
    """q=变量：只有 basics 单元含该词 → basics 排在前面，functions 不出现。"""
    _, base = server_env
    status, data = _get(f"{base}/api/units?q=" + urllib.parse.quote("变量"))
    assert status == 200
    assert data["total"] == 1
    assert [u["path"] for u in data["units"]] == ["basics"]
    assert all("变量" in u["snippet"] for u in data["units"])


def test_units_search_orders_basics_before_functions(server_env):
    """q=print：三个单元同分 → 按 path 升序 basics 在前。"""
    _, base = server_env
    status, data = _get(f"{base}/api/units?q=" + urllib.parse.quote("print"))
    assert status == 200
    paths = [u["path"] for u in data["units"]]
    assert paths == ["basics", "basics", "functions"]
    assert all("print" in u["snippet"] for u in data["units"])


def test_units_search_no_match(server_env):
    _, base = server_env
    status, data = _get(f"{base}/api/units?q=" + urllib.parse.quote("zzzzqqqq"))
    assert status == 200
    assert data["total"] == 0
    assert data["units"] == []


def test_score_units_orders_by_hits_then_path():
    units = [
        Unit(path="b", markdown="变量 变量 变量"),
        Unit(path="a", markdown="变量"),
        Unit(path="c", markdown="其他内容"),
    ]
    scored = score_units("变量", units)
    assert [(u.path, s) for u, s in scored] == [("b", 3), ("a", 1)]


# ---------------------------------------------------------------- /api/unit


def test_unit_full_markdown(server_env, fixtures_dir):
    _, base = server_env
    units = load_corpus(fixtures_dir / "corpus.jsonl")
    expected = next(u for u in units if u.path == "functions")
    status, data = _get(f"{base}/api/unit?path=functions")
    assert status == 200
    assert data["path"] == "functions"
    assert data["title"] == "函数"
    assert data["url"] == "https://example.org"
    assert data["heading_path"] == expected.heading_path
    assert data["markdown"] == expected.markdown  # 全文，无截断
    assert "定义函数" in data["markdown"]


def test_unit_path_percent_decoded(server_env):
    _, base = server_env
    status, data = _get(f"{base}/api/unit?path=funct%69ons")
    assert status == 200
    assert data["path"] == "functions"


def test_unit_unknown_path_404(server_env):
    _, base = server_env
    status, data = _get(f"{base}/api/unit?path=no-such-unit")
    assert status == 404
    assert "未找到" in data["error"]


def test_unit_missing_path_400(server_env):
    _, base = server_env
    status, data = _get(f"{base}/api/unit")
    assert status == 400
    assert "path" in data["error"]


# ---------------------------------------------------------------- 嵌入（模板 + CLI）


def _extract_embedded_json(html):
    marker = '<script id="curriculum" type="application/json">'
    start = html.index(marker) + len(marker)
    end = html.index("</script>", start)
    return json.loads(html[start:end])


def test_render_with_units_embeds_them(tmp_path, fixtures_dir):
    units = load_corpus(fixtures_dir / "corpus.jsonl")
    data = copy.deepcopy(FAKE_CURRICULUM)
    data["units"] = [
        {
            "path": u.path,
            "title": u.title,
            "url": u.url,
            "heading_path": u.heading_path,
            "markdown": u.markdown,
        }
        for u in units
    ]
    render(data, tmp_path)
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    embedded = _extract_embedded_json(html)
    assert len(embedded["units"]) == 4
    assert embedded["units"][0]["path"] == "basics"
    assert "变量" in embedded["units"][0]["markdown"]
    saved = json.loads((tmp_path / "curriculum.json").read_text(encoding="utf-8"))
    assert saved["units"] == data["units"]


def test_build_embed_corpus(fixtures_dir, tmp_path, monkeypatch):
    def fake_chat(messages, **kwargs):
        return json.dumps(FAKE_CURRICULUM, ensure_ascii=False)

    monkeypatch.setattr("nnjwb.cli.chat", fake_chat)
    out_dir = tmp_path / "out"
    result = runner.invoke(
        app,
        ["build", str(fixtures_dir / "corpus.jsonl"), "--out", str(out_dir), "--embed-corpus"],
    )
    streams = (result.stdout or "") + (result.stderr or "")
    assert result.exit_code == 0, streams
    assert "已嵌入语料 4 单元（约 0.0 MB）" in streams
    saved = json.loads((out_dir / "curriculum.json").read_text(encoding="utf-8"))
    assert len(saved["units"]) == 4
    assert all(
        {"path", "title", "url", "heading_path", "markdown"} <= set(u) for u in saved["units"]
    )
    html = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "语料库" in html


def test_build_without_embed_has_no_units(fixtures_dir, tmp_path, monkeypatch):
    def fake_chat(messages, **kwargs):
        return json.dumps(FAKE_CURRICULUM, ensure_ascii=False)

    monkeypatch.setattr("nnjwb.cli.chat", fake_chat)
    out_dir = tmp_path / "out"
    result = runner.invoke(app, ["build", str(fixtures_dir / "corpus.jsonl"), "--out", str(out_dir)])
    assert result.exit_code == 0, (result.stdout or "") + (result.stderr or "")
    saved = json.loads((out_dir / "curriculum.json").read_text(encoding="utf-8"))
    assert "units" not in saved
    assert "已嵌入语料" not in (result.stdout or "")

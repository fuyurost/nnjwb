"""template.py：渲染产物、JSON 内联块与 </ 转义。"""

import copy
import json

from fake_llm_server import FAKE_CURRICULUM
from nnjwb.template import render

SCRIPT_TAG = '<script id="curriculum" type="application/json">'


def sample_curriculum():
    data = copy.deepcopy(FAKE_CURRICULUM)
    data["lessons"][0]["steps"][0]["markdown"] = "包含 </div> 与 </script> 的内容需要转义"
    return data


def _extract_block(html):
    start = html.index(SCRIPT_TAG) + len(SCRIPT_TAG)
    end = html.index("</script>", start)
    return html[start:end]


def test_render_creates_files(tmp_path):
    out = render(sample_curriculum(), tmp_path)
    assert out == tmp_path / "index.html"
    assert (tmp_path / "index.html").exists()
    assert (tmp_path / "curriculum.json").exists()


def test_html_contains_script_and_charset(tmp_path):
    render(sample_curriculum(), tmp_path)
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert SCRIPT_TAG in html
    assert '<meta charset="utf-8">' in html


def test_embedded_json_roundtrip(tmp_path):
    data = sample_curriculum()
    render(data, tmp_path)
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert json.loads(_extract_block(html)) == data
    saved = json.loads((tmp_path / "curriculum.json").read_text(encoding="utf-8"))
    assert saved == data


def test_embedded_json_escapes_close_tags(tmp_path):
    data = sample_curriculum()
    render(data, tmp_path)
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    block = _extract_block(html)
    assert "</" not in block
    assert "<\\/div>" in block


def test_render_with_embedded_units_keeps_them(tmp_path):
    """--embed-corpus 的产物：units 随 curriculum JSON 原样内联进 HTML。"""
    data = sample_curriculum()
    data["units"] = [
        {
            "path": "basics",
            "title": "变量与赋值",
            "url": "https://example.org/basics",
            "heading_path": ["变量与赋值"],
            "markdown": "## 重新绑定\n\n重新赋值只是让名字指向新对象：",
        }
    ]
    render(data, tmp_path)
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    embedded = json.loads(_extract_block(html))
    assert embedded["units"] == data["units"]
    saved = json.loads((tmp_path / "curriculum.json").read_text(encoding="utf-8"))
    assert saved["units"] == data["units"]

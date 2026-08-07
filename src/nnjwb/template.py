"""把 curriculum 渲染为自包含静态 HTML（template.html + vendor 资源内联）。"""

from __future__ import annotations

import json
import string
from pathlib import Path

PKG_DIR = Path(__file__).parent


def render(curriculum: dict, out_dir: Path) -> Path:
    """渲染 out_dir/index.html 与 out_dir/curriculum.json，返回 index.html 路径。"""
    pkg = PKG_DIR
    template = (pkg / "template.html").read_text(encoding="utf-8")
    vendor = pkg / "vendor"
    marked_js = (vendor / "marked.min.js").read_text(encoding="utf-8")
    highlight_js = (vendor / "highlight.min.js").read_text(encoding="utf-8")
    highlight_css = (vendor / "github-dark.min.css").read_text(encoding="utf-8")

    curriculum_json = (
        json.dumps(curriculum, ensure_ascii=False)
        .replace("</", "<\\/")
        .replace("<!--", "<\\!--")
    )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    html = string.Template(template).substitute(
        TITLE=curriculum.get("title", ""),
        SUBTITLE=curriculum.get("subtitle", ""),
        TECH=curriculum.get("tech", ""),
        CURRICULUM_JSON=curriculum_json,
        MARKED_JS=marked_js,
        HIGHLIGHT_JS=highlight_js,
        HIGHLIGHT_CSS=highlight_css,
    )
    index_path = out / "index.html"
    index_path.write_text(html, encoding="utf-8")
    (out / "curriculum.json").write_text(
        json.dumps(curriculum, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    return index_path

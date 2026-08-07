"""全覆盖分批生成：partition_units / build_batch_excerpts / 费用预估 /
generate_curriculum_coverage / 原文引用真实性校验（verify_quotes / verify_source_annotations）。"""

import copy
import json

import pytest

from fake_llm_server import FAKE_CURRICULUM
from nnjwb.corpus import Unit, load_corpus
from nnjwb.curriculum import (
    CurriculumError,
    approx_tokens,
    build_batch_excerpts,
    estimate_coverage_tokens,
    generate_curriculum_coverage,
    partition_units,
    verify_quotes,
    verify_source_annotations,
)


def make_unit(path, markdown, heading="标题"):
    return Unit(
        site="示例站",
        url="https://example.org",
        path=path,
        title=heading,
        heading_path=[heading],
        markdown=markdown,
    )


def batch_curriculum(k):
    """第 k 批的合法课程 JSON（id/title 带批号，避免跨批去重）。"""
    c = copy.deepcopy(FAKE_CURRICULUM)
    for lesson in c["lessons"]:
        lesson["id"] = f"b{k}-{lesson['id']}"
        lesson["title"] = f"第{k}批-{lesson['title']}"
    return json.dumps(c, ensure_ascii=False)


# ---------------------------------------------------------------- partition_units


def test_partition_covers_every_unit_exactly_once():
    units = [make_unit(f"p{i}", "x" * 4000) for i in range(10)]
    batches = partition_units(units, max_tokens=2000)
    assert [u for b in batches for u in b] == units


def test_partition_respects_budget():
    units = [make_unit(f"p{i}", "x" * 4000) for i in range(12)]
    batches = partition_units(units, max_tokens=2000)
    assert len(batches) > 1
    start = 0
    for batch in batches:
        total = approx_tokens(build_batch_excerpts(batch, start, max_tokens=2000))
        assert total <= 2000
        start += len(batch)


def test_partition_cap_respects_per_unit_max_chars():
    # 大预算 + 小 per_unit_max_chars → 摘录不超过 per_unit_max_chars
    units = [make_unit(f"p{i}", "x" * 9000) for i in range(3)]
    batches = partition_units(units, max_tokens=100000, per_unit_max_chars=2000)
    assert len(batches) == 1
    excerpts = build_batch_excerpts(batches[0], 0, max_tokens=100000, per_unit_max_chars=2000)
    assert "x" * 2000 in excerpts
    assert "x" * 2001 not in excerpts


def test_partition_cap_formula_first_unit():
    # max_tokens=800 → 批内第 1 个单元的 cap = min(4000, max(600, 800//1)) = 800
    u = make_unit("p0", "x" * 5000)
    excerpts = build_batch_excerpts([u], 0, max_tokens=800)
    assert "x" * 800 in excerpts
    assert "x" * 801 not in excerpts


def test_partition_empty_units():
    assert partition_units([], max_tokens=50000) == []


# ---------------------------------------------------------------- estimate_coverage_tokens


OPTS = {"title": "全覆盖课程", "max_context_tokens": 10, "lessons_max": 30, "exercises_per_lesson": 4}


def test_estimate_coverage_tokens_formula(fixtures_dir):
    units = load_corpus(fixtures_dir / "corpus.jsonl")
    est_in, est_out = estimate_coverage_tokens(units, OPTS)
    assert est_in > 0
    # 4 个小单元，max_context_tokens=10 → 每单元单独一批
    assert est_out == 30 * 4 * 2500


# ---------------------------------------------------------------- generate_curriculum_coverage


def test_coverage_generates_all_batches_and_stats(fixtures_dir):
    units = load_corpus(fixtures_dir / "corpus.jsonl")
    calls = []

    def chat(msgs):
        calls.append(msgs)
        return batch_curriculum(len(calls))

    curriculum, dropped, stats = generate_curriculum_coverage(units, OPTS, chat)
    assert stats["batches"] == 4
    assert stats["units_covered"] == 4
    assert stats["lessons_total"] == 8
    assert stats["invalid_annotations"] == 0
    assert len(calls) == 4
    # 每批 user prompt 都带批号标记
    assert "本次为分批生成第 1/4 批" in calls[0][1]["content"]
    assert "本次为分批生成第 4/4 批" in calls[3][1]["content"]
    # 各批课程按序拼接
    ids = [l["id"] for l in curriculum["lessons"]]
    assert ids == [
        "b1-variables", "b1-functions",
        "b2-variables", "b2-functions",
        "b3-variables", "b3-functions",
        "b4-variables", "b4-functions",
    ]
    assert dropped == 0


def test_coverage_dedupes_duplicate_batches(fixtures_dir, capsys):
    units = load_corpus(fixtures_dir / "corpus.jsonl")
    payload = json.dumps(FAKE_CURRICULUM, ensure_ascii=False)

    def chat(msgs):
        return payload

    curriculum, _dropped, stats = generate_curriculum_coverage(units, OPTS, chat)
    # 每批返回相同 id/title → 只保留第一批的 2 课
    assert stats["batches"] == 4
    assert stats["lessons_total"] == 2
    assert [l["id"] for l in curriculum["lessons"]] == ["variables", "functions"]
    assert "去重" in capsys.readouterr().err


def test_coverage_resolves_refs_against_all_units(fixtures_dir):
    units = load_corpus(fixtures_dir / "corpus.jsonl")
    # functions 单元不在第 1 批，但引用必须能解析（针对全部单元）
    def chat(msgs):
        c = copy.deepcopy(FAKE_CURRICULUM)
        for lesson in c["lessons"]:
            lesson["corpus_refs"] = ["functions"]
        return json.dumps(c, ensure_ascii=False)

    curriculum, dropped, _stats = generate_curriculum_coverage(units, OPTS, chat)
    assert dropped == 0
    for lesson in curriculum["lessons"]:
        assert any(r["path"] == "functions" for r in lesson["references"])


def test_coverage_batch_fails_twice_raises(fixtures_dir):
    units = load_corpus(fixtures_dir / "corpus.jsonl")
    calls = []

    def bad_chat(msgs):
        calls.append(msgs)
        return "not json at all"

    with pytest.raises(CurriculumError) as excinfo:
        generate_curriculum_coverage(units, OPTS, bad_chat)
    assert len(calls) == 2  # 只重试第 1 批两次
    assert "第 1/4 批" in str(excinfo.value)


# ---------------------------------------------------------------- verify_source_annotations / verify_quotes


SOURCE_UNIT = make_unit(
    "doc/intro",
    "变量是给对象起的名字。\n\n`=` 把右边的对象绑定到左边的名字。",
)


def annotated_lesson(annotations):
    return {"steps": [{"kind": "exercise", "type": "open", "source_annotations": annotations}]}


def test_verify_quotes_keeps_valid_annotation():
    anns = [{"quote": "变量是给对象起的名字。", "explanation": "解" * 100, "doc_ref": "doc/intro"}]
    lesson = annotated_lesson(anns)
    assert verify_source_annotations(lesson, [SOURCE_UNIT]) == 0
    assert lesson["steps"][0]["source_annotations"] == anns


def test_verify_quotes_drops_quote_not_in_unit():
    anns = [{"quote": "这句不在原文里。", "explanation": "解" * 100, "doc_ref": "doc/intro"}]
    lesson = annotated_lesson(anns)
    assert verify_source_annotations(lesson, [SOURCE_UNIT]) == 1
    assert "source_annotations" not in lesson["steps"][0]


def test_verify_quotes_drops_unresolvable_doc_ref():
    anns = [{"quote": "变量是给对象起的名字。", "explanation": "解" * 100, "doc_ref": "nope/missing"}]
    lesson = annotated_lesson(anns)
    assert verify_source_annotations(lesson, [SOURCE_UNIT]) == 1
    assert "source_annotations" not in lesson["steps"][0]


def test_verify_quotes_drops_missing_doc_ref():
    anns = [{"quote": "变量是给对象起的名字。", "explanation": "解" * 100}]
    lesson = annotated_lesson(anns)
    assert verify_source_annotations(lesson, [SOURCE_UNIT]) == 1


def test_verify_quotes_whitespace_insensitive_match():
    anns = [{"quote": "变量是给对象起的名字。\n\n`=` 把右边", "explanation": "解" * 100, "doc_ref": "doc/intro"}]
    lesson = annotated_lesson(anns)
    assert verify_source_annotations(lesson, [SOURCE_UNIT]) == 0  # 折叠空白后命中原文


def test_verify_quotes_keeps_valid_among_invalid():
    anns = [
        {"quote": "变量是给对象起的名字。", "explanation": "解" * 100, "doc_ref": "doc/intro"},
        {"quote": "坏引用", "explanation": "解" * 100, "doc_ref": "doc/intro"},
    ]
    lesson = annotated_lesson(anns)
    assert verify_source_annotations(lesson, [SOURCE_UNIT]) == 1
    assert len(lesson["steps"][0]["source_annotations"]) == 1
    assert lesson["steps"][0]["source_annotations"][0]["quote"] == "变量是给对象起的名字。"


def test_verify_quotes_review_doc_ref_only():
    # 审查批注只有 doc_ref（schema 允许 null）：可解析保留、不可解析移除、null 保留
    anns = [
        {"line": 1, "type": "explain", "title": "t", "text": "x", "concrete_explanation": "c", "doc_ref": "doc/intro"},
        {"line": 2, "type": "error", "title": "t", "text": "y", "concrete_explanation": "c", "doc_ref": "ghost/path"},
        {"line": 3, "type": "error", "title": "t", "text": "z", "concrete_explanation": "c", "doc_ref": None},
    ]
    assert verify_quotes(anns, [SOURCE_UNIT]) == 1
    assert [a["doc_ref"] for a in anns] == ["doc/intro", None]

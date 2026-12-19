"""Offline checks for the optional CPU reranker and source expansion."""
from types import SimpleNamespace

import pytest

from scripts.benchmark_context import evaluate, model_files, rare_matches, widen
from scripts.retrieval_scores import union
from scripts.retrieval_variants import Span


def test_model_files(tmp_path):
    """In a corrupted tokenizer. Reject it before opening the model."""
    (tmp_path / "tokenizer.json").write_text("{}")
    with pytest.raises(ValueError, match="tokenizer"):
        model_files(tmp_path)


def test_rare_matches():
    """In repeated Unicode terms. Keep character coordinates and clip at file boundaries."""
    sources = {"a": "Élan " + "x " * 600 + "élan", "b": "unique"}
    assert rare_matches("ÉLAN unique x", sources) == [Span("a", 0, 404), Span("a", 805, 1209)]
    assert not rare_matches("unique x", sources)
    assert widen([Span("b", 1, 2)], sources, 128) == [Span("b", 0, 6)]


def test_context_replay():
    """In a mocked rerank. Enforce containment, all ceilings, baseline retention and label isolation."""
    sources = {"a": "écho here. " * 250, "b": "beyond. " * 500}
    row = dict(file="a", start=400, end=2000)
    snapshot = dict(question="écho here and beyond there", ranked=[row])
    ranker = SimpleNamespace(rank=lambda q, rows, src: (rows[::-1], 0))
    trace = evaluate(snapshot, sources, [[Span("b", 0, 5)]], "x", None, ranker=ranker)
    empty = evaluate(snapshot, sources, [], "x", None, ranker=ranker)
    pools = {t["method"]: t["spans"] for t in trace["trials"]}
    assert len(pools) == len(trace["trials"])
    assert pools == {t["method"]: t["spans"] for t in empty["trials"]}
    assert pools["retrieved"] == [Span("a", 400, 2000)]
    assert any(r.file == "b" for r in pools["combined"])
    for trial in trace["trials"]:
        if trial["stage"] != "budget":
            continue
        name, rows, metrics = trial["method"], trial["spans"], trial["metrics"]
        bounds = pools["retrieved" if name.startswith(("locked-mini", "frozen-mini")) else "combined"]
        assert union(rows + bounds) == bounds
        assert metrics["duplicate_bytes"] == 0
        assert metrics["bytes"] <= int(name.rsplit("-", 1)[1])
        assert metrics["items"] <= 16
        if name.startswith("locked-"):
            assert union(rows + pools["baseline"]) == union(rows)


def test_margins():
    """In a distant lexical hit. Free selections can replace the baseline, locked pools retain it."""
    from scripts.benchmark_margins import margin_trials

    sources = {"a": "é" * 1300, "b": "x" * 4000}
    passages = [Span("a", 0, 1300)]
    ranks = dict(wide=[Span("b", 1000, 2000)], openings=[], rare=[])
    trials = margin_trials("x", passages, sources, ranks)
    pools = {name: rows for _, name, rows in trials}
    assert pools["free-192-2600"] == [Span("b", 808, 2192)]
    assert pools["locked-192-2600"] == passages
    assert pools["locked-192-3900"] == passages + ranks["wide"]
    assert pools["compact-384"] == passages


def test_incomplete_rankings(tmp_path):
    """In a matching but interrupted parent. Reject partial results without creating checkpoints."""
    import hashlib
    import sqlite3
    from contextlib import closing

    from scripts.benchmark_margins import attach_rankings
    from scripts.benchmark_retrieval import checkpoint, encode

    config = dict(ranker={})
    raw = encode(config)
    root = tmp_path / hashlib.sha256(raw.encode()).hexdigest()[:20]
    root.mkdir()
    (root / "manifest.json").write_text(raw)
    with closing(sqlite3.connect(root / "results.sqlite3")) as db:
        checkpoint(db, config)
    with pytest.raises(ValueError, match="Incomplete"):
        attach_rankings(root, {}, {"missing": {}})


def test_passage_support():
    """In touching boundaries and repeated offsets. Count only overlaps in the correct file."""
    from scripts.benchmark_margins import passage_support

    ranked = [Span("b", 0, 9), Span("a", 2, 8), Span("a", 9, 11), Span("a", 0, 5)]
    assert passage_support(Span("a", 4, 9), ranked) == 0.75

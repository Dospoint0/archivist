"""Offline checks for candidate experiments and restart behavior.

Index: test_partial, test_key, test_packing, test_comparison, test_rerank, test_resume.
"""
import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from scripts import benchmark_retrieval as runner
from scripts import retrieval_jina
from scripts.retrieval_scores import answer_key, measure, summarize
from scripts.retrieval_variants import Span, pack, trials


def test_partial():
    """In split and alternative citations. Expect fractional credit without duplicated votes."""
    sources = {"a": "abcdefgh", "b": "xyz"}
    a, b = Span("a", 0, 4), Span("b", 0, 3)
    facts = [[a, b], [Span("a", 4, 8)]]
    half = measure([a, a, b], facts, sources)
    assert half["score"] == 0.5 and half["duplicate_bytes"] == 4
    assert measure([], facts, sources)["score"] == 0
    assert measure([a, Span("a", 4, 6), Span("a", 6, 8)], facts, sources)["score"] == 1
    negative = measure([b], [], sources)
    assert negative["score"] is None
    rows = [half, negative, measure([a], [[a]], sources)]
    result = next(r for r in summarize(("d85", "pool", "test", m) for m in rows) if r["group"] == "all")
    assert result["macro"] == 0.75 and result["weighted"] == 2 / 3
    assert result["negative_nonempty"] == 1


def test_key():
    """In pinned reference. Expect exact offsets or a hard error when ambiguous."""
    labels = [dict(id="q", answers=[dict(sources=[dict(file="a", quote="abc")])])]
    assert answer_key(labels, {"a": " abc"}) == {"q": [[Span("a", 1, 4)]]}
    with pytest.raises(ValueError):
        answer_key(labels, {"a": "abcabc"})


def test_packing():
    """In overlapping multibyte spans. Expect bounded unions and exact deduplication."""
    sources = {"a": "éabcde"}
    a, b, c = Span("a", 0, 2), Span("a", 3, 6), Span("a", 1, 5)
    assert pack([a, b, c], sources, "merge", 2, 7) == [Span("a", 0, 6)]
    assert pack([a, b, c], sources, "merge", 2, 6) == [a, b]
    assert pack([a, a, c], sources, "keep") == [a, c]
    assert pack([a, c], sources, "skip") == [a]


def test_comparison():
    """In late evidence omitted by original cap. Expect lexical recovery and stable method names."""
    text = "Early. " * 70 + "Needle."
    rows = [dict(file="a", start=i, end=i + 6) for i in range(0, 490, 7)]
    rows.append(dict(file="a", start=490, end=497))
    frozen = dict(question="needle", ranked=[dict(file="a", start=0, end=len(text))],
                  windows=rows[:64], unscored=rows[64:], pool=[])
    outputs = list(trials(frozen, {"a": text}))
    methods = {name: items for _, name, items in outputs}
    assert len(methods) == len(outputs)
    assert methods["bm25-merge"][0] == Span("a", 490, 497)
    assert methods["original-jina"] == []


def test_rerank(monkeypatch):
    """In cached and duplicate texts. Only unseen unique pairs should reach the GPU."""
    frozen = dict(question="x", windows=[dict(file="a", start=0, end=1, score=1)],
                  unscored=[dict(file="a", start=i, end=i + 1) for i in (1, 2, 3)])
    calls = []
    ranker = SimpleNamespace(score=lambda q, texts: calls.extend(texts) or [2])
    monkeypatch.setattr(retrieval_jina.gpu, "guard", lambda sampler: None)
    scores, count = retrieval_jina.rerank(frozen, {"a": "aabb"}, ranker, SimpleNamespace(observe=lambda *a: None))
    assert calls == ["b"] and count == 1 and list(scores.values()) == [1, 1, 2, 2]


def test_resume(tmp_path, monkeypatch):
    """In interrupted workload. Committed questions survive and restart cannot mix configurations."""
    monkeypatch.setattr(runner.bench, "FIXTURE", tmp_path)
    (tmp_path / "questions.jsonl").write_text('{"id":"a","answers":[]}\n{"id":"b","answers":[]}\n')
    data = SimpleNamespace(questions=["a", "b"], sources={})
    inputs = {"a": dict(question="A", ranked=[], windows=[], unscored=[], pool=[]), "b": {}}
    args = tmp_path, {}, {"d85": data}, inputs, None, None
    with pytest.raises(KeyError):
        runner.run(*args)
    assert json.loads((tmp_path / "status.json").read_text())["completed"] == 1
    inputs["b"], inputs["a"] = inputs["a"], {}
    runner.run(*args)
    assert json.loads((tmp_path / "status.json").read_text())["completed"] == 2
    with closing(sqlite3.connect(tmp_path / "results.sqlite3")) as db, pytest.raises(ValueError):
        runner.checkpoint(db, {"changed": True})

"""Offline checks for the parallel retrieval comparison.

Index: test_bridges, test_text_credit, test_table, test_reservations, test_supplements, test_parallel.
"""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

from scripts import benchmark_pools, retrieval_jina
from scripts.retrieval_pools import balanced, finish_pool, paragraph_order, supplements, table_priority
from scripts.retrieval_scores import measure, summarize
from scripts.retrieval_variants import Span, pack


def test_bridges():
    """In two UTF-8 excerpts. Restore affordable whitespace only inside a retrieved passage."""
    sources = {"a": "é\n\nb"}
    passage = [Span("a", 0, 4)]
    items = [Span("a", 3, 4), Span("a", 0, 1)]
    assert finish_pool(items, passage, sources, 5) == passage
    assert finish_pool(items, passage, sources, 4) == items
    assert finish_pool(items, items, sources) == items
    assert finish_pool(items, passage, {"a": "é xB"}) == items


def test_text_credit():
    """In missing whitespace and missing negation. Only the former counts as intact text."""
    sources = {"a": "is not\ntrue"}
    facts = [[Span("a", 0, 11)]]
    tail = Span("a", 7, 11)
    recovered = measure([Span("a", 0, 6), tail], facts, sources)
    assert recovered["hits"] == 0 and recovered["text_hits"] == 1
    assert measure([Span("a", 0, 2), tail], facts, sources)["text_hits"] == 0
    rows = [dict(recovered, baseline_hits=1, baseline_text_hits=1),
            dict(measure([facts[0][0]], facts, sources), baseline_hits=0, baseline_text_hits=0)]
    result = next(r for r in summarize(("x", "pool", "a", m) for m in rows) if r["group"] == "all")
    assert result["hits_wins"] == result["hits_losses"] == 1
    assert result["text_hits_completed"] == 1 and result["text_hits_lost_complete"] == 0


def test_table():
    """In a partial table. Keep heading and adjacent matched rows without leaking the next row."""
    text = "Year; count; duty\n\n 1819; 37; 9\n 1820; 37; 8\n 1821; 36; 7"
    sources = {"a": text}
    passages = [Span("a", 0, text.index("\n 1821"))]
    items = list(table_priority("1819 vs 1820 and 1821", passages, sources))
    assert finish_pool(pack(items, sources, "merge"), passages, sources) == passages
    assert not list(table_priority("1821 only", passages, sources))


def test_reservations():
    """In competing clauses. Separate shares keep both subjects even when global order crowds one out."""
    sources = {str(i): ("alpha " if i < 3 else "omega ") + "x" * 1194 for i in range(4)}
    passages = [Span(k, 0, len(v)) for k, v in sources.items()]
    selected = balanced("find alpha and find omega", passages, sources, passages)
    assert selected == [passages[0], passages[-1]]


def test_supplements():
    """In a nearly full baseline. Keep all prior bytes and fit a second clause across files."""
    sources = {"a": "alpha " + "é" * 1297, "b": "x" * 1200, "c": "find omega " + "y" * 1200}
    passages = [Span(k, 0, len(v)) for k, v in sources.items()]
    trials = supplements("find alpha and find omega", passages, sources, passages, passages[:1], [])
    pools = {name: rows for _, name, rows in trials}
    assert pools["table-3900"] == passages[:2]
    assert pools["clauses-3900"] == passages[::2]
    for rows in pools.values():
        assert passages[0] in rows
        assert set(rows) <= set(passages)
        assert measure(rows, [], sources)["bytes"] <= 3900


def test_parallel(monkeypatch):
    """In mocked GPU and real spawned CPU workers. Verify control parity, limits and paired methods."""
    text = "\n\n".join(f"Sentence {i}. " + "é" * 150 for i in range(20))
    sources = {"a": text}
    row = dict(file="a", start=0, end=len(text))
    snapshot = dict(question="Sentence 2", ranked=[row], windows=[], unscored=[], pool=[])
    sampler = SimpleNamespace(observe=lambda *a: None,
                              finish=lambda: SimpleNamespace(model_dump=lambda **kw: {}))
    ranker = SimpleNamespace(score=lambda q, texts: list(range(len(texts))))
    monkeypatch.setattr(retrieval_jina.gpu, "guard", lambda sampler: None)
    with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn")) as workers:
        trace = benchmark_pools.evaluate(snapshot, sources, [], "x", (ranker, sampler), workers=workers)
    by_name = {t["method"]: t for t in trace["trials"]}
    assert len(by_name) == len(trace["trials"]) == 18
    assert trace["new_pairs"] == 20
    passage = Span("a", 0, len(text))
    order = paragraph_order(snapshot["question"], [passage], sources)
    assert by_name["paragraphs"]["spans"] == pack(order, sources, "merge")
    for name, trial in by_name.items():
        if trial["stage"] == "input":
            continue
        metrics = trial["metrics"]
        assert metrics["items"] <= (8 if name == "eight" else 16)
        assert metrics["bytes"] <= (int(name.rsplit("-", 1)[1]) if trial["stage"] == "budget" else 2600)
        assert metrics["duplicate_bytes"] == 0
    for parent, child in (("paragraphs", "baseline"), ("baseline", "extend-3900"), ("baseline", "extend-5200")):
        facts = [[s] for s in by_name[parent]["spans"]]
        assert measure(by_name[child]["spans"], facts, sources)["score"] == 1

"""Controlled selector tests independent of model quality and hardware.

Index: test_windows, test_freeze, test_choices, test_options, test_score,
test_passes, test_binary_controls.
"""
import json
import sys
from types import SimpleNamespace

import pytest

from archivist.search import SearchResult
from archivist.types import Passage
from scripts import evidence_pool as pools
from scripts import evidence_select as methods
from scripts.evidence_trace import ranked

NOTES = {"A.md": "Jo did not book Tuesday.", "B.md": "Mira booked Tuesday.",
         "C.md": "Mira expected 15.", "D.md": "Blue seats 18."}
PASSAGES = tuple(Passage(file=f, text=t, score=1., location={}) for f, t in NOTES.items())
POOL = ranked(NOTES, PASSAGES)


def test_windows():
    """In overlapping chunks and identical sentences. Out distinct offsets, preserving line breaks."""
    text = "One.\nTwo. One."
    sources = {"a.md": text}
    passages = [Passage(file="a.md", location={}, text=t, score=1.) for t in (text, text[5:])]
    items, omitted = pools.windows(sources, passages, ranked(sources, passages))
    assert not omitted
    assert [(r["start"], r["text"]) for r in items] == [
        (0, "One."), (0, "One.\nTwo."), (5, "Two."), (5, "Two. One."), (10, "One.")]


def test_freeze(monkeypatch):
    """In bounded search. Out replay parity and attribution of lost premises to individual stages."""
    found = SearchResult(passages=PASSAGES, closest_note="A.md")
    monkeypatch.setattr(pools, "search", lambda *a, **kw: found)
    monkeypatch.setattr(pools, "MAX_WINDOWS", 3)
    monkeypatch.setattr(pools, "MAX_BYTES", len(NOTES["B.md"]))
    ranker = SimpleNamespace(score=lambda q, texts: [0.4, 0.9, 0.2])
    frozen = json.loads(json.dumps(pools.freeze("Who?", None, ranker, NOTES)))
    assert pools.replay("Who?", frozen, NOTES) == found
    assert [pools.coverage(frozen, f"{x}.md", 0, 2) for x in "ABDE"] == [
        "presentation_limit", "available", "window_limit", "retrieval"]
    assert pools.coverage(dict(frozen, windows=[]), "B.md", 0, 2) == "segmentation"
    with pytest.raises(ValueError):
        pools.replay("Who?", frozen, {**NOTES, "B.md": "changed"})
    with pytest.raises(ValueError):
        pools.replay("Other?", frozen, NOTES)


@pytest.mark.parametrize("raw, outcome", [
    ('{"ids":["B","C","D"]}', "answer"), ('{"ids":[]}', "abstain"),
    ('{"ids":["B","B"]}', "empty"), ('{"ids":["X"]}', "empty"),
    ('{"ids":["B"],"ids":[]}', "empty"), ('[["ids",["A"]]]', "empty"),
    ('{"ids":["A","B","C","D"]}', "empty"), ('truncated', "empty"),
])
def test_choices(raw, outcome):
    """In constrained or injected choices. Out exact multiple sources or fail-closed outcomes."""
    model = SimpleNamespace(count_messages=lambda *a: 50, complete_json=lambda *a, **kw: raw)
    trace = {}
    methods.select(("c", "ids", 3, "dev"), "Seats left?", NOTES, POOL, model, None, trace)
    assert trace["outcome"] == outcome and trace["raw"] == raw
    assert trace["quotes"] == (POOL[1:] if outcome == "answer" else [])


@pytest.mark.parametrize("sufficient", [True, False])
def test_options(sufficient):
    """In misleading speaker and missing premise. Out contribution decisions gated separately on sufficiency."""
    margins = iter([1, -1, 1, 3, 1, 2, 1, 1, 1 if sufficient else -1])
    scorer = SimpleNamespace(controls=[], score=lambda p: dict(margin=next(margins)))
    trace = {}
    methods.select(("c", "options", 1, "dev"), "Seats left?", NOTES, POOL, None, scorer, trace)
    assert trace["proposed"] == [r["id"] for r in POOL[1:]]
    assert trace["quotes"] == (POOL[1:] if sufficient else [])
    assert trace["outcome"] == ("answer" if sufficient else "abstain")


@pytest.mark.parametrize("scores, count", [([.0435, .014], 0), ([.109, .0439, .0435, .038], 3),
                                            ([.109, .039], 1), ([.11] * 4, 3)])
def test_score(scores, count):
    """In development-like Jina scores. Out separate top-score gate and item floor with hard cap."""
    pool = [dict(row, score=s) for row, s in zip(POOL, scores)]
    trace = {}
    methods.select(("c", "score", 3, "dev"), "When?", NOTES, pool, None, None, trace)
    assert trace["quotes"] == pool[:count]
    assert trace["outcome"] == ("answer" if count else "abstain")


def test_passes():
    """In identical inputs. Out fixed first two orders and a shared shuffle for both learned selectors."""
    model = SimpleNamespace(count_messages=lambda *a: 50, complete_json=lambda *a, **kw: '{"ids":[]}')
    scorer = SimpleNamespace(controls=[], score=lambda p: dict(margin=-1))
    orders = []
    for method in ("ids", "options"):
        for number in (1, 2, 3):
            trace = {}
            methods.select(("c", method, number, "dev"), "When?", NOTES, POOL, model, scorer, trace)
            orders.append(trace["order"])
    assert orders[:3] == orders[3:]
    assert orders[0] == orders[1] != orders[2]
    assert sorted(orders[0]) == sorted(orders[2])


def test_binary_controls(monkeypatch):
    """In reversed logits, invalid tokens or unavailable scores. Out refusal before selection."""
    llama = SimpleNamespace(ctx=1, reset=lambda: None, eval=lambda t: None,
                            tokenize=lambda b, **kw: [7] + ([b[-1] - 33] if b[-1:] in (b"0", b"1") else []),
                            detokenize=lambda ids: bytes([ids[0] + 33]))
    native = SimpleNamespace(llama_get_logits_ith=lambda *a: {15: 0, 16: 1})
    monkeypatch.setitem(sys.modules, "llama_cpp", native)
    with pytest.raises(ValueError, match="direction"):
        methods.BinaryScorer(llama)
    native.llama_get_logits_ith = lambda *a: {15: 0, 16: float("nan")}
    with pytest.raises(ValueError, match="logits"):
        methods.BinaryScorer(llama)
    llama.detokenize = lambda ids: b"wrong"
    with pytest.raises(ValueError, match="token"):
        methods.BinaryScorer(llama)

"""GPU-free parity and provenance checks for the evidence study."""

import json
from types import SimpleNamespace

import pytest

from archivist.engine import AskModels
from archivist.index import IndexDocument, IndexedChunk, IndexHit
from archivist.types import Passage
from scripts.benchmark_gguf import ask_once
from scripts.evidence_trace import ranked, resolve, run_draft

SOURCES = {"a.md": "# A\n\nA blue\nroom seats ten.", "b.md": "# B\n\nJo booked the room."}
PASSAGES = tuple(Passage(file=file, location={"heading": text[2]}, text=text[5:], score=1.)
                 for file, text in SOURCES.items())


def test_resolve():
    """In distinct multiline sources. Out ordered citations protecting the complete snapshot and model boundary."""
    pool = ranked(SOURCES, PASSAGES)
    a, b = [p["id"] for p in pool]
    assert resolve(SOURCES, pool, [b, a]) == pool[::-1]
    assert pool[0]["text"] == "A blue\nroom seats ten."
    assert resolve(SOURCES, pool, []) == []
    for bad in ([a, a], [a, "unknown"], [True], [{"id": b}], b, None):
        with pytest.raises(ValueError):
            resolve(SOURCES, pool, bad)
    with pytest.raises(ValueError):
        resolve(SOURCES, pool + pool, [a])
    with pytest.raises(ValueError):
        resolve({**SOURCES, "a.md": SOURCES["a.md"] + "!"}, pool, [a])
    with pytest.raises(ValueError):
        resolve(SOURCES, [dict(pool[0], start=-1)], [a])
    with pytest.raises(ValueError):
        ranked({"a.md": SOURCES["a.md"] * 2}, PASSAGES[:1])


def models_for(responses):
    """In scripted drafts. Out fake resident models to compare exactly the same retries and rankings."""
    stream = iter(responses)
    model = SimpleNamespace(context_tokens=4096, count_messages=lambda *args: 50,
                            complete_json=lambda *args, **kwargs: next(stream))
    return AskModels(embedding=None, ranker=SimpleNamespace(score=lambda q, texts: [1.] * len(texts)), answer=model)


@pytest.mark.parametrize("outcome,last", [
    ("abstain", '{"claims":[]}'),
    ("empty", '{"claims":[],"claims":[]}'),
    ("empty", 'truncated'),
    ("answer", json.dumps({"claims": [dict(text=p.text, quote=p.text, passage=i) for i, p in enumerate(PASSAGES)]})),
])
def test_trace_matches_baseline(outcome, last):
    """In a rejected draft and retry. Out baseline parity and reviewable raw outputs including malformed choices."""
    hits = tuple(IndexHit(document=IndexDocument(file=p.file, kind="note", text=SOURCES[p.file]),
                          chunk=IndexedChunk(id=p.file, file=p.file, text=p.text, location=p.location, prepared=p.text),
                          score=1.) for p in PASSAGES)
    index = SimpleNamespace(hybrid=lambda q, limit: hits, neighbors=lambda files: ())
    bad = json.dumps({"claims": [dict(text="Wrong room.", quote=PASSAGES[0].text, passage=0)]})
    trace = {}
    run_draft("Which room?", index, models_for([bad, last]), SOURCES, trace)
    _, answer, retry = ask_once("Which room?", index, models_for([bad, last]))
    assert retry and trace["retried"]
    assert json.loads(json.dumps(trace))["final"] == answer.model_dump(mode="json")
    assert trace["outcome"] == outcome
    first, second = trace["attempts"]
    assert first["raw"] == bad and second["raw"] == last
    assert first["decisions"][0]["accepted"] is False
    assert second["order"] == [row["id"] for row in trace["ranked"]]
    if outcome == "answer":
        assert trace["quotes"] == trace["ranked"] and not trace["rejected"]
    else:
        assert not trace["quotes"] and not trace["chosen"]

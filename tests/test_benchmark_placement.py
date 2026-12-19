"""Offline controls for the three-arm placement benchmark."""
from contextlib import ExitStack

from scripts import benchmark_placement as study
from scripts import score_placement as score
from scripts.retrieval_variants import Span


def test_profiles():
    """In all three arms. Expect identical retrievers, context and answer budgets with only weights changed."""
    e, r, small = study.profiles("resident")
    for arm in ("cpu", "switch"):
        embed, rank, large = study.profiles(arm)
        assert (embed, rank) == (e, r)
        assert small.profile.roles[0] == large.profile.roles[0]
        assert small.settings.n_ctx == large.settings.n_ctx
        assert large.model.artifacts[0].path == large.settings.model_path != small.settings.model_path
    assert len(score.references()) == 84


def test_switch(monkeypatch):
    """In fake GPU trial. Expect no overlapping handles and a restored search stage after answering."""
    events = []
    placement = study.Placement.__new__(study.Placement)
    placement.arm = "switch"
    placement.retrieval, placement.generation = ExitStack(), ExitStack()
    placement.ranker = placement.embedding = placement.writer = object()
    placement.retrieval.callback(events.append, "release retrieval")

    def load():
        """In empty device. Record answer lifetime for ordering assertions."""
        events.append("load answer")
        placement.generation.callback(events.append, "release answer")

    placement.answer_ready = load
    placement.retrieve_ready = lambda: events.append("load retrieval")
    monkeypatch.setattr(study.bench, "search", lambda *a, **kw: events.append("search"))
    monkeypatch.setattr(study, "run_draft", lambda *a, **kw: events.append("answer"))
    result = placement.ask("question", None, {})
    assert events == ["search", "release retrieval", "load answer", "answer", "release answer", "load retrieval"]
    assert result["cycle"] >= result["response"] >= result["search"]


def test_hits():
    """In duplicate and wrong-file spans. Expect one hit per fully contained reference fact."""
    facts = [[Span("a", 2, 3)], [Span("b", 2, 5)]]
    row = dict(file="a", start=1, end=6)
    assert score.hits(facts, [row, row, dict(file="b", start=1, end=4)]) == 1


def test_short_answer_control():
    """In notes. Expect one label-free top note per line and all parts required to score paired cases."""
    import json
    import sqlite3
    from contextlib import closing

    from scripts import benchmark_notes_qwen as control

    docs, cases, gold = control.dataset()
    jobs = list(control.prompts(docs, cases))
    assert len(jobs) == 84
    assert all(len(rows) == 1 for rows, _ in jobs)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE outputs(id integer primary key, spans text, response text)")
        for rows, _ in jobs:
            db.execute("INSERT INTO outputs(spans,response) VALUES(?,?)",
                       (json.dumps(rows), json.dumps({"text": "UNKNOWN"})))
        assert control.report(db, cases, gold, docs) == {"single": 0, "multi": 0, "unanswerable": 24, "unknown_with_citation": 0}


def test_retained_transform():
    """In index callbacks saved before a swap. Expect all subsequent queries to use the replacement."""
    from types import SimpleNamespace

    slot = study.EmbeddingSlot()
    slot.current = SimpleNamespace(embed_query=lambda q: 1, embed=lambda docs: 1)
    query, embed = slot.embed_query, slot.embed
    slot.current = SimpleNamespace(embed_query=lambda q: 2, embed=lambda docs: 2)
    assert query("question") == embed(["note"]) == 2

"""Offline coverage and generation scoring without downloaded material or CUDA.

Index: test_ordered_compound, test_utf8_budget_and_alternatives, test_citations_and_partial_credit,
test_abstention, test_inclusion_is_not_exactness, test_checkpoint_review, test_replay_identity,
test_frozen_replay, test_reader_span, test_paired, test_reader_coordinates.
"""
from scripts.benchmark_expanded import candidates, coverage, retrieve, select
from scripts.benchmark_expanded_answers import prompt
from scripts.retrieval_variants import Span
from scripts.score_expanded import score

DOCS = {"article": "The eagle.\n\nA fox.\n\n"}
ROWS = [Span("article", 0, 10), Span("article", 10, 18)]
CASE = dict(file="article", f=[[[4, 9]], [[14, 17]]])


def test_ordered_compound():
    """In two independent parts. Check rank interleaving and reference coverage."""
    class Ranker:
        def rank(self, question, items, docs):
            """In one query part. Return the matching paragraph first."""
            return sorted(items, key=lambda s: question not in docs[s.file][s.start:s.end]), 0

    assert candidates("article", DOCS["article"]) == ROWS
    ranked = retrieve("fox\neagle", "article", DOCS, Ranker())
    assert ranked == ROWS[::-1]
    assert coverage(CASE, ranked[:1]) == [False, True]
    assert coverage(CASE, select(ranked, DOCS)) == [True, True]
    assert "fox" not in prompt("Bird?", ROWS[:1], DOCS)


def test_utf8_budget_and_alternatives():
    """In overlapping references and multibyte input. Check precise bytes and same-source matching."""
    docs = {"a": "éa"}
    assert select([Span("a", 0, 1)], docs, budget=2) == [Span("a", 0, 1)]
    assert coverage(dict(file="a", f=[[[0, 1], [1, 2]]]), [Span("a", 1, 2)]) == [True]
    assert coverage(CASE, [Span("other", 0, 18)]) == [False, False]


def test_citations_and_partial_credit():
    """In exact, reordered and repeated answers. Separate citation location from phrase accuracy."""
    good = score(CASE, ROWS, DOCS, "the eagle\n[1]\nFox [2]")
    assert good["exact"] and good["cited"] and good["f1"] == 1
    wrong = score(CASE, ROWS, DOCS, "eagle [2]\nfox [3]")
    assert wrong["exact"] and not wrong["cited"]
    assert score(CASE, ROWS, DOCS, "eagle [1]")["f1"] == 0.5
    assert not score(CASE, ROWS, DOCS, "eagle [1]\nfox [2]\nfox [2]")["exact"]


def test_abstention():
    """In negatives. Require an explicit standalone abstention."""
    assert score({"f": []}, ROWS, DOCS, "UNKNOWN")["exact"]
    assert not score({"f": []}, ROWS, DOCS, "")["exact"]
    assert not score({"f": []}, ROWS, DOCS, "UNKNOWN [1]")["exact"]


def test_inclusion_is_not_exactness():
    """In a verbose or repeated answer. Credit token inclusion only across whole words."""
    verbose = score(CASE, ROWS, DOCS, "The eagle flew away [1]\nred fox [2]")
    assert verbose["includes"] and not verbose["exact"]
    assert not score(CASE, ROWS, DOCS, "eagle [1]\nfoxhound [2]")["includes"]
    assert not score(CASE, ROWS, DOCS, "[1]\n[2]")["cited"]


def test_checkpoint_review():
    """In a single stored trial. Verify prompt identity checks and compact coverage reporting."""
    import hashlib
    import json
    import sqlite3
    from contextlib import closing

    import pytest

    from scripts.score_expanded import review

    case = dict(CASE, q="Which animals?", split="dev")
    digest = hashlib.sha256(prompt(case["q"], ROWS[:1], DOCS).encode()).hexdigest()
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE outputs(id, digest, spans, response, usage, seconds, peak)")
        db.execute("INSERT INTO outputs VALUES(0, ?, ?, ?, '{}', 1, 100)",
                   (digest, json.dumps(ROWS[:1]), json.dumps({"text": "eagle [1]"})))
        with pytest.raises(ValueError, match="Evidence"):
            list(review(db, DOCS, [case]))
        item, = review(db, DOCS, [case], compact=True)
        assert not item["covered"] and not item["exact"]
        db.execute("UPDATE outputs SET digest='changed'")
        with pytest.raises(ValueError, match="prompt mismatch"):
            list(review(db, DOCS, [case], compact=True))


def test_replay_identity(monkeypatch):
    """In two arms and changed settings. Keep all model checkpoints and review exports separate."""
    from scripts import benchmark_expanded_answers as runner

    paths = runner.paths
    original = {p for compact in [True, False] for large in [True, False] for p in paths(compact, large)}
    assert len(original) == 8
    monkeypatch.setitem(runner.LOAD, "n_ubatch", 256)
    assert original.isdisjoint(paths(True, True))
    changed = paths(True, True)
    monkeypatch.setitem(runner.DECODE, "max_tokens", 64)
    assert set(changed).isdisjoint(paths(True, True))
    changed = paths(True, True)
    monkeypatch.setattr(runner, "LARGE_SHA", "new")
    assert set(changed).isdisjoint(paths(True, True))


def test_frozen_replay(monkeypatch, tmp_path):
    """In partial or altered checkpoints. Fail before inference and preserve baseline contents."""
    import hashlib
    import json
    import sqlite3
    from contextlib import closing

    import pytest

    from scripts import benchmark_expanded_answers as runner

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    database, _ = runner.paths(True, False)
    cases = [dict(q="bird"), dict(q="fox")]
    with closing(sqlite3.connect(database)) as db:
        db.execute("CREATE TABLE outputs(id integer primary key, digest, spans, usage)")
        for i, case in enumerate(cases):
            digest = hashlib.sha256(prompt(case["q"], ROWS, DOCS).encode()).hexdigest()
            with db:
                db.execute("INSERT INTO outputs VALUES(?,?,?,?)",
                           (i, digest, json.dumps(ROWS), json.dumps(dict(prompt_tokens=20-i))))
            if not i:
                with pytest.raises(ValueError, match="Incomplete"):
                    runner.frozen(True, DOCS, cases)
    before = database.read_bytes()
    assert runner.frozen(True, DOCS, cases) == ({0: ROWS, 1: ROWS}, 0)
    with pytest.raises(ValueError, match="mismatch"):
        runner.frozen(True, DOCS, [cases[1], cases[0]])
    assert database.read_bytes() == before


def test_reader_span():
    """In synthetic logits. Exclude the question, padding and reversed spans, keeping negative margins."""
    from scripts.benchmark_reader import best_span

    offsets = [(0, 0), (0, 5), (0, 3), (4, 9), (0, 0)]
    assert best_span([5, 99, 1, 4, 90], [5, 99, 5, 4, 90], offsets,
                     [None, 0, 1, 1, None]) == (-2, 4, 9)


def test_paired():
    """In matched scores. Count citation losses separately and reject changed evidence."""
    import pytest

    from scripts.score_expanded import paired

    old = dict(id=0, spans=ROWS, prompt_tokens=100, facts=2, exact=True, cited=True)
    assert paired([old], [dict(old, cited=False)]) == {"both lost": 1}
    assert paired([old], [dict(old, exact=False)]) == {"both lost": 1, "exact lost": 1, "pair lost": 1}
    with pytest.raises(ValueError, match="Unmatched"):
        paired([old], [dict(old, spans=ROWS[::-1])])


def test_reader_coordinates():
    """In normalized answers. Distinguish literal boundaries from excerpt citation and abstain on ties."""
    from scripts.benchmark_reader import evaluate

    item = evaluate(CASE, ROWS, DOCS, [(1, 1, 0, 9), (1, 2, 14, 17)])
    assert item["exact"] and item["cited"] and not item["anchored"]
    assert evaluate(CASE, ROWS, DOCS, [(1, 1, 4, 9), (1, 2, 14, 17)])["anchored"]
    assert evaluate({"f": []}, ROWS, DOCS, [(0, 1, 4, 9)])["unknown"]

"""Offline checks for the optional decision replay. No GPU or downloads."""
import json
import sys
from contextlib import closing
from types import SimpleNamespace

import pytest

from scripts import benchmark_decision as decision
from scripts import benchmark_evidence as study
from scripts import evidence_records as records
from scripts import evidence_select as selectors


def test_decision_prompt(monkeypatch):
    """In controlled token scores. Check trained option letters, margins and sufficiency rejection."""
    prompts = []

    def tokenize(text, add_bos):
        """In bytes. Preserve the leading space on option tokens and assert verbatim input."""
        assert not add_bos
        if text in (b" A", b" B"):
            return [2 if text == b" A" else 3]
        return [1, 2] if text.endswith(b" A") else [1, 3] if text.endswith(b" B") else [1]

    def logits(ctx, position):
        """In fake next-token request. Answer no on negative control and sufficiency only."""
        assert position == -1
        return {2: -1 if len(prompts) in (1, 5) else 1, 3: 0}

    def capture(text, add_bos):
        """In raw prompt. Save only the actual model input for formatting checks."""
        if text.endswith(b"Answer:"):
            prompts.append(text)
        return tokenize(text, add_bos)

    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(llama_get_logits_ith=logits))
    model = SimpleNamespace(tokenize=capture, reset=lambda: None, eval=lambda tokens: None, ctx=None)
    scorer = decision.DecisionScorer(model)
    trace = {}
    assert selectors.options(scorer, "Who?", [{"id": "a", "text": "Sue."}], trace) == []
    assert trace["proposed"] == ["a"]
    assert b"[State]\nQuestion: Who?\nExcerpt: Sue.\n\n[Question]\nIs the excerpt relevant" in prompts[2]
    assert prompts[-1].endswith(b"[Options]\nA. yes\nB. no\n\nAnswer:")
    with pytest.raises(ValueError, match="direction"):
        decision.DecisionScorer(model)


def test_replay(tmp_path, monkeypatch):
    """In a development run. Verify separate records, no source mutation and tamper rejection."""
    monkeypatch.setattr(study, "RUNS", tmp_path)
    source = "a" * 32
    directory = study.run_path(source)
    sets = study.fixtures(True)
    baseline = study.manifest(True, sets, study.profiles())
    with closing(records.create(directory, baseline)) as db:
        with pytest.raises(ValueError, match="no snapshot"):
            decision.prepare(source)
        for qid, question in sets["development"].questions.items():
            records.frozen(db, qid, dict(question=question, ranked=[], pool=[], closest_note=None))
    before = (directory / "results.sqlite3").read_bytes()
    plan, groups, _, snapshots = decision.prepare(source)
    assert len(snapshots) == len(plan["work"]) == 5
    assert all(job["method"] == "options" for job in plan["work"])
    workload, candidates = groups[decision.CONFIG]
    assert workload.answer_profile_id == candidates[-1].profile.id == decision.CONFIG
    assert candidates[-1].settings.model_path == "gguf/" + decision.FILE
    assert plan["limits"] == baseline["limits"]
    assert (directory / "results.sqlite3").read_bytes() == before
    assert json.loads((directory / "manifest.json").read_bytes()) == baseline
    with closing(records.resume(directory, baseline)) as db:
        db.execute("UPDATE identity SET digest='bad'")
        db.commit()
    with pytest.raises(ValueError, match="manifest mismatch"):
        decision.prepare(source)


def test_paired_scoring():
    """In synthetic traces. Check fact support, abstention credit, paired deltas and pool matching."""
    from scripts import score_decision as scoring
    from scripts.retrieval_variants import Span

    sources = {"n": {"a.md": "Mira booked Blue. Jo booked Green."}}
    keys = {"q1": [[Span("a.md", 0, 17)]], "q2": []}
    corpora = {"q1": "n", "q2": "n"}
    quote = dict(file="a.md", start=0, end=17)

    def trace(qid, outcome, quotes=()):
        """In outcome. Out minimal completed options trace."""
        return dict(question=qid, pool=[quote], outcome=outcome, quotes=list(quotes), selection_ns=2_000_000)

    source = {(1, "q1"): trace("q1", "abstain"), (1, "q2"): trace("q2", "abstain")}
    replay = {(1, "q1"): trace("q1", "answer", [quote]), (1, "q2"): trace("q2", "answer", [quote])}
    result = scoring.report(scoring.compare(source, replay, keys, sources, corpora))
    assert result["answerable"]["after"]["success"] == result["answerable"]["gained"] == 1
    assert result["unanswerable"]["before"]["success"] == result["unanswerable"]["lost"] == 1
    assert result["answerable"]["after"]["median_selection_ms"] == 2
    replay[(1, "q1")]["pool"] = []
    with pytest.raises(ValueError, match="unmatched"):
        scoring.compare(source, replay, keys, sources, corpora)
    del replay[(1, "q1")]
    with pytest.raises(ValueError, match="differ"):
        scoring.compare(source, replay, keys, sources, corpora)

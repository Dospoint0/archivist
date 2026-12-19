"""Offline evidence storage checks using miniature fixed workloads."""

import json
import sqlite3
from contextlib import closing

import pytest

from scripts import evidence_records as records

KEY = ("small", "baseline", 1, "a")
NEXT = (*KEY[:3], "b")
ITEM = dict(config="small", method="baseline", corpus="dev", book="Alice", kind="fact")
PLAN = {
    "work": [
        ITEM | {"question_id": q, "pass": p}
        for q, p in [("a", 1), ("b", 1), ("a", 2)]
    ]
}


def test_restart_after_interrupted_statement_and_retry(tmp_path):
    """In aborted update. Out durable earlier result. Why test safe retries."""
    run = tmp_path / "trial"
    failure = {"error": "timeout", "raw": "partial"}
    trace = {"outcome": "abstain", "raw": "a\nb"}
    with closing(records.create(run, PLAN)) as db:
        records.save(db, KEY, trace)
        records.fail(db, NEXT, failure)
        db.execute("""CREATE TEMP TRIGGER interrupt AFTER UPDATE ON work
                      BEGIN SELECT RAISE(FAIL, 'interrupted'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="interrupted"):
            records.save(db, NEXT, {"outcome": "answer"})
        assert records.completed(db) == {KEY}
    assert records.summary(run)["totals"]["failed"] == 1
    assert records.lookup(run, NEXT)["trace"] is None
    with closing(records.resume(run, PLAN)) as db:
        assert records.completed(db) == {KEY}
        with pytest.raises(ValueError):
            records.save(db, KEY, {"outcome": "empty"})
        records.fail(db, NEXT, failure)
        records.save(db, NEXT, {"outcome": "empty"})
    assert records.lookup(run, KEY)["trace"] == trace
    assert records.lookup(run, NEXT)["failures"] == [failure, failure]
    with pytest.raises(KeyError):
        records.lookup(run, (*KEY[:3], "unknown"))
    report = records.summary(run)
    assert json.loads((run / "summary.json").read_text()) == report
    assert report["totals"] == {
        "expected": 3, "completed": 2, "failed": 0, "failed_attempts": 2,
        "outstanding": 1, "abstentions": 1, "empty_selections": 1,
    }
    first, second = report["groups"]
    assert first["pass"] == 1 and first["completed"] == 2
    assert second["pass"] == 2 and second["outstanding"] == 1


def test_reject_changed_inputs_manifest_schema_and_missing_db(tmp_path):
    """In mismatches. Out explicit refusals. Why prevent mixed or recreated results."""
    run = tmp_path / "trial"
    records.create(run, PLAN).close()
    db = run / "results.sqlite3"
    original = db.read_bytes()
    with pytest.raises(FileExistsError):
        records.create(run, PLAN)
    with pytest.raises(ValueError, match="inputs"):
        records.resume(run, PLAN | {"source": "changed"})
    manifest = run / "manifest.json"
    payload = manifest.read_bytes()
    manifest.chmod(0o644)
    manifest.write_bytes(payload + b" ")
    with pytest.raises(ValueError, match="database"):
        records.resume(run, PLAN)
    assert db.read_bytes() == original
    manifest.write_bytes(payload)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("PRAGMA user_version=42")
    with pytest.raises(ValueError, match="schema"):
        records.resume(run, PLAN)
    db.rename(run / "old.sqlite3")
    with pytest.raises(sqlite3.OperationalError):
        records.resume(run, PLAN)
    assert not db.exists()


def test_unique_plan_and_valid_outcomes(tmp_path):
    """In invalid plans or results. Out refusals. Why protect the denominator."""
    with pytest.raises(sqlite3.IntegrityError):
        records.create(tmp_path / "duplicate", {"work": PLAN["work"] * 2})
    with closing(records.create(tmp_path / "trial", PLAN)) as db:
        with pytest.raises(sqlite3.IntegrityError):
            records.save(db, KEY, {"outcome": "typo"})
        with pytest.raises(ValueError):
            records.fail(db, (*KEY[:3], "unknown"), {"error": "bad"})
        assert not records.completed(db)

"""Transactional checkpoints for the evidence study.

Index: create, resume, frozen, completed, save, fail, lookup, summary.
"""

import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile

SCHEMA = 2
KEY = ("config", "method", "pass", "question_id")
GROUP = ("config", "method", "pass", "corpus", "book", "kind")
MATCH = "config=? AND method=? AND pass=? AND question_id=?"
Key = tuple[str, str, int, str]


def _encode(value: dict) -> str:
    """In dict. Out stable JSON. Why compare inputs across sessions and reject NaNs."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _key(item: dict) -> Key:
    """In work item. Out primary key. Why align manifest and database ordering."""
    return tuple(item[field] for field in KEY)


def create(directory: Path, manifest: dict) -> sqlite3.Connection:
    """In fresh run path and plan. Out open DB. Why freeze unique work before inference.

    Raises on existing runs, duplicate keys or missing dimensions.
    """
    payload = (_encode(manifest) + "\n").encode()
    keys = [_key(item) for item in manifest["work"]]
    for item in manifest["work"]:
        if not item.keys() >= set(GROUP):
            raise ValueError("Missing evidence workload dimensions")
    directory.mkdir(parents=True)
    path = directory / "manifest.json"
    path.write_bytes(payload)
    path.chmod(0o444)
    db = sqlite3.connect(directory / "results.sqlite3")
    try:
        db.executescript(f"""
            BEGIN;
            PRAGMA user_version = {SCHEMA};
            CREATE TABLE identity (digest TEXT NOT NULL);
            CREATE TABLE inputs (question_id TEXT PRIMARY KEY, snapshot TEXT NOT NULL);
            CREATE TABLE work (
                config TEXT NOT NULL, method TEXT NOT NULL,
                pass INTEGER NOT NULL, question_id TEXT NOT NULL,
                outcome TEXT CHECK (outcome IN ('answer','abstain','empty')),
                trace TEXT, id INTEGER PRIMARY KEY,
                UNIQUE (config, method, pass, question_id)
            );
            CREATE TABLE failures (work_id INTEGER NOT NULL, trace TEXT NOT NULL);
            CREATE INDEX failed_work ON failures (work_id);
        """)
        with db:
            digest = hashlib.sha256(payload).hexdigest()
            db.execute("INSERT INTO identity VALUES (?)", (digest,))
            db.executemany(
                "INSERT INTO work(config,method,pass,question_id) VALUES (?,?,?,?)",
                keys,
            )
        return db
    except BaseException:
        db.close()
        raise


def resume(directory: Path, manifest: dict) -> sqlite3.Connection:
    """In existing path and current plan. Out open DB. Why refuse drift before writes.

    Raises on missing files, changed inputs, altered manifest or incompatible schema.
    """
    payload = (directory / "manifest.json").read_bytes()
    if _encode(json.loads(payload)) != _encode(manifest):
        raise ValueError("Evidence run inputs differ from manifest")
    uri = (directory / "results.sqlite3").resolve().as_uri()
    db = sqlite3.connect(f"{uri}?mode=rw", uri=True)
    try:
        if db.execute("PRAGMA user_version").fetchone() != (SCHEMA,):
            raise ValueError("Incompatible evidence database schema")
        digest = hashlib.sha256(payload).hexdigest()
        if db.execute("SELECT digest FROM identity").fetchall() != [(digest,)]:
            raise ValueError("Manifest does not match evidence database")
        return db
    except BaseException:
        db.close()
        raise


def frozen(db, qid, snapshot=None):
    """In question ID and optional first retrieval. Out saved inputs for reuse, refusing any overwrite."""
    if snapshot is not None:
        with db:
            db.execute("INSERT INTO inputs VALUES (?,?)", (qid, _encode(snapshot)))
    row = db.execute("SELECT snapshot FROM inputs WHERE question_id=?", (qid,)).fetchone()
    return json.loads(row[0]) if row else None


def completed(db: sqlite3.Connection) -> set[Key]:
    """In open run. Out committed keys. Why skip only finished work on restart."""
    query = "SELECT config,method,pass,question_id FROM work WHERE outcome NOT NULL"
    return set(db.execute(query))


def save(db: sqlite3.Connection, key: Key, trace: dict) -> None:
    """In key and trace. Out atomic completion. Why prevent duplicates.

    Rejects invalid outcomes and unknown or completed keys.
    """
    if trace["outcome"] is None:
        raise ValueError("Missing outcome")
    with db:
        result = db.execute(
            f"UPDATE work SET outcome=?, trace=? WHERE {MATCH} AND outcome IS NULL",
            (trace["outcome"], _encode(trace), *key),
        )
        if result.rowcount != 1:
            raise ValueError(f"Unknown or completed work item {key}")


def fail(db: sqlite3.Connection, key: Key, trace: dict) -> None:
    """In failure trace. Out committed attempt. Why retain errors through retries.

    Rejects missing errors and unknown or completed keys.
    """
    if not trace.get("error"):
        raise ValueError("Missing failure error")
    with db:
        result = db.execute(
            "INSERT INTO failures SELECT id, ? FROM work "
            f"WHERE {MATCH} AND outcome IS NULL",
            (_encode(trace), *key),
        )
        if result.rowcount != 1:
            raise ValueError(f"Unknown or completed work item {key}")


def lookup(directory: Path, key: Key) -> dict:
    """In run path and key. Out attempts. Why review offline. Unknown keys raise."""
    manifest = json.loads((directory / "manifest.json").read_bytes())
    with closing(resume(directory, manifest)) as db:
        row = db.execute(f"SELECT id,trace FROM work WHERE {MATCH}", key).fetchone()
        if row is None:
            raise KeyError(key)
        failures = db.execute(
            "SELECT trace FROM failures WHERE work_id=? ORDER BY rowid", (row[0],)
        )
        return {
            "work": next(item for item in manifest["work"] if _key(item) == key),
            "trace": json.loads(row[1]) if row[1] else None,
            "failures": [json.loads(trace) for trace, in failures],
        }


def summary(directory: Path) -> dict:
    """In run path. Out counts on disk and in memory. Why refresh summaries.

    Checks manifest binding and aggregates a single snapshot without loading traces.
    """
    manifest = json.loads((directory / "manifest.json").read_bytes())
    totals = Counter()
    groups = {}
    with closing(resume(directory, manifest)) as db:
        rows = db.execute("""
            SELECT config, method, pass, question_id, outcome,
                   (SELECT count(*) FROM failures WHERE work_id = work.id)
            FROM work
        """)
        results = {tuple(key): (outcome, attempts) for *key, outcome, attempts in rows}
    for item in manifest["work"]:
        outcome, attempts = results[_key(item)]
        counts = {
            "expected": 1,
            "completed": int(outcome is not None),
            "outstanding": int(outcome is None),
            "failed": int(outcome is None and attempts > 0),
            "failed_attempts": attempts,
            "abstentions": int(outcome == "abstain"),
            "empty_selections": int(outcome == "empty"),
        }
        totals.update(counts)
        group = tuple(item[field] for field in GROUP)
        groups.setdefault(group, Counter()).update(counts)
    report = {
        "totals": dict(totals),
        "groups": [
            dict(zip(GROUP, group)) | counts for group, counts in groups.items()
        ],
    }
    with NamedTemporaryFile(dir=directory, delete=False) as temp:
        temp.write((_encode(report) + "\n").encode())
    Path(temp.name).replace(directory / "summary.json")
    return report

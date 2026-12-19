"""Helpers for the black-box D58 correction tests (Writers phase 2, Engine integration).

Brief: docs/contracts/writers.md "Phase 2: correction reconciliation" + "Implemented API",
docs/contracts/generated.md "Correction-aware publication", docs/contracts/engine-cli.md
"D58 corrections in sync", SPEC D58-D60, D100-D102, S-3, S-8.

Reuses the phase-1 Vault pattern from hidden_tests/writers/writers_helpers.py and adds a
correction-aware sync: read_corrections -> snapshot -> plan(corrections=) -> write(corrections=).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from writers_helpers import (  # noqa: F401  (re-exported for the tests)
    DASH,
    MODEL,
    T0,
    T1,
    T2,
    Vault,
    W,
    S,
    F,
    G,
    check,
    check_true,
    ent,
    fact,
    fail,
    result,
    sha_bytes,
    snapshot_bytes,
)

T3 = T2.replace(year=2027, month=3)
T4 = T2.replace(year=2027, month=4)


@dataclass
class CRun:
    read: Any
    plan: Any
    report: Any
    before: dict[str, bytes]
    after: dict[str, bytes]
    inputs: dict = field(default_factory=dict)


class CVault(Vault):
    """A notes folder under tmp_path with a correction-aware writer sync."""

    def csync(self, *, put=(), drop=(), statuses=None, summaries=(), now=T1, model=MODEL,
              converted=(), save: bool = True) -> CRun:
        w, f, s = W(), F(), S()
        manifest = s.Manifest.load(self.root)
        store = f.FactStore.load(self.store_path)
        for r in put:
            store.put(r)
        for d in drop:
            store.drop(d)
        before = snapshot_bytes(self.root)
        read = w.read_corrections(self.root, manifest, results=store.results(), state=store.writer_state)
        if snapshot_bytes(self.root) != before:
            fail("read_corrections must only read", str(self.root), "no file changed", "files changed")
        snap = w.snapshot(self.root, manifest)
        p = w.plan(snap, store.results(), model=model, state=store.writer_state,
                   statuses=statuses or {}, summaries=list(summaries), corrections=read,
                   converted=list(converted))
        report = w.write(self.root, manifest, p, store=store, now=now, corrections=read)
        if save:
            manifest.save()
            store.save()
        return CRun(read, p, report, before, snapshot_bytes(self.root),
                    inputs={"put": [r.file for r in put], "drop": list(drop), "now": now})

    # ------------------------------------------------------------------ editing
    def edit(self, rel: str, old: str, new: str) -> str:
        """Replace exactly one occurrence of `old` in a generated file; return the new text."""
        text = self.read(rel)
        if text.count(old) != 1:
            fail("test setup: edit target occurs once", rel, old, text)
        text = text.replace(old, new)
        self.put(rel, text)
        return text

    def raw(self, rel: str) -> bytes:
        return (self.root / rel).read_bytes()

    def scan(self):
        return S().scan(self.root, state_path=self.root.parent / "scan-state.json")

    def summary(self, folder: str, text: str):
        return W().FolderSummary(folder=folder, text=text, model=MODEL)


def strip_generated(text: str) -> str:
    """File text without the `generated:` header line (it may be bumped on republish)."""
    return "\n".join(line for line in text.split("\n") if not line.startswith("generated: "))


def problems_mention(path: str, run: CRun) -> bool:
    """True if a correction issue or write error/kept_edited names `path`."""
    issues = [i.path for i in run.read.issues]
    errs = [e.path for e in run.report.errors]
    return path in issues or path in errs or path in run.report.kept_edited


def report_problems(run: CRun) -> dict:
    return {"issues": run.read.issues, "errors": run.report.errors, "kept_edited": run.report.kept_edited,
            "repairs": run.report.repairs}

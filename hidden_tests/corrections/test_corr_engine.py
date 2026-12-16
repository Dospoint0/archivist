"""D58 corrections in Engine.sync: exclusions reach extraction, repairs and issues reach SyncReport.

Contract: docs/contracts/engine-cli.md "D58 corrections in sync" and SyncReport notes;
docs/contracts/writers.md "Phase 2"; SPEC D58, S-3, S-8. Uses tests/_engine_fakes.py.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tests"))

import _engine_fakes as fakes  # noqa: E402
from archivist.engine import Engine  # noqa: E402
from archivist.scan import Manifest  # noqa: E402

from corrections_helpers import DASH, check, check_true  # noqa: E402

S1 = "campaign/session1.md"
OTHER = "campaign/other.md"


class Setup:
    def __init__(self, tmp_path):
        self.root = tmp_path / "notes"
        (self.root / "campaign").mkdir(parents=True)
        self.data = tmp_path / "data"
        self.models = fakes.FakeModels()
        self.engine = Engine(fakes.components(self.models), data_dir=self.data,
                             now=lambda: datetime(2026, 12, 17, tzinfo=timezone.utc))
        self.write(S1, "# Tavern\n\nGrimble gave the party the lantern quest. Grimble drank ale.\n")
        self.write(OTHER, "Smaug guards the gold. Grimble drank ale.\n")

    def write(self, rel, text):
        (self.root / rel).write_text(text, encoding="utf-8")

    def read(self, rel):
        return (self.root / rel).read_text(encoding="utf-8")

    def entity_page(self, name):
        for e in Manifest.load(self.root).entries():
            if e.kind == "entity" and (self.root / e.path).is_file():
                text = self.read(e.path)
                if f"\n# {name}\n" in text:
                    return e.path
        pytest.fail(f"no entity page for {name}: {[e.path for e in Manifest.load(self.root).entries()]}")

    def requests_for(self, sentence):
        return [r for r in self.models.extraction_model.requests if sentence in r.get("text", "")]


@pytest.fixture
def eng(tmp_path):
    s = Setup(tmp_path)
    try:
        yield s
    finally:
        s.engine.close()


def mention_line(text, quote, file_stem):
    hits = [line for line in text.split("\n")
            if line.startswith("- ") and f" {DASH} {quote} {DASH} " in line and file_stem in line]
    return hits


def test_sync_passes_deleted_mention_exclusions_to_extraction(eng):
    first = eng.engine.sync(eng.root)
    check("first sync without errors", "sync 1", (), first.errors)
    page = eng.entity_page("Grimble")
    text = eng.read(page)
    target = mention_line(text, "Grimble drank ale.", "session1")
    check("exactly one session1 'drank ale' mention on the page", page, 1, len(target))
    keep = mention_line(text, "Grimble drank ale.", "other")
    check("exactly one other.md 'drank ale' mention", page, 1, len(keep))
    (eng.root / page).write_text(text.replace(target[0] + "\n", ""), encoding="utf-8")
    # both sources change so both are re-extracted in the next sync
    eng.write(S1, "# Tavern\n\nGrimble gave the party the lantern quest. Grimble drank ale. Grimble found a key.\n")
    eng.write(OTHER, "Smaug guards the gold. Grimble drank ale. Smaug slept.\n")
    n_before = len(eng.models.extraction_model.requests)
    second = eng.engine.sync(eng.root)
    check("second sync without errors", "sync 2", (), second.errors)
    new_requests = eng.models.extraction_model.requests[n_before:]
    s1 = [r for r in new_requests if "Grimble found a key." in r.get("text", "")]
    check_true("session1 re-extracted", S1, bool(s1), "a request", new_requests)
    exclude = s1[-1].get("exclude")
    blob = json.dumps(exclude, ensure_ascii=False)
    check_true("session1 request carries the deleted association as an exclusion (S-3)", S1,
               bool(exclude) and "Grimble" in blob and "Grimble drank ale." in blob,
               "exclude naming Grimble / 'Grimble drank ale.'", s1[-1])
    other = [r for r in new_requests if "Smaug slept." in r.get("text", "")]
    check_true("other.md re-extracted", OTHER, bool(other), "a request", new_requests)
    check_true("unrelated source gets no exclusion", OTHER, not other[-1].get("exclude"), "empty/absent exclude",
               other[-1])
    text = eng.read(page)
    check("deleted Mention does not return after its source changed", page, [],
          mention_line(text, "Grimble drank ale.", "session1"))
    check("unrelated identical fact from other.md kept", page, 1, len(mention_line(text, "Grimble drank ale.", "other")))
    check("new fact of the changed source published", page, 1,
          len(mention_line(text, "Grimble found a key.", "session1")))
    status = eng.engine.status(eng.root)
    check("page no longer edited after sync", "status", (), tuple(status.scan.edited))


def test_sync_reports_structural_repair(eng):
    eng.engine.sync(eng.root)
    page = eng.entity_page("Grimble")
    text = eng.read(page)
    check_true("page has a Mentions heading", page, "## Mentions\n" in text, "heading", text)
    broken = text.replace("## Mentions\n\n", "", 1)
    (eng.root / page).write_text(broken, encoding="utf-8")
    report = eng.engine.sync(eng.root)
    check("repair sync without errors", "sync 2", (), report.errors)
    check_true("SyncReport.repaired includes the structural repair (S-8)", page, page in report.repaired,
               "page in repaired", report)
    repaired = eng.read(page)
    check_true("heading rebuilt", page, "\n## Mentions\n" in repaired, "heading", repaired)
    check("all mention lines kept", page,
          sorted(line for line in broken.split("\n") if line.startswith("- ")),
          sorted(line for line in repaired.split("\n") if line.startswith("- ")))


def test_sync_reports_unresolvable_edit_as_write_issue(eng):
    eng.engine.sync(eng.root)
    page = eng.entity_page("Grimble")
    text = eng.read(page)
    line = mention_line(text, "Grimble drank ale.", "session1")[0]
    broken = text.replace(line, line.replace(f" {DASH} ", " "), 1)
    (eng.root / page).write_bytes(broken.encode("utf-8"))
    report = eng.engine.sync(eng.root)
    check("ambiguous edit left byte-identical", page, broken.encode("utf-8"), (eng.root / page).read_bytes())
    issues = [(i.path, i.step) for i in report.errors]
    check_true("unresolved correction reported as a write issue", page, (page, "write") in issues,
               "SyncIssue(path=page, step='write')", report.errors)


def test_sync_accepts_edit_and_status_becomes_clean(eng):
    eng.engine.sync(eng.root)
    page = eng.entity_page("Grimble")
    text = eng.read(page)
    line = mention_line(text, "Grimble drank ale.", "session1")[0]
    edited = text.replace(line + "\n", "")
    (eng.root / page).write_text(edited, encoding="utf-8")
    check_true("status sees the edit", page, page in eng.engine.status(eng.root).scan.edited, "edited",
               eng.engine.status(eng.root).scan)
    report = eng.engine.sync(eng.root)
    check("sync without errors", "sync 2", (), report.errors)
    status = eng.engine.status(eng.root)
    check("no edited files after acceptance", "status", (), tuple(status.scan.edited))
    check("vault not stale after accepting the edit", "status", False, status.scan.stale)
    check_true("deleted line still absent", page, line not in eng.read(page).split("\n"), "absent", eng.read(page))

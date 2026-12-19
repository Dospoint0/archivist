"""Tests for archivist.writers (phases 1 and 2) and archivist.facts (docs/contracts/writers.md).

Fixtures live under tmp_path only; the fact store path is always under tmp_path.
"""

from __future__ import annotations

import hashlib
import os
import unicodedata
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from archivist import generated as gen, writers
from archivist.errors import ArchivistError, StateError
from archivist.facts import AliasRow, FactStore, SavedAliases, WriterState
from archivist.generated import write_generated
from archivist.scan import Manifest, scan
from archivist.types import Citation, Entity, ExtractionResult, Fact, Location

NOW = datetime(2026, 12, 8, 11, 0, 0)


# ---------------------------------------------------------------- helpers


def fact(entity, file, text="", *, heading=None, page=None, timestamp=None,
         date="2026-01-01", pos=0, kind=None):
    return Fact(
        entity=entity,
        kind=kind or ("fact" if text else "mention"),
        text=text,
        quote="q",
        source=Citation(file=file, location=Location(heading=heading, page=page, timestamp=timestamp)),
        date=date,
        position=pos,
    )


def result(file, entities, facts):
    return ExtractionResult(file=file, entities=tuple(entities), facts=tuple(facts))


def ent(name, *aliases, type="person"):
    return Entity(name=name, type=type, aliases=tuple(aliases))


def make(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def snapshot_files(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and ".archivist" not in p.parts
    }


class Vault:
    def __init__(self, tmp_path: Path, files: dict[str, str] | None = None) -> None:
        self.root = tmp_path / "Notes"
        self.root.mkdir(parents=True)
        make(self.root, files or {})
        self.store_path = tmp_path / "appdata" / "facts.json"

    def sync(self, results=(), *, statuses=None, summaries=(), model="m", drop=()):
        manifest = Manifest.load(self.root)
        store = FactStore.load(self.store_path)
        for r in results:
            store.put(r)
        for f in drop:
            store.drop(f)
        snap = writers.snapshot(self.root, manifest)
        plan = writers.plan(snap, store.results(), model=model, state=store.writer_state,
                            statuses=statuses or {}, summaries=summaries)
        report = writers.write(self.root, manifest, plan, store=store, now=NOW)
        manifest.save()
        store.save()
        self.plan = plan
        return report

    def read(self, rel: str) -> str:
        return (self.root / rel).read_text(encoding="utf-8")

    def body(self, rel: str) -> str:
        """Text after `# title` and its blank line ("" when the body is empty)."""
        lines = self.read(rel).split("\n")
        title = lines.index("---", 1) + 3
        assert lines[title].startswith("# "), lines
        return "\n".join(lines[title + 2 :])

    def header(self, rel: str) -> dict:
        lines = self.read(rel).split("\n")
        return yaml.safe_load("\n".join(lines[1 : lines.index("---", 1)]))


def check(label, expected, actual):
    assert actual == expected, f"{label}\nexpected: {expected!r}\nactual:   {actual!r}"


# ---------------------------------------------------------------- D103


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Grimble", "_Grimble.md"),
        ('a\\b/c:d*e?f"g<h>i|j#k^l[m]n', "_a-b-c-d-e-f-g-h-i-j-k-l-m-n.md"),
        ("  .Dot name. ", "_Dot name.md"),
        ("x" * 150, "_" + "x" * 100 + ".md"),
        ("line\nbreak", "_line-break.md"),
    ],
)
def test_entity_file_name(name, expected):
    check(f"entity_file_name({name!r})", expected, writers.entity_file_name(name))


def test_entity_file_name_fallback_is_stable():
    check("illegal chars only", "_---.md", writers.entity_file_name("???"))
    a = writers.entity_file_name(" . ")
    check("fallback", a, writers.entity_file_name(" . "))
    assert a.startswith("_entity-") and a.endswith(".md"), a


# ---------------------------------------------------------------- basic layout


def campaign(tmp_path):
    v = Vault(tmp_path, {
        "Campaign/S1/session1.md": "# Tavern\nGrimble gave the quest.\n",
        "Campaign/S2/session2.md": "Grimble died.\n",
        "Campaign/Grimble.md": "my own note\n",
    })
    rs = [
        result("Campaign/S1/session1.md", [ent("Grimble", "the gnome")],
               [fact("Grimble", "Campaign/S1/session1.md", "Grimble gave the party the quest.",
                     heading="Tavern", date="2026-01-01")]),
        result("Campaign/S2/session2.md", [ent("grimble")],
               [fact("grimble", "Campaign/S2/session2.md", "Grimble died.", date="2026-02-01")]),
    ]
    return v, rs


def test_entity_page_layout(tmp_path):
    v, rs = campaign(tmp_path)
    report = v.sync(rs, statuses={"entity:grimble": "Dead."})
    check("errors", (), report.errors)
    expected = (
        "---\narchivist: entity\nmodel: m\naliases:\n  - the gnome\n"
        "generated: 2026-12-08T11:00:00Z\n---\n"
        "<!-- App-owned file. You may correct it; your corrections are kept, "
        "but the app may rewrite other parts. -->\n\n# Grimble\n\n"
        "**Status:** Dead.\n\n"
        "Your note: [[Campaign/Grimble.md|Grimble]]\n\n"
        "## Mentions\n\n"
        "- 2026-01-01 — Grimble gave the party the quest. — "
        "[[Campaign/S1/session1.md#Tavern|session1 › Tavern]]\n"
        "- 2026-02-01 — Grimble died. — [[Campaign/S2/session2.md|session2]]\n"
    )
    check("entity page (D95 lowest common folder, D96 layout)", expected,
          v.read("Campaign/_Grimble.md"))


def test_companions_folder_summaries_and_aliases(tmp_path):
    v, rs = campaign(tmp_path)
    v.sync(rs, summaries=[writers.FolderSummary(folder="Campaign", text="The campaign.", model="sm")])
    check("link companion body", "## Entities\n\n- [[Campaign/_Grimble|Grimble]]\n",
          v.body("Campaign/S1/session1.md.md"))
    check("companion header", {"archivist": "companion", "source": "session1.md",
                               "source_hash": "sha256:" + hashlib.sha256(
                                   b"# Tavern\nGrimble gave the quest.\n").hexdigest(),
                               "model": "m", "generated": v.header("Campaign/S1/session1.md.md")["generated"]},
          v.header("Campaign/S1/session1.md.md"))
    check("companion without entities", "", v.body("Campaign/Grimble.md.md"))
    check("folder summary", "The campaign.\n\n## Contents\n\n- [[Campaign/Grimble.md|Grimble]]\n"
          "- [[Campaign/S1/S1|S1]]\n- [[Campaign/S2/S2|S2]]\n", v.body("Campaign/Campaign.md"))
    check("folder summary model", "sm", v.header("Campaign/Campaign.md")["model"])
    check("root summary (S-9)", "## Contents\n\n- [[Campaign/Campaign|Campaign]]\n", v.body("Notes.md"))
    aliases = v.read("Campaign/_aliases.md")
    check("D100 comment replaces the warning and precedes the title",
          "<!-- You may edit this file to correct aliases. -->\n\n# Aliases\n\n- Grimble: the gnome\n",
          aliases.split("\n---\n", 1)[1])
    check("no aliases file where no entity page", False, (v.root / "Campaign/S1/_aliases.md").exists())


def test_rerun_is_idempotent_and_user_files_untouched(tmp_path):
    v, rs = campaign(tmp_path)
    users = {k: v2 for k, v2 in snapshot_files(v.root).items()}
    v.sync(rs)
    after_first = snapshot_files(v.root)
    for path, data in users.items():
        check(f"user file {path}", data, after_first[path])
    report = v.sync()
    check("removed on rerun", (), report.removed)
    check("files on rerun", after_first, snapshot_files(v.root))
    sr = scan(v.root, state_path=v.store_path.parent / "state.json")
    check("nothing edited/missing/orphaned", ((), (), ()), (sr.edited, sr.missing, sr.orphaned))


def test_txt_note_gets_companion_and_hidden_is_skipped(tmp_path):
    v = Vault(tmp_path, {"a.txt": "hello", ".hidden/b.md": "x", "c.pdf": "%PDF"})
    v.sync()
    check("txt companion", True, (v.root / "a.txt.md").exists())
    check("no companion for pdf from writers", False, (v.root / "c.pdf.md").exists())
    check("hidden skipped", False, (v.root / ".hidden/b.md.md").exists())
    check("root contents", "## Contents\n\n- [[a.txt|a.txt]]\n- [[c.pdf|c.pdf]]\n", v.body("Notes.md"))


# ---------------------------------------------------------------- mention order (D89, D90, D96)


def test_mention_order_dedup_and_anchors(tmp_path):
    v = Vault(tmp_path, {"file10.md": "x", "file2.md": "x", "doc.pdf": "x", "talk.m4a": "x"})
    rs = [
        result("file10.md", [ent("Bob")], [fact("Bob", "file10.md", "B10.", date="2026-01-01")]),
        result("file2.md", [ent("Bob")], [
            fact("Bob", "file2.md", "", date="2026-01-01", pos=0),
            fact("Bob", "file2.md", "Second.", date="2026-01-01", pos=9),
            fact("Bob", "file2.md", "First.", date="2026-01-01", pos=3),
            fact("Bob", "file2.md", "First.", date="2026-01-01", pos=3),
        ]),
    ]
    v.sync(rs)
    body = v.body("_Bob.md")
    expected = (
        "## Mentions\n\n"
        "- 2026-01-01 — First. — [[file2.md|file2]]\n"
        "- 2026-01-01 — Second. — [[file2.md|file2]]\n"
        "- 2026-01-01 — B10. — [[file10.md|file10]]\n"
    )
    check("natural path sort, position, dedup, bare mention dropped", expected, body)


def test_bare_mention_and_location_anchors(tmp_path):
    v = Vault(tmp_path, {"n.md": "x"})
    rs = [result("n.md", [ent("Ann")], [
        fact("Ann", "n.md", "", date="2026-03-01"),
        fact("Ann", "n.md", "At page.", page=3, date="2026-01-01"),
        fact("Ann", "n.md", "At time.", timestamp="00:12:31", date="2026-02-01"),
        fact("Ann", "n.md", "Odd.", heading="A #^| b [c]", date="2026-02-02"),
    ])]
    v.sync(rs)
    check("anchors", "## Mentions\n\n"
          "- 2026-01-01 — At page. — [[n.md#Page 3|n › Page 3]]\n"
          "- 2026-02-01 — At time. — [[n.md#00:12:31|n › 00:12:31]]\n"
          "- 2026-02-02 — Odd. — [n › A b c](<n.md#A%20%23%5E%7C%20b%20%5Bc%5D>)\n", v.body("_Ann.md"))
    v2 = Vault(tmp_path / "two", {"n.md": "x"})
    v2.sync([result("n.md", [ent("Ann")], [fact("Ann", "n.md", "")])])
    check("bare mention", "## Mentions\n\n- 2026-01-01 — mentioned — [[n.md|n]]\n", v2.body("_Ann.md"))


# ---------------------------------------------------------------- merging (D91)


def test_alias_merges_entities(tmp_path):
    v = Vault(tmp_path, {"a.md": "x", "b.md": "x"})
    rs = [
        result("a.md", [ent("Grimble", "the Gnome")], [fact("Grimble", "a.md", "One.", date="2026-01-01")]),
        result("b.md", [ent("THE GNOME")], [fact("THE GNOME", "b.md", "Two.", date="2026-01-02")]),
    ]
    v.sync(rs)
    check("one page", ["_Grimble.md"], sorted(p.name for p in v.root.glob("_*.md") if p.name != "_aliases.md"))
    ents = writers.resolve_entities(writers.snapshot(v.root, Manifest.load(v.root)), FactStore.load(v.store_path).results(),
                                    state=FactStore.load(v.store_path).writer_state)
    check("resolved", [("entity:grimble", "Grimble", ("the Gnome",), "person")],
          [(e.identity, e.name, e.aliases, e.type) for e in ents])
    check("facts renamed", {"Grimble"}, {f.entity for f in ents[0].facts})


# ---------------------------------------------------------------- D95 moves, D102 removals


def test_page_moves_up_and_old_page_removed(tmp_path):
    v = Vault(tmp_path, {"A/x.md": "x", "B/y.md": "y"})
    v.sync([result("A/x.md", [ent("Zed")], [fact("Zed", "A/x.md", "In A.")])])
    check("page in A", True, (v.root / "A/_Zed.md").exists())
    report = v.sync([result("B/y.md", [ent("Zed")], [fact("Zed", "B/y.md", "In B.")])])
    check("moved to root", True, (v.root / "_Zed.md").exists())
    check("old page removed", False, (v.root / "A/_Zed.md").exists())
    check("old aliases removed", False, (v.root / "A/_aliases.md").exists())
    assert "A/_Zed.md" in report.removed, report
    check("companion link updated", "## Entities\n\n- [[_Zed|Zed]]\n", v.body("A/x.md.md"))
    check("manifest", None, Manifest.load(v.root).get("A/_Zed.md"))


def test_deleted_note_removes_mentions_and_empty_pages(tmp_path):
    v = Vault(tmp_path, {"a.md": "x", "b.md": "y"})
    v.sync([
        result("a.md", [ent("Ann"), ent("Bo")], [fact("Ann", "a.md", "A1."), fact("Bo", "a.md", "B1.")]),
        result("b.md", [ent("Ann")], [fact("Ann", "b.md", "A2.", date="2026-01-02")]),
    ])
    (v.root / "a.md").unlink()
    report = v.sync()  # the stale result for a.md is still in the store: ignored (not live)
    check("Bo page removed", False, (v.root / "_Bo.md").exists())
    check("companion of deleted note removed", False, (v.root / "a.md.md").exists())
    check("Ann keeps only b", "## Mentions\n\n- 2026-01-02 — A2. — [[b.md|b]]\n", v.body("_Ann.md"))
    assert {"_Bo.md", "a.md.md"} <= set(report.removed), report


# ---------------------------------------------------------------- D60 collisions, D14


def test_collision_with_user_underscore_file(tmp_path):
    v = Vault(tmp_path, {"_Grimble.md": "user!", "n.md": "x"})
    v.sync([result("n.md", [ent("Grimble")], [fact("Grimble", "n.md", "F.")])])
    check("user file untouched", "user!", v.read("_Grimble.md"))
    check("page at __", True, (v.root / "__Grimble.md").exists())
    check("link to actual name", "## Entities\n\n- [[__Grimble|Grimble]]\n", v.body("n.md.md"))


def test_folder_summary_fallbacks(tmp_path):
    v = Vault(tmp_path, {"C/C.md": "u1", "C/_C.md": "u2", "D/D.md": "u3"})
    v.sync()
    check("both taken -> __C.md", True, (v.root / "C/__C.md").exists())
    check("taken -> _D.md", True, (v.root / "D/_D.md").exists())
    check("parent links to actual", "## Contents\n\n- [[C/__C|C]]\n- [[D/_D|D]]\n", v.body("Notes.md"))
    check("user files", ("u1", "u2", "u3"), (v.read("C/C.md"), v.read("C/_C.md"), v.read("D/D.md")))


def test_same_sanitized_name_never_overwrites_other_identity(tmp_path):
    v = Vault(tmp_path, {"n.md": "x", "m.md": "y", "k.md": "z"})
    v.sync([
        result("n.md", [ent("AC/DC")], [fact("AC/DC", "n.md", "One.")]),
        result("m.md", [ent("AC:DC")], [fact("AC:DC", "m.md", "Two.")]),
    ])
    first, second = v.read("_AC-DC.md"), v.read("__AC-DC.md")
    assert "One." in first and "Two." in second, (first, second)
    # The first identity disappears, a third appears with the same file name.
    report = v.sync([
        result("n.md", [], []),
        result("k.md", [ent("AC*DC")], [fact("AC*DC", "k.md", "Three.")]),
    ])
    check("second identity keeps its page", second, v.read("__AC-DC.md"))
    # The freed name is still taken while it is being removed, so the new identity goes on.
    check("old page removed", False, (v.root / "_AC-DC.md").exists())
    assert "Three." in v.read("___AC-DC.md"), report
    check("errors", (), report.errors)


# ---------------------------------------------------------------- edited files (phase 1)


def test_edited_entity_page_kept_and_reported(tmp_path):
    v = Vault(tmp_path, {"n.md": "x"})
    v.sync([result("n.md", [ent("Ann")], [fact("Ann", "n.md", "One.")])])
    edited = v.read("_Ann.md").replace("One.", "One (fixed).")
    (v.root / "_Ann.md").write_text(edited, encoding="utf-8")
    report = v.sync([result("n.md", [ent("Ann")], [fact("Ann", "n.md", "Two.")])])
    check("edited page untouched", edited, v.read("_Ann.md"))
    check("kept_edited", ("_Ann.md",), report.kept_edited)
    (v.root / "n.md").unlink()
    report = v.sync()
    check("edited page not removed", edited, v.read("_Ann.md"))
    assert "_Ann.md" in report.kept_edited, report


def test_missing_generated_file_recreated(tmp_path):
    v, rs = campaign(tmp_path)
    v.sync(rs)
    before = v.read("Campaign/_Grimble.md")
    (v.root / "Campaign/_Grimble.md").unlink()
    v.sync()
    check("recreated (D59)", before, v.read("Campaign/_Grimble.md"))


# ---------------------------------------------------------------- _aliases.md (D100, D101)


def test_edited_aliases_file_is_authoritative(tmp_path):
    v = Vault(tmp_path, {"a.md": "x", "b.md": "y"})
    rs = [
        result("a.md", [ent("Grimble", "the gnome", "Grim")], [fact("Grimble", "a.md", "G.")]),
        result("b.md", [ent("Bob")], [fact("Bob", "b.md", "B.")]),
    ]
    v.sync(rs)
    check("aliases", "- Grimble: Grim, the gnome\n", v.body("_aliases.md"))
    # User moves "the gnome" to Bob and deletes "Grim".
    text = v.read("_aliases.md").replace("- Grimble: Grim, the gnome", "- Grimble:\n- Bob: the gnome")
    (v.root / "_aliases.md").write_text(text, encoding="utf-8")
    report = v.sync([
        result("a.md", [ent("Grimble", "the gnome", "Grim", "Gnome King")], [fact("Grimble", "a.md", "G.")]),
    ])
    check("aliases file never rewritten", text, v.read("_aliases.md"))
    check("Bob aliases", ["the gnome"], v.header("_Bob.md").get("aliases"))
    check("Grimble aliases: deleted alias gone, new one pending", ["Gnome King"],
          v.header("_Grimble.md").get("aliases"))
    check("pending", (writers.PendingAlias(file="_aliases.md", entity="Grimble", alias="Gnome King"),),
          report.pending_aliases)
    assert "_aliases.md" in report.kept_edited, report


def test_aliases_file_removed_when_folder_has_no_pages(tmp_path):
    v = Vault(tmp_path, {"A/n.md": "x"})
    v.sync([result("A/n.md", [ent("Ann")], [fact("Ann", "A/n.md", "x.")])])
    check("aliases exists", True, (v.root / "A/_aliases.md").exists())
    v.sync([result("A/n.md", [], [])])
    check("aliases removed", False, (v.root / "A/_aliases.md").exists())
    check("page removed", False, (v.root / "A/_Ann.md").exists())


# ---------------------------------------------------------------- converter companions


def test_converter_companion_body_preserved_and_entities_added(tmp_path):
    v = Vault(tmp_path, {"talk.m4a": "audio"})
    manifest = Manifest.load(v.root)
    body = "[00:00:01] Hello Grimble.\n[00:00:05] Bye."
    write_generated(v.root, manifest, path="talk.m4a.md", kind="companion", title="talk.m4a",
                    body=body, model="whisper", sources=("talk.m4a",),
                    source_hash="sha256:" + "a" * 64, extra={"language": "en"}, generated=NOW)
    manifest.save()
    rs = [result("talk.m4a.md", [ent("Grimble")],
                 [fact("Grimble", "talk.m4a.md", "Greeted.", timestamp="00:00:01")])]
    v.sync(rs)
    check("companion body", body + "\n\n## Entities\n\n- [[_Grimble|Grimble]]\n", v.body("talk.m4a.md"))
    header = v.header("talk.m4a.md")
    check("header kept", ("whisper", "en", "sha256:" + "a" * 64),
          (header["model"], header["language"], header["source_hash"]))
    check("audio citation", "## Mentions\n\n- 2026-01-01 — Greeted. — "
          "[[talk.m4a.md#00:00:01|talk.m4a › 00:00:01]]\n", v.body("_Grimble.md"))
    v.sync([result("talk.m4a.md", [], [])])
    check("section removed again", body + "\n", v.body("talk.m4a.md"))
    check("converter companion kept", True, (v.root / "talk.m4a.md").exists())


def test_orphaned_converter_companion_removed(tmp_path):
    v = Vault(tmp_path, {"doc.pdf": "pdf"})
    manifest = Manifest.load(v.root)
    write_generated(v.root, manifest, path="doc.pdf.md", kind="companion", title="doc.pdf",
                    body="## Page 1", model="PyMuPDF", sources=("doc.pdf",),
                    source_hash="sha256:" + "b" * 64, generated=NOW)
    manifest.save()
    (v.root / "doc.pdf").unlink()
    report = v.sync()
    check("removed", ("doc.pdf.md",), report.removed)


# ---------------------------------------------------------------- state carried forward (S-6)


def test_saved_status_and_summary_kept_when_not_given(tmp_path):
    v = Vault(tmp_path, {"n.md": "x"})
    rs = [result("n.md", [ent("Ann")], [fact("Ann", "n.md", "x.")])]
    v.sync(rs, statuses={"entity:ann": "Alive."},
           summaries=[writers.FolderSummary(folder="", text="Root notes.", model="sm")])
    v.sync()
    assert v.body("_Ann.md").startswith("**Status:** Alive.\n"), v.body("_Ann.md")
    assert v.body("Notes.md").startswith("Root notes.\n\n## Contents"), v.body("Notes.md")


def test_plan_is_pure_and_typed(tmp_path):
    v, rs = campaign(tmp_path)
    before = snapshot_files(v.root)
    snap = writers.snapshot(v.root, Manifest.load(v.root))
    p1 = writers.plan(snap, rs, model="m")
    p2 = writers.plan(snap, list(reversed(rs)), model="m")
    check("deterministic", p1, p2)
    check("no writes", before, snapshot_files(v.root))
    kinds = [f.kind for f in p1.files]
    check("write order", sorted(kinds, key=["aliases", "entity", "folder_summary", "companion"].index), kinds)
    with pytest.raises(Exception):
        writers.FolderSummary(folder="", text="x")  # missing model


# ---------------------------------------------------------------- fact store (P-126)


def test_fact_store_roundtrip(tmp_path):
    path = tmp_path / "s" / "facts.json"
    store = FactStore.load(path)
    check("empty", (), store.results())
    r1 = result("b.md", [ent("X")], [fact("X", "b.md", "t.")])
    r2 = result("a.md", [], [])
    store.put(r1)
    store.put(r2)
    store.writer_state = WriterState(aliases=(SavedAliases(path="_aliases.md",
                                                           rows=(AliasRow(name="X", aliases=("Y",)),)),))
    store.save()
    again = FactStore.load(path)
    check("results sorted", (r2, r1), again.results())
    check("state", store.writer_state, again.writer_state)
    again.retain(["a.md"])
    check("retain", (r2,), again.results())
    again.drop("a.md")
    again.drop("missing.md")
    check("drop", (), again.results())


@pytest.mark.parametrize("content", [b"{", b'{"version": 2, "results": [], "writer": {}}', b"[]",
                                     b'{"version": 1, "results": [{"file": ""}], "writer": {}}'])
def test_fact_store_corrupt(tmp_path, content):
    path = tmp_path / "facts.json"
    path.write_bytes(content)
    with pytest.raises(StateError):
        FactStore.load(path)


def test_your_note_links_sorted_by_plain_path_order(tmp_path):
    v = Vault(tmp_path, {"grimble.md": "a", "Notes/Grim.md": "b", "Grimble.txt": "c",
                         "Grimbles.md": "d", "n.md": "x"})
    v.sync([result("n.md", [ent("Grimble", "Grim")], [fact("Grimble", "n.md", "F.")])])
    line = next(l for l in v.body("_Grimble.md").split("\n") if l.startswith("Your note:"))
    check("D98 matches in P-3 order",
          "Your note: [[Grimble.txt|Grimble.txt]], [[Notes/Grim.md|Grim]], [[grimble.md|grimble]]",
          line)


# ---------------------------------------------------------------- Phase-1 review regressions


def test_companion_and_summary_use_physical_nfd_parent(tmp_path):
    logical = "Café"
    physical = unicodedata.normalize("NFD", logical)
    v = Vault(tmp_path, {f"{physical}/n.md": "source"})
    if physical not in {f.name for f in v.root.iterdir()}:
        pytest.skip("filesystem does not preserve NFD spelling")
    r = result(f"{logical}/n.md", [ent("Ann")], [fact("Ann", f"{logical}/n.md", "F.")])

    report = v.sync([r])
    check("NFD writes", (), report.errors)
    check("no NFC sibling", {physical}, {p.name for p in v.root.iterdir() if p.name != ".archivist" and p.is_dir()})
    check("physical companions and pages",
          {"n.md", "n.md.md", "Café.md", "_Ann.md", "_aliases.md"},
          {unicodedata.normalize("NFC", p.name) for p in (v.root / physical).iterdir()})
    check("NFC manifest path", (f"{logical}/n.md",),
          Manifest.load(v.root).get(f"{logical}/n.md.md").sources)
    check("physical citation", f"[[{physical}/n.md|n]]" in v.body(f"{physical}/_Ann.md"), True)
    check("physical parent link", f"- [[{physical}/Café|Café]]" in v.body("Notes.md"), True)

    (v.root / physical / "n.md").unlink()
    report = v.sync()
    check("stale NFD files removed", {f"{logical}/n.md.md", f"{logical}/_Ann.md", f"{logical}/_aliases.md"},
          set(report.removed))
    check("remaining file in the original parent", ["Café.md"],
          [unicodedata.normalize("NFC", p.name) for p in (v.root / physical).iterdir()])


def test_exact_names_win_over_unicode_lookalikes(tmp_path):
    logical = "Café"
    physical = unicodedata.normalize("NFD", logical)
    v = Vault(tmp_path, {f"{logical}/exact.md": "source", f"{physical}/other.md": "lookalike"})
    if not {logical, physical} <= {p.name for p in v.root.iterdir()}:
        pytest.skip("filesystem does not support separate Unicode spellings")
    v.sync([result(f"{logical}/exact.md", [ent(logical)], [fact(logical, f"{logical}/exact.md", "First.")])])
    lookalike = f"{logical}/_{physical}.md"
    make(v.root, {lookalike: "user file"})
    m = Manifest.load(v.root)
    snap = writers.snapshot(v.root, m)
    check("exact folder takes precedence", (f"{logical}/exact.md",), snap.sources)
    check("exact generated file takes precedence", ((), ()), (snap.edited, snap.missing))
    report = v.sync([result(f"{logical}/exact.md", [ent(logical)], [fact(logical, f"{logical}/exact.md", "Second.")])])
    check("no edit on the generated page", (), report.kept_edited)
    assert "Second." in v.body(f"{logical}/_{logical}.md")
    check("lookalikes untouched", ("user file", "lookalike"), (v.read(lookalike), v.read(f"{physical}/other.md")))


def test_root_summary_uses_resolved_vault_name(tmp_path):
    v = Vault(tmp_path)
    alias = tmp_path / "Alias"
    alias.symlink_to(v.root, target_is_directory=True)
    m = Manifest.load(v.root)
    snap = writers.snapshot(alias, m)
    check("actual root name", "Notes", snap.root_name)
    report = writers.write(alias, m, writers.plan(snap, (), model="m"), now=NOW)
    check("root output name", ("Notes.md",), report.written)


def test_parent_replaced_with_symlink_after_planning_is_not_followed(tmp_path):
    v = Vault(tmp_path, {"A/n.md": "source"})
    outside = tmp_path / "sibling-fixture"
    outside.mkdir()
    make(outside, {"n.md": "different source"})
    static = v.root / "static"
    static.symlink_to(outside, target_is_directory=True)
    (v.root / "linked.md").symlink_to(outside / "n.md")
    m = Manifest.load(v.root)
    snap = writers.snapshot(v.root, m)
    check("ignored initial symlinks", ("A/n.md",), snap.sources)
    plan = writers.plan(snap, (), model="m")
    (v.root / "A").rename(tmp_path / "moved-fixture")
    (v.root / "A").symlink_to(outside, target_is_directory=True)
    original = snapshot_files(outside)

    report = writers.write(v.root, m, plan, now=NOW)
    check("no writes in replaced parent", ("Notes.md",), report.written)
    check("report both refused writes", {"A/A.md", "A/n.md.md"}, {error.path for error in report.errors})
    check("sibling fixture untouched", original, snapshot_files(outside))


@pytest.mark.skipif(os.name == "nt", reason="fixture contains Windows-illegal names")
def test_nonportable_names_get_outputs_and_literal_links(tmp_path):
    note = "Q?/A#^|[B].md"
    name = "A#^|[B]"
    v = Vault(tmp_path, {note: "source"})
    r = result(note, [ent(name)], [fact(name, note, "F.", heading="The Hall")])
    report = v.sync([r])
    check("writes", (), report.errors)
    check("portable output basenames in the original parent",
          {"Q?/Q-.md", "Q?/A----B-.md.md", "Q?/_A----B-.md", "Q?/_aliases.md", "Notes.md"},
          set(report.written))
    check("original source unchanged", "source", v.read(note))
    check("root link encodes exact folder", "## Contents\n\n- [Q?](<Q%3F/Q-.md>)\n", v.body("Notes.md"))
    body = v.body("Q?/_A----B-.md")
    assert "Your note: [A#^ B](<A%23%5E%7C%5BB%5D.md>)" in body
    assert "[A#^ B › The Hall](<A%23%5E%7C%5BB%5D.md#The%20Hall>)" in body
    assert "[A#^ B](<A%23%5E%7C%5BB%5D.md>)" in v.body("Q?/Q-.md")
    check("actual generated page link", "## Entities\n\n- [A#^ B](<_A----B-.md>)\n", v.body("Q?/A----B-.md.md"))
    check("manifest companion maps to original source", (note,),
          Manifest.load(v.root).get("Q?/A----B-.md.md").sources)
    after = snapshot_files(v.root)
    check("idempotent", (), v.sync().errors)
    check("nothing changes on rerun", after, snapshot_files(v.root))


@pytest.mark.parametrize("existing_second", [False, True])
@pytest.mark.parametrize("folder", ["Ordinary", "Q#"])
def test_racing_entity_fallback_does_not_take_another_planned_page(tmp_path, existing_second, folder):
    first_note = f"{folder}/a.md"
    second_note = f"{folder}/b.md"
    first_path = f"{folder}/_AC-DC.md"
    second_path = f"{folder}/__AC-DC.md"
    fallback = f"{folder}/___AC-DC.md"
    v = Vault(tmp_path, {first_note: "a", second_note: "b"})
    first = result(first_note, [ent("AC*DC")], [fact("AC*DC", first_note, "First entity.")])
    second = result(second_note, [ent("AC:DC")], [fact("AC:DC", second_note, "Second entity.")])
    state = WriterState()
    if existing_second:
        make(v.root, {first_path: "initial collision"})
        state = v.sync([second]).state
        (v.root / first_path).unlink()
    m = Manifest.load(v.root)
    plan = writers.plan(writers.snapshot(v.root, m), [first, second], model="m", state=state)
    check("planned names", [first_path, second_path], [f.requested_path for f in plan.files if f.kind == "entity"])

    make(v.root, {first_path: "user won the race"})
    if existing_second:
        (v.root / second_path).unlink()
    report = writers.write(v.root, m, plan, now=NOW)
    check("race writes", (), report.errors)
    check("user path untouched", "user won the race", v.read(first_path))
    check("published paths", {fallback, second_path}, {e.path for e in report.state.entities})
    assert "First entity." in v.body(fallback)
    assert "Second entity." in v.body(second_path)
    if folder == "Ordinary":
        links = ("[[Ordinary/___AC-DC|AC*DC]]", "[[Ordinary/__AC-DC|AC:DC]]")
    else:
        links = (r"[AC\*DC](<___AC-DC.md>)", "[AC:DC](<__AC-DC.md>)")
    check("links after race", tuple(f"## Entities\n\n- {link}\n" for link in links),
          (v.body(first_note + ".md"), v.body(second_note + ".md")))


def test_display_spelling_uses_earliest_mention_not_extraction_order(tmp_path):
    v = Vault(tmp_path, {"a.md": "a", "b.md": "b"})
    results = [
        result("a.md", [ent("Celeste")], [fact("Celeste", "a.md", "Later.", date="2026-01-03")]),
        result("b.md", [ent("cElEsTe")], [
            fact("CELESTE", "b.md", date="2026-01-01"),
            fact("Celeste", "b.md", "A fact.", date="2026-01-02"),
        ]),
    ]
    report = v.sync(results)
    check("earliest mention survives as display even when omitted from Mentions", ("CELESTE", "_CELESTE.md"),
          (report.state.entities[0].name, report.state.entities[0].path))
    assert "# CELESTE\n" in v.read("_CELESTE.md")


def test_failed_entity_relocation_preserves_page_state_and_source_attribution(tmp_path, monkeypatch):
    note = "Q#/a.md"
    audio = "B/talk.m4a"
    converted = audio + ".md"
    old_path = "Q#/_Ann.md"
    v = Vault(tmp_path, {note: "note", audio: "audio fixture"})
    original = result(note, [ent("Ann")], [fact("Ann", note, "In the note.")])
    previous = v.sync([original], statuses={"entity:ann": "Prior status."}).state.entities[0]
    old_page = v.read(old_path)
    manifest = Manifest.load(v.root)
    write_generated(v.root, manifest, path=converted, kind="companion", title="talk.m4a",
                    model="test", body="Transcript", sources=(audio,), source_hash="sha256:" + "a" * 64)
    manifest.save()
    addition = result(converted, [ent("Ann")], [fact("Ann", converted, "In audio.")])
    publish = writers.write_generated

    def fail_relocation(*args, **kwargs):
        if kwargs["path"] == "_Ann.md":
            raise OSError("fixture refused new entity page")
        return publish(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(writers, "write_generated", fail_relocation)
        report = v.sync([addition], statuses={"entity:ann": "New status."})

    check("failed move reports both original sources", (
        writers.WriteProblem(path="_Ann.md", message="fixture refused new entity page", sources=(audio, note)),
    ), report.errors)
    check("previous state retained", (previous,), report.state.entities)
    check("fact store keeps previous state", (previous,), FactStore.load(v.store_path).writer_state.entities)
    check("old page untouched", old_page, v.read(old_path))
    assert old_path not in report.removed
    assert not (v.root / "_Ann.md").exists()
    assert "- [Ann](<_Ann.md>)" in v.body(note + ".md")
    assert "- [Ann](<../Q%23/_Ann.md>)" in v.body(converted)

    retry = v.sync(statuses={"entity:ann": "New status."})
    check("retry succeeds", (), retry.errors)
    check("retry publishes replacement", "_Ann.md", retry.state.entities[0].path)
    assert old_path in retry.removed
    assert "- [[_Ann|Ann]]" in v.body(converted)
    check("converter section rewritten without duplication", 1, v.body(converted).count("## Entities"))


@pytest.mark.parametrize("change", ["retarget_symlink", "replace_same_path"])
def test_writer_plan_rejects_root_rebinding(tmp_path, change):
    v = Vault(tmp_path, {"n.md": "initial"})
    other = tmp_path / "sibling-fixture"
    other.mkdir()
    make(other, {"n.md": "other"})
    supplied = v.root
    if change == "retarget_symlink":
        supplied = tmp_path / "Alias"
        supplied.symlink_to(v.root, target_is_directory=True)
    m = Manifest.load(supplied)
    plan = writers.plan(writers.snapshot(supplied, m), (), model="m")

    if change == "retarget_symlink":
        supplied.unlink()
        supplied.symlink_to(other, target_is_directory=True)
    else:
        supplied.rename(tmp_path / "displaced-fixture")
        other.rename(supplied)
        other = supplied
    with pytest.raises(ArchivistError, match="root changed"):
        writers.write(supplied, m, plan, now=NOW)
    check("no writes through the stale root binding", {"n.md": b"other"}, snapshot_files(other))
    check("manifest not changed", (), m.entries())


@pytest.mark.parametrize("occupant", ["symlink", "directory"])
@pytest.mark.parametrize("after_plan", [False, True])
def test_occupied_owned_basename_gets_safe_fallback(tmp_path, occupant, after_plan):
    v = Vault(tmp_path, {"n.md": "original"})
    v.sync()
    path = v.root / "n.md.md"
    outside = tmp_path / "sibling-file"
    outside.write_text("untouched", encoding="utf-8")
    m = Manifest.load(v.root)

    def occupy():
        path.unlink()
        if occupant == "symlink":
            path.symlink_to(outside)
        else:
            path.mkdir()

    if not after_plan:
        occupy()
    plan = writers.plan(writers.snapshot(v.root, m), (), model="m")
    if after_plan:
        occupy()
    report = writers.write(v.root, m, plan, now=NOW)
    check("occupied path is not an edited output", ((), ()), (report.errors, report.kept_edited))
    assert "_n.md.md" in report.written and m.get("n.md.md") is None
    assert path.is_symlink() if occupant == "symlink" else path.is_dir()
    check("link destination untouched", "untouched", outside.read_text(encoding="utf-8"))


def test_stale_owned_file_replaced_during_hash_is_not_unlinked(tmp_path, monkeypatch):
    v = Vault(tmp_path, {"n.md": "original"})
    v.sync()
    (v.root / "n.md").unlink()
    old = v.root / "n.md.md"
    replacement = v.root / "replacement.fixture"
    replacement.write_text("user bytes", encoding="utf-8")
    m = Manifest.load(v.root)
    plan = writers.plan(writers.snapshot(v.root, m), (), model="m")
    digest = gen.hashlib.file_digest

    def replace_during_hash(file, *args, **kwargs):
        hashed = digest(file, *args, **kwargs)
        replacement.replace(old)
        return hashed

    with monkeypatch.context() as mp:
        mp.setattr(gen.hashlib, "file_digest", replace_during_hash)
        report = writers.write(v.root, m, plan, now=NOW)
    check("replacement kept", "user bytes", v.read("n.md.md"))
    check("replacement not reported removed", ((), ("n.md.md",)), (report.removed, report.kept_edited))


@pytest.mark.skipif(os.name != "posix", reason="requires directory-fd stale cleanup")
def test_stale_name_absent_at_probe_does_not_unlink_new_file(tmp_path, monkeypatch):
    v = Vault(tmp_path, {"n.md": "original"})
    v.sync()
    (v.root / "n.md").unlink()
    (v.root / "n.md.md").unlink()
    m = Manifest.load(v.root)
    plan = writers.plan(writers.snapshot(v.root, m), (), model="m")
    listdir = gen.os.listdir
    raced = False

    def appear_after_probe(parent):
        nonlocal raced
        names = listdir(parent)
        if isinstance(parent, int) and not raced:
            raced = True
            (v.root / "n.md.md").write_text("new user file", encoding="utf-8")
        return names

    with monkeypatch.context() as mp:
        mp.setattr(gen.os, "listdir", appear_after_probe)
        report = writers.write(v.root, m, plan, now=NOW)
    assert raced
    check("only stale manifest row removed", (("n.md.md",), None), (report.removed, m.get("n.md.md")))
    check("new file untouched", "new user file", v.read("n.md.md"))


def test_failed_merge_protects_all_prior_pages_and_converter_bullets(tmp_path, monkeypatch):
    v = Vault(tmp_path, {"A/n.md": "a", "B/talk.m4a": "audio"})
    m = Manifest.load(v.root)
    audio = "B/talk.m4a"
    converted = audio + ".md"
    converter_body = "## Transcript\n\n- [[_Ann|Ann]]\n\nA literal outline bullet, not a writer link."
    write_generated(v.root, m, path=converted, kind="companion", title="talk.m4a",
                    body=converter_body, model="test", sources=(audio,), source_hash="sha256:" + "a" * 64)
    m.save()
    initial = v.sync([
        result("A/n.md", [ent("Ann")], [fact("Ann", "A/n.md", "A mention.")]),
        result(converted, [ent("Bex")], [fact("Bex", converted, "B mention.")]),
    ], statuses={"entity:ann": "Ann's state.", "entity:bex": "Bex's state."})
    prior_pages = {s.path: v.read(s.path) for s in initial.state.entities}
    merged = result("A/n.md", [ent("Ann", "Bex")], [fact("Ann", "A/n.md", "A mention.")])
    write = writers.write_generated

    def refuse_merged_page(*args, **kwargs):
        if kwargs["path"] == "_Ann.md":
            raise OSError("fixture refused merged page")
        return write(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(writers, "write_generated", refuse_merged_page)
        failed = v.sync([merged])
    check("complete prior entity state restored", initial.state.entities, failed.state.entities)
    check("both pages preserved", prior_pages, {path: v.read(path) for path in prior_pages})
    check("all contributing sources surfaced", ("A/n.md", audio), failed.errors[0].sources)
    check("converter's identical bullet untouched", converter_body + "\n", v.body(converted))
    assert not set(prior_pages).intersection(failed.removed)
    assert not (v.root / "_Ann.md").exists()
    retry = v.sync()
    check("retry merges successfully", ((), ("_Ann.md",)), (retry.errors, tuple(s.path for s in retry.state.entities)))
    assert set(prior_pages) <= set(retry.removed)


@pytest.mark.skipif(os.name != "posix", reason="literal backslash is a POSIX name component")
def test_literal_posix_backslash_parent_and_note_get_outputs(tmp_path):
    folder = r"Case\Folder"
    note = folder + r"/n\m.md"
    v = Vault(tmp_path, {note: "original"})
    report = v.sync([result(note, [ent("Ann")], [fact("Ann", note, "A fact.")])])
    check("no write failures", (), report.errors)
    expected = {f"{folder}/Case-Folder.md", f"{folder}/n-m.md.md", f"{folder}/_aliases.md",
                f"{folder}/_Ann.md", "Notes.md"}
    check("literal parent spelling", expected, set(report.written))
    assert r"[Case\\Folder](<Case%5CFolder/Case-Folder.md>)" in v.body("Notes.md")
    assert r"[n\\m](<n%5Cm.md>)" in v.body(f"{folder}/_Ann.md")
    check("manifest sources", (note,), Manifest.load(v.root).get(f"{folder}/n-m.md.md").sources)


@pytest.mark.skipif(os.name != "posix", reason="fixture assumes a 255-byte POSIX name limit")
def test_multibyte_names_stay_within_portable_generated_basename_budget(tmp_path):
    folder = "🐍" * 63
    note = f"{folder}/{folder}.md"
    name = "🐍" * 100
    v = Vault(tmp_path, {note: "source"})
    report = v.sync([result(note, [ent(name)], [fact(name, note, "A fact.")])])
    check("long names publish", (), report.errors)
    check("all outputs written", 5, len(report.written))
    for path in report.written:
        basename = path.rsplit("/", 1)[-1]
        assert len(basename.encode("utf-8")) <= 240
        assert basename.endswith(".md") and (v.root / path).is_file()
    check("bounded output names stable", report.written, v.sync().written)


@pytest.mark.skipif(os.name != "posix", reason="requires directory-fd stale cleanup")
def test_stale_cleanup_does_not_follow_parent_rebound_during_hash(tmp_path, monkeypatch):
    v = Vault(tmp_path, {"A/n.md": "source"})
    v.sync()
    (v.root / "A/n.md").unlink()
    outside = tmp_path / "sibling-fixture"
    outside.mkdir()
    make(outside, {"n.md.md": "untouched"})
    parked = tmp_path / "moved-fixture"
    m = Manifest.load(v.root)
    plan = writers.plan(writers.snapshot(v.root, m), (), model="m")
    digest = gen.hashlib.file_digest

    def rebind_during_hash(file, *args, **kwargs):
        hashed = digest(file, *args, **kwargs)
        (v.root / "A").rename(parked)
        (v.root / "A").symlink_to(outside, target_is_directory=True)
        return hashed

    with monkeypatch.context() as mp:
        mp.setattr(gen.hashlib, "file_digest", rebind_during_hash)
        report = writers.write(v.root, m, plan, now=NOW)
    check("fixture behind replacement untouched", {"n.md.md": b"untouched"}, snapshot_files(outside))
    assert (parked / "n.md.md").is_file()
    check("owned stale path not removed", ((), ("A/n.md.md",)), (report.removed, report.kept_edited))


# ---------------------------------------------------------------- D58 corrections (phase 2)


class CorrectingVault(Vault):
    """Syncs the way the engine will: read corrections once, then plan and publish with them."""

    def sync(self, results=(), *, statuses=None, summaries=(), model="m", drop=()):
        manifest = Manifest.load(self.root)
        store = FactStore.load(self.store_path)
        for r in results:
            store.put(r)
        self.corrections = writers.read_corrections(
            self.root, manifest, results=store.results(), state=store.writer_state,
        )
        snap = writers.snapshot(self.root, manifest)
        plan = writers.plan(snap, store.results(), model=model, state=store.writer_state,
                            statuses=statuses or {}, summaries=summaries, corrections=self.corrections)
        report = writers.write(self.root, manifest, plan, store=store, now=NOW,
                               corrections=self.corrections)
        manifest.save()
        store.save()
        self.plan = plan
        return report


def ann_and_bob(bob_text="Bob was met."):
    return [result("n.md", [ent("Ann"), ent("Bob")],
                   [fact("Ann", "n.md", "Ann met Bob."), fact("Bob", "n.md", bob_text)])]


def edit(v, rel, old, new):
    text = v.read(rel)
    assert old in text, text
    (v.root / rel).write_text(text.replace(old, new), encoding="utf-8")


def test_status_replacement_kept_until_source_changes(tmp_path):
    v = CorrectingVault(tmp_path, {"n.md": "Ann met Bob.\n"})
    status = {"entity:ann": "Alive."}
    check("first sync", (), v.sync(ann_and_bob(), statuses=status).errors)
    edit(v, "_Ann.md", "**Status:** Alive.", "**Status:** Alive and well.")
    report = v.sync(ann_and_bob(), statuses=status)
    check("accepted edit", (("_Ann.md",), (), ()),
          (tuple(e.path for e in v.corrections.edits), report.errors, report.kept_edited))
    assert "**Status:** Alive and well." in v.read("_Ann.md")
    v.sync(ann_and_bob(), statuses=status)
    assert "**Status:** Alive and well." in v.read("_Ann.md"), "replacement survives regeneration"
    (v.root / "n.md").write_text("Ann met Bob twice.\n", encoding="utf-8")
    v.sync(ann_and_bob(), statuses=status)
    assert "**Status:** Alive.\n" in v.read("_Ann.md"), "S-8: a changed source regenerates the status"


def test_deleted_mention_stays_suppressed_after_page_retires(tmp_path):
    v = CorrectingVault(tmp_path, {"n.md": "Ann met Bob.\n"})
    v.sync(ann_and_bob())
    text = v.read("_Bob.md")
    (v.root / "_Bob.md").write_text(
        "\n".join(line for line in text.split("\n") if "Bob was met." not in line), encoding="utf-8",
    )
    report = v.sync(ann_and_bob())
    check("errors", (), report.errors)
    assert not (v.root / "_Bob.md").exists(), "page with no remaining mentions is retired"
    (v.root / "n.md").write_text("Ann met Bob again.\n", encoding="utf-8")
    check("errors after source change", (), v.sync(ann_and_bob("Bob was met.")).errors)
    assert not (v.root / "_Bob.md").exists(), "S-3: a removed mention never comes back"
    assert "Ann met Bob." in v.read("_Ann.md"), "unrelated facts are not suppressed"


def test_edit_without_trusted_baseline_is_kept_and_reported(tmp_path):
    v = Vault(tmp_path, {"n.md": "x"})
    v.sync([result("n.md", [ent("Ann")], [fact("Ann", "n.md", "One.")])])  # phase-1 sync: no baseline
    edit(v, "_Ann.md", "One.", "One (fixed).")
    edited = v.read("_Ann.md")
    c = CorrectingVault.__new__(CorrectingVault)
    c.__dict__.update(v.__dict__)
    report = c.sync([result("n.md", [ent("Ann")], [fact("Ann", "n.md", "Two.")])])
    check("original kept", edited, v.read("_Ann.md"))
    check("issue", ("_Ann.md",), tuple(p.path for p in c.corrections.issues))
    assert "_Ann.md" in report.kept_edited, report


def test_write_rejects_other_correction_observations(tmp_path):
    v = CorrectingVault(tmp_path, {"n.md": "Ann met Bob.\n"})
    v.sync(ann_and_bob())
    manifest = Manifest.load(v.root)
    plan = writers.plan(writers.snapshot(v.root, manifest), (), model="m",
                        corrections=writers.read_corrections(v.root, manifest))
    with pytest.raises(ArchivistError, match="same correction observations"):
        writers.write(v.root, manifest, plan, now=NOW)


def test_correction_changed_after_reading_is_not_published(tmp_path):
    v = CorrectingVault(tmp_path, {"n.md": "Ann met Bob.\n"})
    status = {"entity:ann": "Alive."}
    v.sync(ann_and_bob(), statuses=status)
    edit(v, "_Ann.md", "Alive.", "Alive and well.")
    manifest = Manifest.load(v.root)
    store = FactStore.load(v.store_path)
    corrections = writers.read_corrections(v.root, manifest, results=store.results(), state=store.writer_state)
    plan = writers.plan(writers.snapshot(v.root, manifest), store.results(), model="m",
                        state=store.writer_state, statuses=status, corrections=corrections)
    edit(v, "_Ann.md", "Alive and well.", "Missing.")
    raced = v.read("_Ann.md")
    report = writers.write(v.root, manifest, plan, now=NOW, corrections=corrections)
    check("racing edit untouched", raced, v.read("_Ann.md"))
    check("reported", ("_Ann.md",), tuple(p.path for p in report.errors))


def test_unresolved_aliases_edit_still_keeps_removed_alias_out(tmp_path):
    v = Vault(tmp_path, {"n.md": "x"})
    rs = [result("n.md", [ent("Ann", "Annie"), ent("Bob")], [fact("Ann", "n.md", "A."), fact("Bob", "n.md", "B.")])]
    v.sync(rs)
    check("aliases", "- Ann: Annie\n", v.body("_aliases.md"))
    edit(v, "_aliases.md", "- Ann: Annie", "- Ann:\nI removed Annie, she is someone else.")
    edited = v.read("_aliases.md")
    c = CorrectingVault.__new__(CorrectingVault)
    c.__dict__.update(v.__dict__)
    report = c.sync(rs)
    check("aliases file untouched", edited, v.read("_aliases.md"))
    assert "_aliases.md" in {p.path for p in c.corrections.issues}, c.corrections.issues
    check("removed alias stays off the page", None, v.header("_Ann.md").get("aliases"))
    assert "_aliases.md" in report.kept_edited, report

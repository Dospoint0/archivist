"""Tests for archivist.writers phase 1 and archivist.facts (docs/contracts/writers.md).

Fixtures live under tmp_path only; the fact store path is always under tmp_path.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from archivist import writers
from archivist.errors import StateError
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
    check("aliases file", "<!-- You may edit this file to correct aliases. -->\n\n- Grimble: the gnome\n",
          v.body("Campaign/_aliases.md"))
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
        fact("Ann", "n.md", "Odd.", heading="A | b [c]", date="2026-02-02"),
    ])]
    v.sync(rs)
    check("anchors", "## Mentions\n\n"
          "- 2026-01-01 — At page. — [[n.md#Page 3|n › Page 3]]\n"
          "- 2026-02-01 — At time. — [[n.md#00:12:31|n › 00:12:31]]\n"
          "- 2026-02-02 — Odd. — [[n.md#A b c|n › A b c]]\n", v.body("_Ann.md"))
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
    check("aliases", "<!-- You may edit this file to correct aliases. -->\n\n- Grimble: Grim, the gnome\n",
          v.body("_aliases.md"))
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

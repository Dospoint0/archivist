"""Entity page placement (D95), file names (D20, D103) and collisions with user files (D60)."""

from __future__ import annotations

import re

import pytest

from writers_helpers import (
    W, assert_only_manifest_files_changed, check, check_true, ent, fact, result,
)


def entity_paths(v) -> list[str]:
    return sorted(e.path for e in v.manifest().entries() if e.kind == "entity")


def mention(name: str, file: str, date: str = "2026-01-01", text: str = "Something happened."):
    return result(file, [ent(name)], [fact(name, file, date, text)])


@pytest.mark.parametrize(
    "notes, expected",
    [
        (["Campaign/S1/a.md"], "Campaign/S1/_Grimble.md"),
        (["Campaign/S1/a.md", "Campaign/S2/b.md"], "Campaign/_Grimble.md"),
        (["Campaign/a.md", "Campaign/S1/b.md"], "Campaign/_Grimble.md"),
        (["Campaign/S1/a.md", "Other/c.md"], "_Grimble.md"),
        (["top.md", "Deep/er/x.md"], "_Grimble.md"),
        (["Campaign/S1/a.md", "Campaign/S1/b.md"], "Campaign/S1/_Grimble.md"),
    ],
)
def test_lowest_common_folder(v, notes, expected):
    for n in notes:
        v.put(n, "text\n")
    v.sync(put=[mention("Grimble", n) for n in notes])
    check("entity page in the lowest common folder (D95)", notes, [expected], entity_paths(v))
    check_true("page exists on disk", expected, v.exists(expected), "file exists", sorted(v.manifest_paths()))


def test_converter_companion_mentions_place_page_next_to_source(v):
    v.put("Docs/Scans/report.pdf", b"%PDF fake")
    v.converter_companion("Docs/Scans/report.pdf", "## Page 1\n\nGrimble.")
    v.put("Docs/notes.md", "x\n")
    rs = [
        result("Docs/Scans/report.pdf.md", [ent("Grimble")],
               [fact("Grimble", "Docs/Scans/report.pdf.md", "2026-01-01", "Signed.", page=1)]),
        mention("Grimble", "Docs/notes.md"),
    ]
    v.sync(put=rs)
    check("page placed by companion and note folders", [r.file for r in rs], ["Docs/_Grimble.md"], entity_paths(v))


def test_page_moves_up_when_mentions_spread(v):
    v.put("Campaign/S1/a.md", "a\n")
    v.sync(put=[mention("Grimble", "Campaign/S1/a.md")])
    check("run 1 placement", "Campaign/S1/a.md", ["Campaign/S1/_Grimble.md"], entity_paths(v))
    v.put("Campaign/S2/b.md", "b\n")
    run = v.sync(put=[mention("Grimble", "Campaign/S2/b.md", "2026-02-01")])
    check("run 2: page moved to the common folder", ["Campaign/S1/a.md", "Campaign/S2/b.md"],
          ["Campaign/_Grimble.md"], entity_paths(v))
    check("old page deleted from disk", "Campaign/S1/_Grimble.md", False, v.exists("Campaign/S1/_Grimble.md"))
    check_true("report lists the old page as removed", run.report.removed,
               "Campaign/S1/_Grimble.md" in run.report.removed, "old path in removed", run.report.removed)
    lines = [ln for ln in v.read("Campaign/_Grimble.md").split("\n") if ln.startswith("- 20")]
    check("moved page holds both mentions", "Campaign/_Grimble.md", 2, len(lines))
    for comp in ("Campaign/S1/a.md.md", "Campaign/S2/b.md.md"):
        text = v.read(comp)
        check_true("companion links the moved page", comp, "- [[Campaign/_Grimble|Grimble]]" in text.split("\n"),
                   "line '- [[Campaign/_Grimble|Grimble]]'", text)
    check("old folder's _aliases.md removed (no entity pages left there)", "Campaign/S1/_aliases.md",
          False, "Campaign/S1/_aliases.md" in v.manifest_paths() or v.exists("Campaign/S1/_aliases.md"))
    assert_only_manifest_files_changed(run)


# --------------------------------------------------------------------------- D103
@pytest.mark.parametrize(
    "name, expected",
    [
        ("Grimble", "_Grimble.md"),
        ("Old Man Grimble", "_Old Man Grimble.md"),
        ("A/B: C?", "_A-B- C-.md"),
        ('a\\b/c:d*e?f"g<h>i|j#k^l[m]n', "_a-b-c-d-e-f-g-h-i-j-k-l-m-n.md"),
        ("Tab\tBell\x07", "_Tab-Bell-.md"),
        ("  ..Grim..  ", "_Grim.md"),
        ("Ærøskøbing", "_Ærøskøbing.md"),
    ],
)
def test_entity_file_name(name, expected):
    got = W().entity_file_name(name)
    check("entity_file_name (D103)", name, expected, got)


def test_entity_file_name_max_length():
    name = "x" * 150
    got = W().entity_file_name(name)
    stem = got[1:-3] if got.startswith("_") and got.endswith(".md") else got
    check_true("file name is '_' + sanitized + '.md', sanitized at most 100 characters (D103)", name,
               got.startswith("_") and got.endswith(".md") and 1 <= len(stem) <= 100 and set(stem) == {"x"},
               "'_' + up to 100 'x' + '.md'", got)
    check("sanitized part is cut at exactly 100 characters", name, "_" + "x" * 100 + ".md", got)


@pytest.mark.parametrize("name", ["...", "   ", " . . "])
def test_entity_file_name_empty_fallback(name):
    got = W().entity_file_name(name)
    check_true("emptied name falls back to entity-<8 hex>", name,
               re.fullmatch(r"_entity-[0-9a-f]{8}\.md", got) is not None, "_entity-XXXXXXXX.md", got)
    check("fallback is stable", name, got, W().entity_file_name(name))


def test_illegal_characters_end_to_end(v):
    v.put("n.md", "x\n")
    v.sync(put=[mention("Who? The: Man", "n.md")])
    check("sanitized page path", "Who? The: Man", ["_Who- The- Man.md"], entity_paths(v))
    text = v.read("_Who- The- Man.md")
    check_true("title keeps the real name", text, "\n# Who? The: Man\n" in text, "'# Who? The: Man'", text)
    comp = v.read("n.md.md")
    check_true("companion link targets the sanitized page and shows the name", comp,
               "- [[_Who- The- Man|Who? The: Man]]" in comp.split("\n"),
               "'- [[_Who- The- Man|Who? The: Man]]'", comp)


# --------------------------------------------------------------------------- D60
def test_user_underscore_note_forces_double_underscore(v):
    user = b"# my own underscore note\n"
    v.put("_Grimble.md", user)
    v.put("n.md", "x\n")
    run = v.sync(put=[mention("Grimble", "n.md")])
    check("entity page skips the user file name (D60)", "_Grimble.md (user)", ["__Grimble.md"], entity_paths(v))
    check("user file byte-identical", "_Grimble.md", user, (v.root / "_Grimble.md").read_bytes())
    check_true("companion links the actual name", v.read("n.md.md"),
               "- [[__Grimble|Grimble]]" in v.read("n.md.md").split("\n"), "'- [[__Grimble|Grimble]]'",
               v.read("n.md.md"))
    assert_only_manifest_files_changed(run)


def test_user_case_variant_counts_as_taken(v):
    user = b"lowercase user note\n"
    v.put("_grimble.md", user)
    v.put("n.md", "x\n")
    v.sync(put=[mention("Grimble", "n.md")])
    check("case-insensitive collision skips the name", "_grimble.md (user)", ["__Grimble.md"], entity_paths(v))
    check("user file byte-identical", "_grimble.md", user, (v.root / "_grimble.md").read_bytes())


def test_collision_name_is_stable_after_user_file_goes(v):
    v.put("_Grimble.md", "user\n")
    v.put("n.md", "x\n")
    v.sync(put=[mention("Grimble", "n.md")])
    (v.root / "_Grimble.md").unlink()
    v.sync()
    check("a collision name, once assigned, stays (P-36r)", "user file deleted", ["__Grimble.md"], entity_paths(v))
    check("nothing written at the freed name", "_Grimble.md", False, v.exists("_Grimble.md"))


def test_companion_collision_with_user_file(v):
    user = b"a user note literally named note.md.md\n"
    v.put("note.md", "real note\n")
    v.put("note.md.md", user)
    run = v.sync()
    companions = {e.path: e.sources for e in v.manifest().entries() if e.kind == "companion"}
    check("companion of note.md goes to _note.md.md", "note.md + user note.md.md",
          ("note.md",), companions.get("_note.md.md"))
    check("companion of the user's note.md.md", "note.md.md", ("note.md.md",), companions.get("note.md.md.md"))
    check("user file byte-identical", "note.md.md", user, (v.root / "note.md.md").read_bytes())
    assert_only_manifest_files_changed(run)


def test_two_entities_same_sanitized_name(v):
    """Different entities whose file names sanitize alike both get a page (D60 ladder)."""
    v.put("n.md", "x\n")
    r = result("n.md", [ent("A:B"), ent("A?B")],
               [fact("A:B", "n.md", "2026-01-01", "One."), fact("A?B", "n.md", "2026-01-01", "Two.", position=5)])
    v.sync(put=[r])
    paths = entity_paths(v)
    check("two pages on the underscore ladder", r, ["_A-B.md", "__A-B.md"], sorted(paths, key=len))

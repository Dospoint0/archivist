"""_aliases.md: format (D23, D30, D100), user edits authoritative (D25, D101), merges/un-merges."""

from __future__ import annotations

from writers_helpers import (
    ALIASES_COMMENT, assert_only_manifest_files_changed, body_of, check, check_true, ent, fact, result,
    split_generated,
)


def aliases_rows(text: str) -> list[str]:
    return [ln for ln in body_of(text).split("\n") if ln.strip()]


def entity_paths(v) -> list[str]:
    return sorted(e.path for e in v.manifest().entries() if e.kind == "entity")


def header_aliases(v, path: str) -> list[str]:
    header, _ = split_generated(v.read(path))
    return list(header.get("aliases") or [])


def test_aliases_file_format(v):
    v.put("n.md", "x\n")
    r = result(
        "n.md",
        [ent("Grimble", aliases=("Grim", "Old Grim")), ent("Thorn"), ent("Ada", aliases=("Countess",))],
        [fact("Grimble", "n.md", "2026-01-01", "G."), fact("Thorn", "n.md", "2026-01-01", "T.", position=3),
         fact("Ada", "n.md", "2026-01-01", "A.", position=6)],
    )
    v.sync(put=[r])
    text = v.read("_aliases.md")
    header, rest = split_generated(text)
    check("aliases header marker", "_aliases.md", "aliases", header.get("archivist"))
    check("editable comment immediately follows frontmatter (D100)", text, [ALIASES_COMMENT], rest[:1])
    check("editable comment precedes '# Aliases' (D100)", text, [ALIASES_COMMENT, "# Aliases"],
          [line for line in rest if line.strip()][:2])
    check("aliases omit the regular D58 warning (D100)", text, False,
          "<!-- App-owned file." in text)
    check("aliases body: sorted rows; rows without aliases skipped (D100)", r,
          ["- Ada: Countess", "- Grimble: Grim, Old Grim"], aliases_rows(text))
    e = v.entry("_aliases.md")
    check("manifest entry kind/sources", "_aliases.md", ("aliases", ("",)), e and (e.kind, tuple(e.sources)))
    check("entity page aliases header (D21)", "_Grimble.md", ["Grim", "Old Grim"], header_aliases(v, "_Grimble.md"))


def test_aliases_file_per_folder_holding_pages(v):
    v.put("Campaign/a.md", "x\n")
    v.put("Other/b.md", "y\n")
    rs = [
        result("Campaign/a.md", [ent("Grimble", aliases=("Grim",))], [fact("Grimble", "Campaign/a.md", "2026-01-01", "G.")]),
        result("Other/b.md", [ent("Ada", aliases=("Countess",))], [fact("Ada", "Other/b.md", "2026-01-01", "A.")]),
    ]
    v.sync(put=rs)
    check("Campaign aliases rows", "Campaign/_aliases.md", ["- Grimble: Grim"],
          aliases_rows(v.read("Campaign/_aliases.md")))
    check("Other aliases rows", "Other/_aliases.md", ["- Ada: Countess"],
          aliases_rows(v.read("Other/_aliases.md")))
    check("no _aliases.md in a folder without entity pages", "_aliases.md (root)", False,
          v.exists("_aliases.md") or "_aliases.md" in v.manifest_paths())
    check("manifest sources = (folder,)", "Campaign/_aliases.md", ("Campaign",),
          tuple(v.entry("Campaign/_aliases.md").sources))


def test_aliases_collision_with_user_file(v):
    user = b"my own aliases note\n"
    v.put("_aliases.md", user)
    v.put("n.md", "x\n")
    v.sync(put=[result("n.md", [ent("Grimble", aliases=("Grim",))], [fact("Grimble", "n.md", "2026-01-01", "G.")])])
    check("user _aliases.md untouched", "_aliases.md", user, (v.root / "_aliases.md").read_bytes())
    e = v.entry("__aliases.md")
    check("generated aliases file at __aliases.md (D60)", "__aliases.md", "aliases", e and e.kind)
    _, alias_lines = split_generated(v.read("__aliases.md"))
    check("D100 notice follows aliases kind even after a collision", "__aliases.md",
          [ALIASES_COMMENT], alias_lines[:1])
    _, entity_lines = split_generated(v.read("_Grimble.md"))
    check("non-alias output retains the D58 warning", "_Grimble.md",
          ["<!-- App-owned file. You may correct it; your corrections are kept, but the app may rewrite other parts. -->"],
          entity_lines[:1])


def _edit_aliases(v, path: str, old_row: str, new_row: str) -> bytes:
    text = v.read(path)
    lines = text.split("\n")
    if old_row not in lines:
        check("row to edit present", path, old_row, lines)
    if new_row:
        lines[lines.index(old_row)] = new_row
    else:
        lines.remove(old_row)
    data = "\n".join(lines).encode("utf-8")
    (v.root / path).write_bytes(data)
    return data


def test_edited_aliases_never_rewritten_and_pending_reported(v):
    v.put("n.md", "x\n")
    r1 = result("n.md", [ent("Grimble", aliases=("Grim",))], [fact("Grimble", "n.md", "2026-01-01", "G.")])
    v.sync(put=[r1])
    edited = _edit_aliases(v, "_aliases.md", "- Grimble: Grim", "- Grimble: Grim, Grimmy")
    v.put("m.md", "y\n")
    r2 = result("m.md", [ent("Grimble", aliases=("Gramps",))], [fact("Grimble", "m.md", "2026-02-01", "G2.")])
    run = v.sync(put=[r2])
    check("edited _aliases.md byte-identical (D25, D101)", "_aliases.md", edited, (v.root / "_aliases.md").read_bytes())
    check_true("edited aliases file reported as kept", run.report.kept_edited,
               "_aliases.md" in run.report.kept_edited, "'_aliases.md' in report.kept_edited", run.report.kept_edited)
    check_true("plan.kept_edited lists it too", run.plan.kept_edited, "_aliases.md" in run.plan.kept_edited,
               "'_aliases.md' in plan.kept_edited", run.plan.kept_edited)
    pend = [(p.alias, p.file) for p in run.report.pending_aliases]
    check_true("new alias reported as pending (D101)", pend,
               any(a == "Gramps" and f in ("_aliases.md", "m.md") for a, f in pend)
               and any(p.alias == "Gramps" and p.entity in ("Grimble", "entity:grimble")
                       for p in run.report.pending_aliases),
               "PendingAlias(entity=Grimble, alias=Gramps)", run.report.pending_aliases)
    check_true("aliases already listed by the user are not pending", pend,
               not any(a in ("Grim", "Grimmy") for a, _ in pend), "no Grim/Grimmy", pend)
    check("entity page carries user and new aliases", "_Grimble.md", ["Gramps", "Grim", "Grimmy"],
          sorted(header_aliases(v, "_Grimble.md")))
    check("plan pending_aliases match report", "plan vs report",
          sorted((p.entity, p.alias) for p in run.plan.pending_aliases),
          sorted((p.entity, p.alias) for p in run.report.pending_aliases))
    assert_only_manifest_files_changed(run)


def test_edited_aliases_not_removed_when_entities_vanish(v):
    v.put("n.md", "x\n")
    v.sync(put=[result("n.md", [ent("Grimble", aliases=("Grim",))], [fact("Grimble", "n.md", "2026-01-01", "G.")])])
    edited = _edit_aliases(v, "_aliases.md", "- Grimble: Grim", "- Grimble: Grim, Gremlin")
    run = v.sync(put=[result("n.md", [], [])])
    check("entity page removed", "_Grimble.md", False, v.exists("_Grimble.md"))
    check("edited _aliases.md kept byte-identical", "_aliases.md", edited, (v.root / "_aliases.md").read_bytes())
    check_true("reported as kept", run.report.kept_edited, "_aliases.md" in run.report.kept_edited,
               "'_aliases.md' in kept_edited", run.report.kept_edited)


def test_user_row_merges_entities(v):
    v.put("a.md", "x\n")
    v.put("b.md", "y\n")
    rs = [
        result("a.md", [ent("Grimble", aliases=("Grim",))], [fact("Grimble", "a.md", "2026-01-01", "G.")]),
        result("b.md", [ent("Old Man")], [fact("Old Man", "b.md", "2026-01-02", "The old man smiled.")]),
    ]
    v.sync(put=rs)
    check("two pages before the user merge", rs, ["_Grimble.md", "_Old Man.md"], entity_paths(v))
    _edit_aliases(v, "_aliases.md", "- Grimble: Grim", "- Grimble: Grim, Old Man")
    run = v.sync()
    check("user alias row merges Old Man into Grimble (D100)", "- Grimble: Grim, Old Man",
          ["_Grimble.md"], entity_paths(v))
    lines = [ln for ln in v.read("_Grimble.md").split("\n") if ln.startswith("- 20")]
    check("merged page has both mentions", "_Grimble.md", 2, len(lines))
    check("old page deleted", "_Old Man.md", False, v.exists("_Old Man.md"))
    assert_only_manifest_files_changed(run)


def test_user_deleting_alias_unmerges(v):
    v.put("a.md", "x\n")
    v.put("b.md", "y\n")
    rs = [
        result("a.md", [ent("Grimble", aliases=("Grim",))], [fact("Grimble", "a.md", "2026-01-01", "G.")]),
        result("b.md", [ent("Grim")], [fact("Grim", "b.md", "2026-01-02", "Grim fled.")]),
    ]
    v.sync(put=rs)
    check("merged before the edit", rs, ["_Grimble.md"], entity_paths(v))
    edited = _edit_aliases(v, "_aliases.md", "- Grimble: Grim", "")
    run = v.sync()
    check("deleting the alias un-merges (D100)", "row '- Grimble: Grim' deleted",
          ["_Grim.md", "_Grimble.md"], entity_paths(v))
    check("Grimble no longer lists Grim", "_Grimble.md", [], header_aliases(v, "_Grimble.md"))
    check("edited aliases file untouched", "_aliases.md", edited, (v.root / "_aliases.md").read_bytes())
    check_true("suppressed alias is not pending", run.report.pending_aliases,
               not any(p.alias == "Grim" for p in run.report.pending_aliases), "no Grim", run.report.pending_aliases)

"""Entity page layout (D19, D20, D21, D24, D96, D97, D98, D103; writers.md Phase 1)."""

from __future__ import annotations

import re

from writers_helpers import (
    DASH, MODEL, SEP, T1, W, body_of, check, check_text, check_true, ent, expected_file,
    fact, result, split_generated,
)


def mline(date: str, text: str, link: str) -> str:
    return f"- {date} {DASH} {text} {DASH} {link}"


def test_exact_entity_page_layout(v):
    """Header via the generated layout (+aliases), # Name, status, Your note, Mentions oldest first."""
    v.put("session1.md", "# Session 1\nWe met Grimble.\n")
    v.put("session3.md", "# Session 3\n## Tavern\nGrimble gave the party the xyz quest.\n")
    v.put("Grimble.md", "My own Grimble note.\n")
    r1 = result("session1.md", [ent("Grimble")], [fact("Grimble", "session1.md", "2026-01-01")])
    r3 = result(
        "session3.md",
        [ent("Grimble", aliases=("Grim",))],
        [fact("Grimble", "session3.md", "2026-01-05", "Grimble gave the party the xyz quest.",
              heading="Tavern", position=20)],
    )
    run = v.sync(put=[r1, r3], statuses={"entity:grimble": "Alive and scheming."})
    body = "\n".join([
        "**Status:** Alive and scheming.",
        "",
        "Your note: [[Grimble.md|Grimble]]",
        "",
        "## Mentions",
        "",
        mline("2026-01-01", "mentioned", "[[session1.md|session1]]"),
        mline("2026-01-05", "Grimble gave the party the xyz quest.", f"[[session3.md#Tavern|session3 {SEP} Tavern]]"),
    ]) + "\n"
    expected = expected_file(kind="entity", title="Grimble", body=body, model=MODEL, now=T1,
                             extra={"aliases": ("Grim",)})
    check_text("entity page _Grimble.md exact bytes", {"results": [r1, r3]}, expected, v.read("_Grimble.md"))
    e = v.entry("_Grimble.md")
    check("manifest kind of the entity page", "_Grimble.md", "entity", e and e.kind)
    check_true("report lists the entity page as written", run.report.written,
               "_Grimble.md" in run.report.written, "'_Grimble.md' in written", run.report.written)


def test_minimal_page_no_status_no_note_no_aliases(v):
    v.put("n.md", "Thorn was here.\n")
    r = result("n.md", [ent("Thorn")], [fact("Thorn", "n.md", "2026-03-04", "Thorn was here.", heading="Intro")])
    v.sync(put=[r])
    body = "## Mentions\n\n" + mline("2026-03-04", "Thorn was here.", f"[[n.md#Intro|n {SEP} Intro]]") + "\n"
    expected = expected_file(kind="entity", title="Thorn", body=body, model=MODEL, now=T1)
    text = v.read("_Thorn.md")
    check_text("entity page without status/note/aliases", r, expected, text)
    header, _ = split_generated(text)
    check_true("no aliases key when the entity has no aliases", header, "aliases" not in header,
               "no 'aliases' in header", header)


def test_mentions_order_dedup_and_bare_mentions(v):
    """Date, then natural path sort (s2 before s10), then position; exact duplicates and
    bare mentions from a note that also has a fact are dropped (D89, D90, P-123)."""
    for n in ("z.md", "s2.md", "s10.md", "a.md", "m.md"):
        v.put(n, f"{n} text\n")
    dup = fact("Ada", "s2.md", "2026-01-02", "Ada arrived.", position=1)
    rs = [
        result("a.md", [ent("Ada")], [fact("Ada", "a.md", "2026-03-01", "Ada left.")]),
        result("s10.md", [ent("Ada")], [fact("Ada", "s10.md", "2026-01-02", "Ada slept.")]),
        result("s2.md", [ent("Ada")], [
            fact("Ada", "s2.md", "2026-01-02", "Ada fought.", position=5),
            dup, dup,
            fact("Ada", "s2.md", "2026-01-02", position=50),  # bare mention, dropped
        ]),
        result("z.md", [ent("Ada")], [fact("Ada", "z.md", "2025-12-31", "Ada was born.")]),
        result("m.md", [ent("Ada")], [fact("Ada", "m.md", "2026-02-01")]),  # only a bare mention: kept
    ]
    v.sync(put=rs)
    got = [ln for ln in body_of(v.read("_Ada.md")).split("\n") if ln.startswith("- ")]
    expected = [
        mline("2025-12-31", "Ada was born.", "[[z.md|z]]"),
        mline("2026-01-02", "Ada arrived.", "[[s2.md|s2]]"),
        mline("2026-01-02", "Ada fought.", "[[s2.md|s2]]"),
        mline("2026-01-02", "Ada slept.", "[[s10.md|s10]]"),
        mline("2026-02-01", "mentioned", "[[m.md|m]]"),
        mline("2026-03-01", "Ada left.", "[[a.md|a]]"),
    ]
    check("Mention lines, oldest first, deduplicated", [r.file for r in rs], expected, got)


def test_page_pdf_audio_and_txt_anchors(v):
    """D97: heading/page/timestamp anchors; audio links to the companion's timestamp; file display drops a final .md."""
    v.put("Docs/report.pdf", b"%PDF-1.4 fake\n")
    v.converter_companion("Docs/report.pdf", "## Page 1\n\nIntro.\n\n## Page 3\n\nGrimble signs.")
    v.put("Docs/rec.m4a", b"\x00\x00fake audio")
    v.converter_companion("Docs/rec.m4a", "[00:12:31] Grimble speaks.", model="whisper-x")
    v.put("Docs/log.txt", "Grimble wrote this.\n")
    rs = [
        result("Docs/report.pdf.md", [ent("Grimble")],
               [fact("Grimble", "Docs/report.pdf.md", "2026-01-01", "Grimble signs.", page=3)]),
        result("Docs/rec.m4a.md", [ent("Grimble")],
               [fact("Grimble", "Docs/rec.m4a.md", "2026-01-02", "Grimble speaks.", timestamp="00:12:31")]),
        result("Docs/log.txt", [ent("Grimble")],
               [fact("Grimble", "Docs/log.txt", "2026-01-03", "Grimble wrote.", heading="Log")]),
    ]
    v.sync(put=rs)
    got = [ln for ln in body_of(v.read("Docs/_Grimble.md")).split("\n") if ln.startswith("- ")]
    expected = [
        mline("2026-01-01", "Grimble signs.", f"[[Docs/report.pdf.md#Page 3|report.pdf {SEP} Page 3]]"),
        mline("2026-01-02", "Grimble speaks.", f"[[Docs/rec.m4a.md#00:12:31|rec.m4a {SEP} 00:12:31]]"),
        mline("2026-01-03", "Grimble wrote.", f"[[Docs/log.txt#Log|log.txt {SEP} Log]]"),
    ]
    check("Mention lines with page/timestamp/heading anchors", [r.file for r in rs], expected, got)


def test_unsafe_wikilink_anchor_uses_exact_markdown_fragment(v):
    v.put("n.md", "## A^B\nAda won.\n")
    r = result("n.md", [ent("Ada")], [fact("Ada", "n.md", "2026-01-01", "Ada won.", heading="A^B")])
    v.sync(put=[r])
    got = [ln for ln in body_of(v.read("_Ada.md")).split("\n") if ln.startswith("- ")]
    parsed = [
        match.group(1) or match.group(2)
        for line in got
        if line.startswith(mline("2026-01-01", "Ada won.", ""))
        if (match := re.search(r"\[[^]]+\]\((?:<([^>]+)>|([^()]+))\)$", line))
    ]
    check("Markdown citation percent-encodes the exact heading (D97)", (r, got),
          ["n.md#A%5EB"], parsed)


def test_case_insensitive_merge_and_earliest_display_name(v):
    """D91/D103: names differing only in case are one entity; display name = extracted name with the earliest mention."""
    v.put("late.md", "x\n")
    v.put("early.md", "y\n")
    rs = [
        result("late.md", [ent("GRIMBLE")], [fact("GRIMBLE", "late.md", "2026-05-01", "He shouted.")]),
        result("early.md", [ent("Grimble")], [fact("Grimble", "early.md", "2026-01-01", "He whispered.")]),
    ]
    run = v.sync(put=rs)
    entity_pages = sorted(e.path for e in v.manifest().entries() if e.kind == "entity")
    check("one entity page for case variants", [r.entities for r in rs], ["_Grimble.md"], entity_pages)
    text = v.read("_Grimble.md")
    check_true("title is the earliest-mentioned name", text, "\n# Grimble\n" in text, "'# Grimble' line", text)
    lines = [ln for ln in body_of(text).split("\n") if ln.startswith("- ")]
    check("both facts on the merged page", rs,
          [mline("2026-01-01", "He whispered.", "[[early.md|early]]"),
           mline("2026-05-01", "He shouted.", "[[late.md|late]]")], lines)
    ids = sorted(f.identity for f in run.plan.files if f.kind == "entity")
    check("entity identity is entity:<casefold key>", rs, ["entity:grimble"], ids)


def test_alias_facts_merge_into_entity(v):
    v.put("a.md", "x\n")
    v.put("b.md", "y\n")
    rs = [
        result("a.md", [ent("Grimble", aliases=("Grim",))], [fact("Grimble", "a.md", "2026-01-01", "Grimble came.")]),
        result("b.md", [ent("Grim")], [fact("Grim", "b.md", "2026-01-02", "Grim fled.")]),
    ]
    run = v.sync(put=rs)
    check("alias does not get its own page", rs, False, v.exists("_Grim.md"))
    lines = [ln for ln in body_of(v.read("_Grimble.md")).split("\n") if ln.startswith("- ")]
    check("alias facts appear on the entity page", rs,
          [mline("2026-01-01", "Grimble came.", "[[a.md|a]]"), mline("2026-01-02", "Grim fled.", "[[b.md|b]]")],
          lines)
    snap = run.snap
    resolved = W().resolve_entities(snap, tuple(rs))
    check("resolve_entities: one entity", rs, 1, len(resolved))
    re_ = resolved[0]
    check("resolved name", rs, "Grimble", re_.name)
    check("resolved aliases", rs, ("Grim",), tuple(re_.aliases))
    check("Fact.entity rewritten to the name", rs, {"Grimble"}, {f.entity for f in re_.facts})


def test_your_note_links_all_matches_case_insensitive_sorted(v):
    """D98: any source whose stem equals the name or an alias (case-insensitively) is linked; sorted by path."""
    v.put("grimble.md", "mine\n")
    v.put("Notes/Grim.md", "mine too\n")
    v.put("Grimble.txt", "text note\n")
    v.put("Grimbles.md", "not a match\n")
    v.put("n.md", "x\n")
    r = result("n.md", [ent("Grimble", aliases=("Grim",))], [fact("Grimble", "n.md", "2026-01-01", "Hi.")])
    v.sync(put=[r])
    lines = [ln for ln in body_of(v.read("_Grimble.md")).split("\n") if ln.startswith("Your note:")]
    expected = ["Your note: [[Grimble.txt|Grimble.txt]], [[Notes/Grim.md|Grim]], [[grimble.md|grimble]]"]
    check("Your note line", {"sources": ["grimble.md", "Notes/Grim.md", "Grimble.txt", "Grimbles.md"]},
          expected, lines)


def test_status_kept_when_not_given_again(v):
    """S-6 / writers.md: a missing status keeps the saved one."""
    v.put("n.md", "x\n")
    r = result("n.md", [ent("Ada")], [fact("Ada", "n.md", "2026-01-01", "Ada rules.")])
    v.sync(put=[r], statuses={"entity:ada": "Queen."})
    v.sync(statuses={})
    text = v.read("_Ada.md")
    check_true("status kept across syncs", text, "**Status:** Queen." in text.split("\n"),
               "a '**Status:** Queen.' line", body_of(text))
    v.sync(statuses={"entity:ada": "Deposed."})
    text = v.read("_Ada.md")
    check_true("new status replaces old", text,
               "**Status:** Deposed." in text.split("\n") and "**Status:** Queen." not in text,
               "'**Status:** Deposed.' only", body_of(text))


def test_entity_link_in_companion_uses_generated_link_form(v):
    """D24: [[<vault path without .md>|<display>]]."""
    v.put("Campaign/s1.md", "x\n")
    r = result("Campaign/s1.md", [ent("Grimble")], [fact("Grimble", "Campaign/s1.md", "2026-01-01", "Hi.")])
    v.sync(put=[r])
    text = v.read("Campaign/s1.md.md")
    check_true("companion links the entity page", text, "- [[Campaign/_Grimble|Grimble]]" in text.split("\n"),
               "line '- [[Campaign/_Grimble|Grimble]]'", text)

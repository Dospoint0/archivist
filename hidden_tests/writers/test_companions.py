"""Companions: link-only companions for text notes (D68, S-7) and the ## Entities section
appended to converter companions with their body preserved (D9, writers.md)."""

from __future__ import annotations

from writers_helpers import (
    MODEL, T1, T2, assert_only_manifest_files_changed, body_of, check, check_text, check_true, ent,
    expected_file, fact, result, sha_bytes, split_generated,
)


def test_link_only_companion_exact(v):
    note = b"# Session 1\nGrimble and Ada.\n"
    v.put("Campaign/s1.md", note)
    r = result("Campaign/s1.md", [ent("Grimble"), ent("Ada")],
               [fact("Grimble", "Campaign/s1.md", "2026-01-01", "G."),
                fact("Ada", "Campaign/s1.md", "2026-01-01", "A.", position=9)])
    run = v.sync(put=[r])
    body = "## Entities\n\n- [[Campaign/_Ada|Ada]]\n- [[Campaign/_Grimble|Grimble]]\n"
    expected = expected_file(kind="companion", title="s1.md", body=body, model=MODEL, now=T1,
                             source="s1.md", source_hash=sha_bytes(note))
    check_text("link-only companion Campaign/s1.md.md exact bytes", r, expected, v.read("Campaign/s1.md.md"))
    e = v.entry("Campaign/s1.md.md")
    check("manifest entry", "Campaign/s1.md.md", ("companion", ("Campaign/s1.md",)), e and (e.kind, tuple(e.sources)))
    check("user note untouched (D68)", "Campaign/s1.md", note, (v.root / "Campaign/s1.md").read_bytes())
    assert_only_manifest_files_changed(run)


def test_companion_without_entities_and_without_extraction(v):
    note = b"plain\n"
    v.put("plain.md", note)
    v.sync()  # never extracted
    expected = expected_file(kind="companion", title="plain.md", body="", model=MODEL, now=T1,
                             source="plain.md", source_hash=sha_bytes(note))
    check_text("text note gets a link-only companion even without entities", "plain.md", expected,
               v.read("plain.md.md"))


def test_txt_and_markdown_notes_get_companions_pdf_does_not(v):
    v.put("a.txt", "t\n")
    v.put("b.markdown", "m\n")
    v.put("c.pdf", b"%PDF fake")
    v.put("d.m4a", b"fake audio")
    v.sync()
    comps = sorted(e.path for e in v.manifest().entries() if e.kind == "companion")
    check("companions only for .md/.markdown/.txt (S-7)", ["a.txt", "b.markdown", "c.pdf", "d.m4a"],
          ["a.txt.md", "b.markdown.md"], comps)
    check("no converter companion invented by writers", "c.pdf.md", False, v.exists("c.pdf.md"))


def test_companion_source_hash_follows_note(v):
    v.put("n.md", "v1\n")
    v.sync()
    v.put("n.md", "version two\n")
    v.sync(now=T2)
    header, _ = split_generated(v.read("n.md.md"))
    check("companion source_hash updated when the note changes", "n.md edited",
          sha_bytes(b"version two\n"), header.get("source_hash"))


def _converter(v, body: str):
    v.put("Docs/report.pdf", b"%PDF-1.4 fake")
    v.converter_companion("Docs/report.pdf", body, model="PyMuPDF 9.9")
    return v.read("Docs/report.pdf.md")


def test_converter_companion_gets_entities_section_body_preserved(v):
    conv_body = "## Page 1\n\nIntro text.\n\n## Page 2\n\nGrimble signs the pact."
    original = _converter(v, conv_body)
    orig_header, _ = split_generated(original)
    r = result("Docs/report.pdf.md", [ent("Grimble")],
               [fact("Grimble", "Docs/report.pdf.md", "2026-01-01", "Grimble signs.", page=2)])
    run = v.sync(put=[r])
    text = v.read("Docs/report.pdf.md")
    header, _ = split_generated(text)
    for key in ("archivist", "source", "source_hash", "model"):
        check(f"converter header field {key!r} preserved", "Docs/report.pdf.md", orig_header.get(key), header.get(key))
    check("converter body preserved, ## Entities appended", r,
          conv_body + "\n\n## Entities\n\n- [[Docs/_Grimble|Grimble]]\n", body_of(text))
    check("still one manifest entry for the converter companion", "Docs/report.pdf.md",
          ("companion", ("Docs/report.pdf",)), (v.entry("Docs/report.pdf.md").kind, tuple(v.entry("Docs/report.pdf.md").sources)))
    assert_only_manifest_files_changed(run)

    # Re-running does not duplicate the section; removing the entity drops it again.
    v.sync(now=T2)
    check("no duplicated ## Entities on re-run", "second sync", 1, v.read("Docs/report.pdf.md").count("## Entities"))
    v.sync(put=[result("Docs/report.pdf.md", [], [])], now=T2)
    check("entities gone -> converted body alone", "extraction without entities",
          conv_body + "\n", body_of(v.read("Docs/report.pdf.md")))


def test_converter_companion_without_entities_unchanged(v):
    original = _converter(v, "## Page 1\n\nNothing here.")
    run = v.sync()
    check("converter companion bytes unchanged when it has no entities", "Docs/report.pdf.md",
          original, v.read("Docs/report.pdf.md"))
    check_true("converter companion is not removed as stale", run.report.removed,
               "Docs/report.pdf.md" not in run.report.removed, "not in removed", run.report.removed)


def test_companion_entity_links_sorted_by_display(v):
    v.put("n.md", "x\n")
    names = ["Zed", "Bob", "Ada"]
    r = result("n.md", [ent(n) for n in names],
               [fact(n, "n.md", "2026-01-01", f"{n}.", position=i) for i, n in enumerate(names)])
    v.sync(put=[r])
    lines = [ln for ln in body_of(v.read("n.md.md")).split("\n") if ln.startswith("- ")]
    check("one sorted entity link per line", names,
          ["- [[_Ada|Ada]]", "- [[_Bob|Bob]]", "- [[_Zed|Zed]]"], lines)


def test_companion_links_resolved_alias_to_canonical_page(v):
    v.put("a.md", "x\n")
    v.put("b.md", "y\n")
    v.sync(put=[
        result("a.md", [ent("Grimble", aliases=("Grim",))], [fact("Grimble", "a.md", "2026-01-01", "G.")]),
        result("b.md", [ent("Grim")], [fact("Grim", "b.md", "2026-01-02", "Grim fled.")]),
    ])
    lines = [ln for ln in body_of(v.read("b.md.md")).split("\n") if ln.startswith("- ")]
    check("companion of a note naming the alias links the canonical page", "b.md mentions Grim",
          ["- [[_Grimble|Grimble]]"], lines)

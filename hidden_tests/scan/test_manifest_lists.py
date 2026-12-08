"""orphaned / missing / edited for manifest entries, and their effect on stale."""

from __future__ import annotations

import shutil

import pytest

from scan_helpers import LISTS, expect, generated_md, sha, summary, write, write_manifest


def _setup_vault(S, notes, state):
    """A clean vault: sources committed, every generated file intact and in the manifest."""
    write(notes, "report.pdf", b"%PDF fake")
    write(notes, "sub/talk.m4a", b"audio")
    write(notes, "sub/note.md", "# note\n")
    files = {
        "report.pdf.md": ("companion", generated_md("companion", "report.pdf"), ["report.pdf"]),
        "sub/talk.m4a.md": ("companion", generated_md("companion", "talk.m4a"), ["sub/talk.m4a"]),
        "sub/sub.md": ("folder_summary", generated_md("folder_summary", "sub"), ["sub"]),
        "notes.md": ("folder_summary", generated_md("folder_summary", "notes"), [""]),
        "_Grimble.md": ("entity", generated_md("entity", "Grimble"), []),
        "sub/_aliases.md": ("aliases", generated_md("aliases", "aliases"), []),
    }
    for path, (_, text, _) in files.items():
        write(notes, path, text)
    write_manifest(notes, {p: (k, sha(t), s) for p, (k, t, s) in files.items()})
    r = S.scan(notes, state_path=state)
    S.commit_state(notes, r.new, state_path=state)
    r = S.scan(notes, state_path=state)
    clean = {n: () for n in LISTS} | {"errors": (), "stale": False}
    expect(summary(r), clean, "baseline: committed vault with intact generated files", notes)
    return files


def _only(r, listname, expected, inp):
    s = summary(r)
    for name in ("orphaned", "missing", "edited"):
        want = expected if name == listname else ()
        expect(s[name], want, f"{name} list", inp)
    expect(r.stale, True, f"{listname} non-empty -> stale", inp)


def test_missing_generated_file(S, notes, state):
    _setup_vault(S, notes, state)
    (notes / "_Grimble.md").unlink()
    (notes / "sub" / "talk.m4a.md").unlink()
    r = S.scan(notes, state_path=state)
    _only(r, "missing", ("_Grimble.md", "sub/talk.m4a.md"), notes)
    expect((r.new, r.changed, r.deleted), ((), (), ()), "deleting generated files does not touch source lists",
           notes)


def test_edited_generated_file(S, notes, state):
    _setup_vault(S, notes, state)
    p = notes / "report.pdf.md"
    p.write_text(p.read_text() + "user correction\n")
    a = notes / "sub" / "_aliases.md"
    a.write_text(a.read_text().replace("aliases", "ALIASES"))  # same size, different content
    r = S.scan(notes, state_path=state)
    _only(r, "edited", ("report.pdf.md", "sub/_aliases.md"), notes)
    expect((r.new, r.changed), ((), ()), "an edited generated file is never a new/changed source", notes)


def test_companion_orphaned_when_source_gone(S, notes, state):
    _setup_vault(S, notes, state)
    (notes / "report.pdf").unlink()
    r = S.scan(notes, state_path=state)
    _only(r, "orphaned", ("report.pdf.md",), notes)
    expect(r.deleted, ("report.pdf",), "the removed source itself is deleted", notes)


def test_orphan_wins_over_edited(S, notes, state):
    _setup_vault(S, notes, state)
    (notes / "report.pdf").unlink()
    (notes / "report.pdf.md").write_text("edited and orphaned\n")
    r = S.scan(notes, state_path=state)
    _only(r, "orphaned", ("report.pdf.md",), notes)


def test_folder_summary_orphaned_when_folder_gone(S, notes, state):
    _setup_vault(S, notes, state)
    shutil.rmtree(notes / "sub")
    r = S.scan(notes, state_path=state)
    # sub/sub.md and sub/talk.m4a.md: sources gone -> orphaned, even though their files are gone too (order).
    # sub/_aliases.md has no sources -> never orphaned -> missing.
    s = summary(r)
    expect(s["orphaned"], ("sub/sub.md", "sub/talk.m4a.md"), "orphaned when source folder/file is gone", notes)
    expect(s["missing"], ("sub/_aliases.md",), "entries with empty sources are never orphaned", notes)
    expect(s["edited"], (), "edited", notes)
    expect(r.deleted, ("sub/note.md", "sub/talk.m4a"), "sources in the removed folder are deleted", notes)
    expect(r.stale, True, "stale", notes)


def test_folder_summary_not_orphaned_while_folder_exists(S, notes, state):
    _setup_vault(S, notes, state)
    (notes / "sub" / "note.md").unlink()
    (notes / "sub" / "talk.m4a").unlink()
    (notes / "sub" / "talk.m4a.md").unlink()
    r = S.scan(notes, state_path=state)
    s = summary(r)
    expect(s["orphaned"], ("sub/talk.m4a.md",), "only the companion is orphaned; the folder still exists", notes)
    expect(s["missing"], (), "orphaned companion is not also missing", notes)


def test_root_source_never_orphaned(S, notes, state):
    _setup_vault(S, notes, state)
    (notes / "notes.md").unlink()
    r = S.scan(notes, state_path=state)
    _only(r, "missing", ("notes.md",), notes)


def test_multi_source_orphaned_only_when_all_gone(S, notes, state):
    write(notes, "a.md", "a")
    write(notes, "b.md", "b")
    text = generated_md("entity", "X")
    write(notes, "_X.md", text)
    write_manifest(notes, {"_X.md": ("entity", sha(text), ["a.md", "b.md"])})
    S.commit_state(notes, ["a.md", "b.md"], state_path=state)
    (notes / "a.md").unlink()
    r = S.scan(notes, state_path=state)
    expect(r.orphaned, (), "one of two sources still exists -> not orphaned", notes)
    (notes / "b.md").unlink()
    r = S.scan(notes, state_path=state)
    expect(r.orphaned, ("_X.md",), "all sources gone -> orphaned", notes)


def test_source_existing_but_not_a_source_file_counts_as_existing(S, notes, state):
    # "exists on disk (file or folder)": a hidden or unsupported file still exists.
    write(notes, "data.docx", b"x")
    text = generated_md("companion", "data.docx")
    write(notes, "data.docx.md", text)
    write_manifest(notes, {"data.docx.md": ("companion", sha(text), ["data.docx"])})
    r = S.scan(notes, state_path=state)
    expect(r.orphaned, (), "source exists on disk (even if not a scan source) -> not orphaned", notes)


def test_each_entry_in_at_most_one_list_mixed(S, notes, state):
    _setup_vault(S, notes, state)
    (notes / "report.pdf").unlink()                       # report.pdf.md -> orphaned
    (notes / "_Grimble.md").unlink()                      # missing
    (notes / "sub" / "sub.md").write_text("my edit\n")    # edited
    r = S.scan(notes, state_path=state)
    s = summary(r)
    expect((s["orphaned"], s["missing"], s["edited"]),
           (("report.pdf.md",), ("_Grimble.md",), ("sub/sub.md",)), "(orphaned, missing, edited)", notes)
    all_paths = s["orphaned"] + s["missing"] + s["edited"]
    expect(len(all_paths), len(set(all_paths)), "no entry appears in two lists", notes)


@pytest.mark.parametrize("kind", ["orphaned", "missing", "edited"])
def test_stale_true_for_each_manifest_list(S, notes, state, kind):
    _setup_vault(S, notes, state)
    if kind == "orphaned":
        (notes / "report.pdf").unlink()
        S.commit_state(notes, ["report.pdf"], state_path=state)  # so 'deleted' is empty
    elif kind == "missing":
        (notes / "_Grimble.md").unlink()
    else:
        (notes / "_Grimble.md").write_text("changed by user\n")
    r = S.scan(notes, state_path=state)
    s = summary(r)
    for name in ("new", "changed", "deleted"):
        expect(s[name], (), f"{name} must be empty in this setup", notes)
    expect(len(s[kind]), 1, f"{kind} has one entry", notes)
    expect(r.stale, True, f"stale must be true when only {kind} is non-empty", notes)


@pytest.mark.parametrize("kind", ["new", "changed", "deleted"])
def test_stale_true_for_each_source_list(S, notes, state, kind):
    _setup_vault(S, notes, state)
    if kind == "new":
        write(notes, "fresh.md", "fresh")
    elif kind == "changed":
        (notes / "sub" / "note.md").write_text("# note, edited\n")
    else:
        (notes / "sub" / "note.md").unlink()
    r = S.scan(notes, state_path=state)
    s = summary(r)
    for name in LISTS:
        if name != kind:
            expect(s[name], (), f"{name} must be empty in this setup", notes)
    expect(len(s[kind]), 1, f"{kind} has one entry", notes)
    expect(r.stale, True, f"stale must be true when only {kind} is non-empty", notes)

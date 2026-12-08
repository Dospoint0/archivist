"""Which files count as sources, and how their paths are reported."""

from __future__ import annotations

import os
import unicodedata

import pytest

from scan_helpers import (
    LISTS,
    can_symlink,
    check,
    expect,
    generated_md,
    sha,
    summary,
    write,
    write_manifest,
)

TEXT = [".md", ".markdown", ".txt"]
PDF = [".pdf"]
IMAGE = [".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".gif"]
AUDIO = [".mp3", ".m4a", ".wav", ".ogg", ".oga", ".opus", ".flac", ".aac"]
SUPPORTED = TEXT + PDF + IMAGE + AUDIO


def test_empty_folder_first_scan(S, notes, state):
    r = S.scan(notes, state_path=state)
    s = summary(r)
    for name in LISTS:
        expect(s[name], (), f"empty notes folder: {name}", notes)
    expect(s["errors"], (), "empty notes folder: errors", notes)
    expect(r.stale, True, "no state record yet -> stale", notes)


def test_first_scan_all_sources_new(S, notes, state):
    for ext in SUPPORTED:
        write(notes, f"file{ext}", f"content of {ext}\n")
    r = S.scan(notes, state_path=state)
    expected = tuple(sorted(f"file{ext}" for ext in SUPPORTED))
    expect(r.new, expected, "first scan: every supported file is new", notes)
    for name in ("changed", "deleted", "orphaned", "edited", "missing"):
        expect(getattr(r, name), (), f"first scan: {name}", notes)
    expect(r.errors, (), "first scan: errors", notes)
    expect(r.stale, True, "first scan: stale", notes)


@pytest.mark.parametrize("ext", SUPPORTED)
def test_each_supported_extension_is_source(S, notes, state, ext):
    write(notes, f"note{ext}", b"data")
    expect(S.scan(notes, state_path=state).new, (f"note{ext}",), f"extension {ext} is a source", notes)


@pytest.mark.parametrize("name", ["UPPER.MD", "Report.PDF", "Pic.JpG", "Voice.M4A", "Text.Txt", "x.MarkDown"])
def test_extension_case_insensitive_and_case_kept(S, notes, state, name):
    write(notes, name, b"data")
    expect(S.scan(notes, state_path=state).new, (name,),
           "extension match is case-insensitive and the path keeps its case", notes)


def test_unsupported_extensions_ignored(S, notes, state):
    for name in [
        "doc.docx", "script.py", "README", "Makefile", "data.json", "page.html",
        "note.md.bak", "archive.zip", "movie.mp4", "img.svg", "img.heic", "notes.mdx",
        "x.m4b", "x.text", "trailingdot.",
    ]:
        write(notes, name, b"data")
    write(notes, "keep.md", b"data")
    expect(S.scan(notes, state_path=state).new, ("keep.md",), "unsupported extensions are ignored", notes)


def test_folders_named_like_sources_are_not_sources(S, notes, state):
    (notes / "folder.md").mkdir()
    write(notes, "folder.md/inner.txt", b"x")
    expect(S.scan(notes, state_path=state).new, ("folder.md/inner.txt",),
           "a folder named *.md is not itself a source", notes)


# --------------------------------------------------------------------------- path format


def test_paths_relative_slash_sorted_nested(S, notes, state):
    names = ["b.md", "a.md", "Z.md", "_x.md", "a-b.md", "a/b.md", "a/c/d/e.pdf", "sub dir/n o t e.txt",
             "a/B.md", "aa.md"]
    for n in names:
        write(notes, n, b"x")
    r = S.scan(notes, state_path=state)
    expected = tuple(sorted(names))
    expect(r.new, expected, "paths are vault-relative, '/'-separated and sorted (Python string order)", notes)
    for p in r.new:
        check("\\" not in p and not p.startswith("/") and not p.startswith("./"),
              "path format: no backslash, no leading '/' or './'", notes, "relative posix path", p)


def test_non_ascii_names_nfc(S, notes, state):
    names = ["Café.md", "日本語/ノート.md", "Ærø/Grimble ñ.pdf", "emoji 🐉.txt"]
    for n in names:
        write(notes, unicodedata.normalize("NFC", n), b"x")
    r = S.scan(notes, state_path=state)
    expected = tuple(sorted(unicodedata.normalize("NFC", n) for n in names))
    expect(r.new, expected, "non-ASCII paths are reported in NFC", notes)


def test_nfd_name_reported_as_nfc(S, notes, state):
    nfd = unicodedata.normalize("NFD", "Café.md")
    assert nfd != "Café.md"
    write(notes, nfd, b"x")
    if not any(n == nfd for n in os.listdir(notes)):
        pytest.skip("filesystem normalizes names itself")
    r = S.scan(notes, state_path=state)
    expect(r.new, (unicodedata.normalize("NFC", nfd),), "a name stored in NFD on disk is reported in NFC",
           f"file name {nfd!r} (NFD)")


def test_root_given_as_str_and_path(S, notes, state):
    write(notes, "a.md", b"x")
    expect(S.scan(str(notes), state_path=str(state)).new, ("a.md",), "root and state_path as str", notes)
    expect(S.scan(notes, state_path=state).new, ("a.md",), "root and state_path as Path", notes)


# --------------------------------------------------------------------------- hidden


def _hidden_tree(notes):
    write(notes, "visible.md", b"x")
    write(notes, ".hidden.md", b"x")
    write(notes, ".obsidian/x.md", b"x")
    write(notes, ".obsidian/plugins/p.txt", b"x")
    write(notes, "sub/.git/y.md", b"x")
    write(notes, "sub/.secret.pdf", b"x")
    write(notes, "sub/ok.md", b"x")
    write(notes, ".archivist/notes.md", b"x")
    write(notes, ".archivist/deep/z.txt", b"x")
    write(notes, "sub/.archivist/w.md", b"x")


def test_hidden_skipped_by_default(S, notes, state):
    _hidden_tree(notes)
    expect(S.scan(notes, state_path=state).new, ("sub/ok.md", "visible.md"),
           "hidden files and folders are skipped by default", notes)


def test_include_hidden(S, notes, state):
    _hidden_tree(notes)
    r = S.scan(notes, state_path=state, include_hidden=True)
    expected = tuple(sorted([
        "visible.md", ".hidden.md", ".obsidian/x.md", ".obsidian/plugins/p.txt", "sub/.git/y.md",
        "sub/.secret.pdf", "sub/ok.md", "sub/.archivist/w.md",
    ]))
    actual = tuple(p for p in r.new if not p.startswith("sub/.archivist/"))
    expect(actual, tuple(p for p in expected if not p.startswith("sub/.archivist/")),
           "include_hidden=True includes hidden files and folders", notes)
    check(not any(p.startswith(".archivist/") for p in r.new),
          ".archivist/ at the root is never included, even with include_hidden=True", notes,
          "no path under .archivist/", r.new)


# --------------------------------------------------------------------------- symlinks


def test_symlinked_file_not_followed(S, tmp_path, notes, state):
    if not can_symlink(tmp_path):
        pytest.skip("symlinks not supported")
    write(notes, "real.md", b"x")
    outside = write(tmp_path, "outside/out.md", b"y")
    os.symlink(notes / "real.md", notes / "link.md")
    os.symlink(outside, notes / "out-link.md")
    os.symlink(notes / "nonexistent.md", notes / "dangling.md")
    r = S.scan(notes, state_path=state)
    expect(r.new, ("real.md",), "symlinks to files are not sources", notes)
    expect(r.errors, (), "symlinks produce no errors", notes)


def test_symlinked_folder_not_traversed(S, tmp_path, notes, state):
    if not can_symlink(tmp_path):
        pytest.skip("symlinks not supported")
    write(notes, "inside/a.md", b"x")
    write(tmp_path, "outside/b.md", b"y")
    os.symlink(tmp_path / "outside", notes / "outlink", target_is_directory=True)
    os.symlink(notes / "inside", notes / "inlink", target_is_directory=True)
    os.symlink(notes, notes / "inside" / "loop", target_is_directory=True)
    r = S.scan(notes, state_path=state)
    expect(r.new, ("inside/a.md",), "symlinked folders are not traversed (no loops, no leaving the root)", notes)


# --------------------------------------------------------------------------- generated files


def test_generated_file_excluded_via_manifest(S, notes, state):
    write(notes, "report.pdf", b"%PDF-1.4 fake")
    text = generated_md("companion", "report.pdf")
    write(notes, "report.pdf.md", text)
    # Listed in the manifest; a manifest-listed file without a marker is excluded too.
    write(notes, "plain-gen.md", "no frontmatter here\n")
    write(notes, "user.md", "# mine\n")
    write_manifest(notes, {
        "report.pdf.md": ("companion", sha(text), ["report.pdf"]),
        "plain-gen.md": ("entity", sha("no frontmatter here\n"), []),
    })
    r = S.scan(notes, state_path=state)
    expect(r.new, ("report.pdf", "user.md"), "manifest-listed files are not sources", notes)
    expect((r.orphaned, r.missing, r.edited), ((), (), ()), "intact generated files: orphaned/missing/edited",
           notes)


def test_generated_file_excluded_via_frontmatter_marker(S, notes, state):
    write(notes, "a.md", "# user note\n")
    write(notes, "_Grimble.md", generated_md("entity", "Grimble"))
    write(notes, "sub/sub.md", generated_md("folder_summary", "sub"))
    write(notes, "_aliases.md", "---\narchivist: aliases\n---\n- a\n")
    write(notes, "extra-keys.md", "---\ntitle: T\narchivist: companion\ntags: [x]\n---\nbody\n")
    r = S.scan(notes, state_path=state)
    expect(r.new, ("a.md",), "an .md file whose frontmatter has a top-level 'archivist' key is not a source "
           "(no manifest present)", notes)


@pytest.mark.parametrize(
    "name,text",
    [
        ("nested.md", "---\nmeta:\n  archivist: companion\n---\nbody\n"),
        ("not-first-line.md", "\n---\narchivist: companion\n---\nbody\n"),
        ("unclosed.md", "---\narchivist: companion\nbody without closing line\n"),
        ("in-body.md", "---\ntitle: x\n---\narchivist: companion\n"),
        ("no-frontmatter.md", "archivist: companion\n"),
        ("other-key.md", "---\narchivists: companion\nmy_archivist: x\n---\nbody\n"),
        ("marker.txt", "---\narchivist: companion\n---\nbody\n"),
    ],
    ids=["nested-key", "not-first-line", "unclosed", "in-body", "no-frontmatter", "other-key", "txt-file"],
)
def test_marker_only_counts_in_md_top_level_frontmatter(S, notes, state, name, text):
    write(notes, name, text)
    expect(S.scan(notes, state_path=state).new, (name,),
           "file is a source: no top-level 'archivist' key in a closed frontmatter of an .md file",
           f"{name}: {text!r}")


def test_manifest_listed_missing_file_not_in_new_or_deleted(S, notes, state):
    write(notes, "a.md", "# a\n")
    write_manifest(notes, {"gone.md": ("entity", sha("x"), [])})
    r = S.scan(notes, state_path=state)
    expect(r.new, ("a.md",), "new lists only real sources", notes)
    expect(r.deleted, (), "a missing generated file is not 'deleted'", notes)
    expect(r.missing, ("gone.md",), "a manifest entry whose file is gone is 'missing'", notes)

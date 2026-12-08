"""Manifest class: load / get / record / remove / entries / save, and its errors."""

from __future__ import annotations

import json

import pytest

from scan_helpers import check, expect, sha, write, write_manifest

H1 = "sha256:" + "1" * 64
H2 = "sha256:" + "2" * 64
H3 = "sha256:" + "a" * 64


def _entry(S, path, kind="companion", h=H1, sources=()):
    return S.ManifestEntry(path=path, kind=kind, hash=h, sources=tuple(sources))


def test_missing_manifest_is_empty(S, notes):
    m = S.Manifest.load(notes)
    expect(m.entries(), (), "Manifest.load without .archivist/manifest.json -> no entries", notes)
    expect(m.get("anything.md"), None, "get on empty manifest", notes)
    check(not (notes / ".archivist").exists(), "Manifest.load must not create .archivist/", notes,
          "no .archivist folder", sorted(p.name for p in notes.iterdir()))


def test_record_get_replace_remove(S, notes):
    m = S.Manifest.load(notes)
    e1 = _entry(S, "a.pdf.md", "companion", H1, ["a.pdf"])
    m.record(e1)
    expect(m.get("a.pdf.md"), e1, "get after record", "record(a.pdf.md)")
    e1b = _entry(S, "a.pdf.md", "companion", H2, ["a.pdf"])
    m.record(e1b)
    expect(m.get("a.pdf.md"), e1b, "record replaces an entry with the same path", "record twice")
    expect(len(m.entries()), 1, "replace keeps one entry per path", "record twice")
    m.remove("a.pdf.md")
    expect(m.get("a.pdf.md"), None, "get after remove", "remove(a.pdf.md)")
    m.remove("a.pdf.md")  # absent: no error
    m.remove("never-there.md")
    expect(m.entries(), (), "entries after removing everything", "remove x3")


def test_entries_sorted_by_path(S, notes):
    m = S.Manifest.load(notes)
    paths = ["z/_Grimble.md", "_aliases.md", "B.md", "a.md.md", "a/a.md", "a-b.md", "Café.md"]
    for p in paths:
        m.record(_entry(S, p, "entity", H1))
    got = tuple(e.path for e in m.entries())
    expect(got, tuple(sorted(paths)), "entries() sorted by path", f"recorded in order {paths}")
    check(isinstance(m.entries(), tuple), "entries() returns a tuple", paths, "tuple", type(m.entries()))


def test_save_load_round_trip(S, notes):
    m = S.Manifest.load(notes)
    entries = [
        _entry(S, "report.pdf.md", "companion", H1, ["report.pdf"]),
        _entry(S, "_Grimble.md", "entity", H2, []),
        _entry(S, "sub/sub.md", "folder_summary", H3, ["sub"]),
        _entry(S, "_aliases.md", "aliases", H1, [""]),
        _entry(S, "multi.md", "entity", H2, ["a.md", "b/c.md"]),
        _entry(S, "日本/ノート.md.md", "companion", H3, ["日本/ノート.md"]),
    ]
    for e in entries:
        m.record(e)
    m.save()
    mf = notes / ".archivist" / "manifest.json"
    check(mf.is_file(), "save creates <root>/.archivist/manifest.json", notes, str(mf), mf.exists())
    m2 = S.Manifest.load(str(notes))
    expect(m2.entries(), tuple(sorted(entries, key=lambda e: e.path)), "entries after save + load", notes)
    for e in entries:
        expect(m2.get(e.path), e, f"get({e.path!r}) after reload", notes)


def test_saved_file_is_documented_format(S, notes):
    m = S.Manifest.load(notes)
    m.record(_entry(S, "x.pdf.md", "companion", H1, ["x.pdf"]))
    m.record(_entry(S, "_E.md", "entity", H2, []))
    m.save()
    raw = (notes / ".archivist" / "manifest.json").read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    expect(doc.get("version"), 1, "manifest version", raw[:200])
    expect(doc.get("files"), {
        "x.pdf.md": {"kind": "companion", "hash": H1, "sources": ["x.pdf"]},
        "_E.md": {"kind": "entity", "hash": H2, "sources": []},
    }, "manifest files mapping", raw[:400])


def test_load_hand_written_manifest(S, notes):
    write_manifest(notes, {
        "b.pdf.md": ("companion", H1, ["b.pdf"]),
        "_E.md": ("entity", H2, []),
    })
    m = S.Manifest.load(notes)
    expect(m.entries(), (
        S.ManifestEntry(path="_E.md", kind="entity", hash=H2, sources=()),
        S.ManifestEntry(path="b.pdf.md", kind="companion", hash=H1, sources=("b.pdf",)),
    ), "entries of a hand-written manifest", notes)


def test_save_overwrites_and_reflects_removals(S, notes):
    m = S.Manifest.load(notes)
    m.record(_entry(S, "a.md.md", sources=["a.md"]))
    m.record(_entry(S, "b.md.md", sources=["b.md"]))
    m.save()
    m2 = S.Manifest.load(notes)
    m2.remove("a.md.md")
    m2.save()
    expect(tuple(e.path for e in S.Manifest.load(notes).entries()), ("b.md.md",),
           "second save replaces the first", notes)


def test_save_only_writes_manifest_json(S, notes):
    write(notes, "a.md", "a")
    m = S.Manifest.load(notes)
    m.record(_entry(S, "a.md.md", sources=["a.md"]))
    m.save()
    m.save()
    expect(sorted(p.name for p in (notes / ".archivist").iterdir()), ["manifest.json"],
           ".archivist/ holds only manifest.json after save (no temp files left)", notes)


def test_invalid_json_raises_manifest_error(S, E, notes, state):
    mf = notes / ".archivist" / "manifest.json"
    mf.parent.mkdir()
    mf.write_text("{not json", encoding="utf-8")
    with pytest.raises(E.ManifestError):
        S.Manifest.load(notes)
    write(notes, "a.md", "a")
    with pytest.raises(E.ManifestError):
        S.scan(notes, state_path=state)


@pytest.mark.parametrize("version", [2, 0, 999])
def test_unknown_version_raises_manifest_error(S, E, notes, state, version):
    write_manifest(notes, {"x.md": ("entity", H1, [])}, version=version)
    with pytest.raises(E.ManifestError):
        S.Manifest.load(notes)
    with pytest.raises(E.ManifestError):
        S.scan(notes, state_path=state)


def test_manifest_error_is_archivist_error(E):
    check(issubclass(E.ManifestError, E.ArchivistError), "ManifestError subclasses ArchivistError",
          "archivist.errors", True, False)
    check(issubclass(E.StateError, E.ArchivistError), "StateError subclasses ArchivistError",
          "archivist.errors", True, False)


def test_manifest_used_by_scan_after_save(S, notes, state):
    write(notes, "a.pdf", b"pdf")
    text = "generated without a marker\n"
    write(notes, "a.pdf.md", text)
    m = S.Manifest.load(notes)
    m.record(S.ManifestEntry(path="a.pdf.md", kind="companion", hash=S.hash_file(notes / "a.pdf.md"),
                             sources=("a.pdf",)))
    m.save()
    r = S.scan(notes, state_path=state)
    expect(r.new, ("a.pdf",), "a file recorded via Manifest.save is not a source", notes)
    expect((r.orphaned, r.missing, r.edited), ((), (), ()), "intact generated file is in no manifest list", notes)
    expect(S.hash_file(notes / "a.pdf.md"), sha(text), "hash_file of the generated file", text)

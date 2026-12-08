"""Contract clarifications, round 2 (P-27 to P-33, revised P-9, P-10, P-15)."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import types
import unicodedata

import pytest

from scan_helpers import (
    IS_LINUX,
    IS_POSIX,
    LISTS,
    can_symlink,
    check,
    expect,
    generated_md,
    is_root,
    sha,
    summary,
    write,
    write_manifest,
)

CLEAN = {n: () for n in LISTS} | {"errors": (), "stale": False}


def _bump_mtime(p, seconds=10):
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + seconds * 1_000_000_000))


# =========================================================================== P-27: {path: hash} mapping


def test_mapping_matching_hash_is_recorded(S, notes, state):
    write(notes, "a.md", "alpha\n")
    write(notes, "sub/b.pdf", b"%PDF b")
    S.commit_state(notes, {"a.md": sha("alpha\n"), "sub/b.pdf": sha(b"%PDF b")}, state_path=state)
    r = S.scan(notes, state_path=state)
    expect(summary(r), CLEAN, "commit_state({path: matching hash}) records the paths", notes)


def test_mapping_accepts_any_mapping_type(S, notes, state):
    write(notes, "a.md", "alpha\n")
    S.commit_state(notes, types.MappingProxyType({"a.md": sha("alpha\n")}), state_path=state)
    expect(summary(S.scan(notes, state_path=state)), CLEAN, "commit_state with a non-dict Mapping", notes)


def test_mapping_mismatch_without_record_stays_new(S, notes, state):
    write(notes, "a.md", "edited during sync\n")
    write(notes, "b.md", "bee\n")
    S.commit_state(notes, {"a.md": sha("what the sync processed\n"), "b.md": sha("bee\n")}, state_path=state)
    r = S.scan(notes, state_path=state)
    expect(r.new, ("a.md",), "hash mismatch -> not recorded, so the file is still new; matching b.md recorded",
           {"a.md": "processed hash != current content"})
    expect(r.stale, True, "still stale", notes)


def test_mapping_mismatch_keeps_old_record_so_changed(S, notes, state):
    a = write(notes, "a.md", "v1\n")
    S.commit_state(notes, ["a.md"], state_path=state)
    a.write_text("version 2\n")
    # The sync processed v2, but the user edited again to v3 before commit.
    processed = sha("version 2\n")
    a.write_text("version 3!!\n")
    S.commit_state(notes, {"a.md": processed}, state_path=state)
    r = S.scan(notes, state_path=state)
    expect(r.changed, ("a.md",), "hash mismatch keeps the old record -> still changed",
           "record v1, disk v3, commit {a.md: hash(v2)}")
    # Committing the hash of the current content records it.
    S.commit_state(notes, {"a.md": sha("version 3!!\n")}, state_path=state)
    expect(summary(S.scan(notes, state_path=state)), CLEAN, "matching hash then records the file", notes)


def test_mapping_mismatch_does_not_refresh_old_record(S, notes, state):
    a = write(notes, "a.md", "AAAA\n")
    S.commit_state(notes, ["a.md"], state_path=state)
    a.write_text("BBBB\n")  # same size
    _bump_mtime(a)
    S.commit_state(notes, {"a.md": sha("CCCC\n")}, state_path=state)
    r = S.scan(notes, state_path=state)
    expect(r.changed, ("a.md",), "mismatching hash must not refresh size/mtime of the old record either",
           "record AAAA, disk BBBB (same size, new mtime), commit {a.md: hash(CCCC)}")


def test_mapping_removes_record_of_deleted_path(S, notes, state):
    p = write(notes, "a.md", "a")
    write(notes, "b.md", "b")
    S.commit_state(notes, ["a.md", "b.md"], state_path=state)
    p.unlink()
    S.commit_state(notes, {"a.md": sha("a")}, state_path=state)
    expect(summary(S.scan(notes, state_path=state)), CLEAN,
           "a mapping path that is no longer a source has its record removed", notes)


def test_iterable_still_records_current_content(S, notes, state):
    a = write(notes, "a.md", "v1")
    S.commit_state(notes, ["a.md"], state_path=state)
    a.write_text("v2 longer")
    S.commit_state(notes, ["a.md"], state_path=state)
    expect(summary(S.scan(notes, state_path=state)), CLEAN, "plain iterable records the current content", notes)


# =========================================================================== P-28: same filter, malformed paths


@pytest.mark.parametrize("name", ["doc.docx", "README", ".archivist/x.md", "sub/.archivist/y.md"])
def test_commit_non_source_records_nothing(S, notes, state, name):
    write(notes, "a.md", "a")
    write(notes, name, "x")
    S.commit_state(notes, ["a.md", name], state_path=state, include_hidden=True)
    r = S.scan(notes, state_path=state, include_hidden=True)
    expect(summary(r), CLEAN, f"committing non-source {name!r} records nothing (no 'deleted' on rescan)", notes)


def test_commit_generated_files_records_nothing(S, notes, state):
    write(notes, "a.md", "a")
    write(notes, "_E.md", generated_md("entity", "E"))           # marker
    write(notes, "plain-gen.md", "no marker\n")                  # manifest-listed
    write_manifest(notes, {"plain-gen.md": ("entity", sha("no marker\n"), [])})
    S.commit_state(notes, ["a.md", "_E.md", "plain-gen.md"], state_path=state)
    expect(summary(S.scan(notes, state_path=state)), CLEAN, "generated files are not recorded", notes)


def test_commit_removes_record_when_file_becomes_generated(S, notes, state):
    write(notes, "a.md", "a")
    write(notes, "x.md", "user note\n")
    S.commit_state(notes, ["a.md", "x.md"], state_path=state)
    write_manifest(notes, {"x.md": ("entity", sha("user note\n"), [])})
    r = S.scan(notes, state_path=state)
    expect(r.deleted, ("x.md",), "a recorded path that became manifest-listed is deleted", notes)
    S.commit_state(notes, ["x.md"], state_path=state)
    expect(summary(S.scan(notes, state_path=state)), CLEAN, "commit_state removes its record", notes)


def test_commit_symlink_records_nothing(S, tmp_path, notes, state):
    if not can_symlink(tmp_path):
        pytest.skip("symlinks not supported")
    write(notes, "a.md", "a")
    os.symlink(notes / "a.md", notes / "link.md")
    S.commit_state(notes, ["a.md", "link.md"], state_path=state)
    expect(summary(S.scan(notes, state_path=state)), CLEAN, "a symlink is not recorded", notes)


def test_commit_never_existing_path_is_harmless(S, notes, state):
    write(notes, "a.md", "a")
    S.commit_state(notes, ["a.md", "ghost.md", "sub/ghost.pdf"], state_path=state)
    expect(summary(S.scan(notes, state_path=state)), CLEAN, "unknown paths: nothing recorded, no error", notes)


def test_commit_hidden_respects_include_hidden(S, notes, state):
    write(notes, "a.md", "a")
    write(notes, ".hidden.md", "h")
    write(notes, ".obsidian/x.md", "x")
    hidden = [".hidden.md", ".obsidian/x.md"]
    S.commit_state(notes, ["a.md"] + hidden, state_path=state)
    r = S.scan(notes, state_path=state, include_hidden=True)
    expect(r.new, tuple(hidden), "commit_state without include_hidden does not record hidden files", notes)
    S.commit_state(notes, hidden, state_path=state, include_hidden=True)
    r = S.scan(notes, state_path=state, include_hidden=True)
    expect(summary(r), CLEAN, "commit_state(include_hidden=True) records hidden files", notes)
    r = S.scan(notes, state_path=state)
    expect(r.deleted, tuple(hidden), "scan without include_hidden: hidden records are no longer sources -> deleted",
           notes)
    S.commit_state(notes, hidden, state_path=state)
    expect(summary(S.scan(notes, state_path=state)), CLEAN,
           "commit_state without include_hidden removes hidden records", notes)


@pytest.mark.parametrize(
    "bad",
    ["/abs/a.md", "ABSOLUTE", "../a.md", "sub/../a.md", "..", "a\\b.md", "sub\\a.md", "./a.md"],
)
@pytest.mark.parametrize("as_mapping", [False, True], ids=["iterable", "mapping"])
def test_malformed_path_raises(S, E, notes, state, bad, as_mapping):
    write(notes, "a.md", "a")
    write(notes, "sub/a.md", "a")
    if bad == "ABSOLUTE":
        bad = str((notes / "a.md").resolve())
    paths = {bad: sha("a")} if as_mapping else [bad]
    try:
        S.commit_state(notes, paths, state_path=state)
    except E.ArchivistError:
        return
    raise AssertionError(f"malformed path in commit_state\n  input:    {paths!r}\n"
                         f"  expected: ArchivistError\n  actual:   no exception")


# =========================================================================== P-29: empty commit, corrupt state


def test_empty_commit_on_empty_folder(S, notes, state):
    expect(S.scan(notes, state_path=state).stale, True, "empty folder before any commit is stale", notes)
    S.commit_state(notes, [], state_path=state)
    check(state.is_file(), "commit_state(root, []) creates the state file", notes, f"file at {state}",
          state.exists())
    expect(summary(S.scan(notes, state_path=state)), CLEAN, "empty folder after empty commit", notes)


def test_empty_commit_with_unsynced_files(S, notes, state):
    write(notes, "a.md", "a")
    S.commit_state(notes, {}, state_path=state)
    check(state.is_file(), "commit_state(root, {}) creates the state file", notes, f"file at {state}",
          state.exists())
    r = S.scan(notes, state_path=state)
    expect((r.new, r.stale), (("a.md",), True), "empty commit records nothing; a.md still new", notes)


def test_empty_commit_keeps_existing_records(S, notes, state):
    a = write(notes, "a.md", "a")
    S.commit_state(notes, ["a.md"], state_path=state)
    a.write_text("a edited")
    S.commit_state(notes, [], state_path=state)
    expect(S.scan(notes, state_path=state).changed, ("a.md",), "empty commit leaves records alone", notes)


@pytest.mark.parametrize("content", [b"{not json", b"", b"\x00\xff garbage", b"[1, 2, 3]"],
                         ids=["truncated", "empty", "binary", "wrong-shape"])
@pytest.mark.parametrize("paths", [[], ["a.md"], {"a.md": sha("a")}], ids=["empty", "list", "mapping"])
def test_commit_state_corrupt_state_raises(S, E, notes, state, content, paths):
    write(notes, "a.md", "a")
    state.parent.mkdir(parents=True)
    state.write_bytes(content)
    with pytest.raises(E.StateError):
        S.commit_state(notes, paths, state_path=state)
    expect(state.read_bytes(), content, "commit_state never silently overwrites a corrupt state file",
           f"state content {content!r}, paths {paths!r}")


# =========================================================================== P-9 revised: nested .archivist


@pytest.mark.parametrize("include_hidden", [False, True])
def test_archivist_folder_excluded_at_any_depth(S, notes, state, include_hidden):
    write(notes, "a.md", "a")
    write(notes, ".archivist/x.md", "x")
    write(notes, "sub/.archivist/y.md", "y")
    write(notes, "a/b/.archivist/c/z.pdf", b"z")
    write(notes, "sub/.archivist.md", "file, not a folder")
    r = S.scan(notes, state_path=state, include_hidden=include_hidden)
    expected = ("a.md", "sub/.archivist.md") if include_hidden else ("a.md",)
    expect(r.new, expected, f"folders named .archivist excluded at any depth (include_hidden={include_hidden}); "
           "a *file* named .archivist.md is only a hidden file", notes)


# =========================================================================== P-15 revised: errors and stale


@pytest.mark.skipif(not IS_POSIX or is_root(), reason="chmod 000 ineffective here or running as root")
def test_errors_alone_do_not_make_stale(S, notes, state):
    write(notes, "a.md", "a")
    S.commit_state(notes, ["a.md"], state_path=state)
    locked = write(notes, "locked.md", "secret")
    os.chmod(locked, 0)
    try:
        r = S.scan(notes, state_path=state)
    finally:
        os.chmod(locked, 0o644)
    expect(tuple(e.path for e in r.errors), ("locked.md",), "unreadable file in errors", notes)
    expect(r.stale, False, "errors alone don't make stale true", notes)


@pytest.mark.skipif(not IS_POSIX or is_root(), reason="chmod 000 ineffective here or running as root")
def test_errors_alone_empty_commit_not_stale(S, notes, state):
    locked = write(notes, "locked.pdf", b"secret")
    os.chmod(locked, 0)
    try:
        S.commit_state(notes, [], state_path=state)
        r = S.scan(notes, state_path=state)
    finally:
        os.chmod(locked, 0o644)
    expect((tuple(e.path for e in r.errors), r.new, r.stale), (("locked.pdf",), (), False),
           "only an unreadable file after an empty commit: (errors, new, stale)", notes)


# =========================================================================== P-30: NFD names on disk


NFC_FILE = unicodedata.normalize("NFC", "Café ñ.md")
NFD_FILE = unicodedata.normalize("NFD", NFC_FILE)
NFC_DIR = unicodedata.normalize("NFC", "Élan")
NFD_DIR = unicodedata.normalize("NFD", NFC_DIR)


def _write_nfd(root: pathlib.Path, rel_nfd: str, data: bytes) -> bytes:
    """Create a file whose on-disk name bytes are the UTF-8 of an NFD string."""
    parts = rel_nfd.split("/")
    d = os.fsencode(str(root))
    for part in parts[:-1]:
        d = os.path.join(d, os.fsencode(part))
        os.makedirs(d, exist_ok=True)
    p = os.path.join(d, os.fsencode(parts[-1]))
    with open(p, "wb") as f:
        f.write(data)
    if os.fsencode(parts[-1]) not in os.listdir(d):
        pytest.skip("filesystem normalises file names")
    return p


@pytest.fixture
def nfd_ok():
    if not IS_LINUX:
        pytest.skip("NFD on-disk names are only created reliably on Linux")
    assert NFC_FILE != NFD_FILE and NFC_DIR != NFD_DIR


def test_nfd_names_reported_as_nfc(S, notes, state, nfd_ok):
    _write_nfd(notes, NFD_FILE, b"x")
    _write_nfd(notes, f"{NFD_DIR}/{NFD_FILE}", b"y")
    r = S.scan(notes, state_path=state)
    expect(r.new, tuple(sorted([NFC_FILE, f"{NFC_DIR}/{NFC_FILE}"])), "NFD names (file and folder) reported in NFC",
           [ascii(NFD_FILE), ascii(f"{NFD_DIR}/{NFD_FILE}")])


@pytest.mark.parametrize("as_mapping", [False, True], ids=["iterable", "mapping"])
def test_commit_state_finds_nfd_file_by_nfc_path(S, notes, state, nfd_ok, as_mapping):
    p = _write_nfd(notes, f"{NFD_DIR}/{NFD_FILE}", b"content")
    rel = f"{NFC_DIR}/{NFC_FILE}"
    S.commit_state(notes, {rel: sha(b"content")} if as_mapping else [rel], state_path=state)
    expect(summary(S.scan(notes, state_path=state)), CLEAN, "commit_state by NFC path records an NFD-named file",
           ascii(rel))
    with open(p, "wb") as f:
        f.write(b"content, edited")
    expect(S.scan(notes, state_path=state).changed, (rel,), "edit of NFD-named file reported by NFC path",
           ascii(rel))


def test_manifest_checks_find_nfd_files(S, notes, state, nfd_ok):
    src_nfd = unicodedata.normalize("NFD", "Récit.pdf")
    comp_nfd = src_nfd + ".md"
    text = generated_md("companion", "Récit.pdf")
    _write_nfd(notes, src_nfd, b"%PDF")
    _write_nfd(notes, comp_nfd, text.encode())
    src = unicodedata.normalize("NFC", src_nfd)
    comp = unicodedata.normalize("NFC", comp_nfd)
    write_manifest(notes, {comp: ("companion", sha(text), [src])})
    r = S.scan(notes, state_path=state)
    expect(r.new, (src,), "NFD companion is excluded by its NFC manifest path; source reported NFC", notes)
    expect((r.orphaned, r.missing, r.edited), ((), (), ()),
           "manifest checks find NFD-named files by NFC path (not orphaned/missing/edited)", notes)


# =========================================================================== P-10 revised: marker detection


@pytest.mark.parametrize(
    "name,data",
    [
        ("bom.md", b"\xef\xbb\xbf---\narchivist: companion\n---\nbody\n"),
        ("crlf.md", b"---\r\narchivist: companion\r\n---\r\nbody\r\n"),
        ("bom-crlf.md", b"\xef\xbb\xbf---\r\narchivist: entity\r\n---\r\n"),
        ("empty-value.md", b"---\narchivist:\n---\nbody\n"),
        ("empty-value-space.md", b"---\ntitle: t\narchivist: \n---\n"),
        ("odd-value.md", b"---\narchivist: whatever 123\n---\n"),
        ("UPPER.MD", b"---\narchivist: companion\n---\n"),
        ("Mixed.Md", b"---\narchivist: companion\n---\n"),
        ("crlf-last-key.md", b"---\r\ntitle: x\r\ntags: [a]\r\narchivist: aliases\r\n---\r\n"),
    ],
)
def test_marker_detected(S, notes, state, name, data):
    write(notes, "user.md", "# user\n")
    write(notes, name, data)
    expect(S.scan(notes, state_path=state).new, ("user.md",), "file with a valid marker is generated, not a source",
           f"{name}: {data!r}")


@pytest.mark.parametrize(
    "name,data",
    [
        ("indented.md", b"---\n  archivist: companion\n---\n"),
        ("indented-crlf.md", b"---\r\n\tarchivist: companion\r\n---\r\n"),
        ("unclosed-crlf.md", b"---\r\narchivist: companion\r\nbody\r\n"),
        ("bom-unclosed.md", b"\xef\xbb\xbf---\narchivist: companion\n"),
        ("marker.markdown", b"---\narchivist: companion\n---\n"),
        ("marker.MARKDOWN", b"---\narchivist: companion\n---\n"),
        ("marker.TXT", b"---\narchivist: companion\n---\n"),
        ("after-close.md", b"---\ntitle: a\n---\narchivist: companion\n"),
    ],
)
def test_marker_not_detected(S, notes, state, name, data):
    write(notes, name, data)
    expect(S.scan(notes, state_path=state).new, (name,), "no valid marker -> file is a source",
           f"{name}: {data!r}")


# =========================================================================== P-31: manifest version and fields


def _raw_manifest(root, doc) -> None:
    m = root / ".archivist" / "manifest.json"
    m.parent.mkdir(parents=True, exist_ok=True)
    m.write_text(json.dumps(doc), encoding="utf-8")


ENTRY = {"kind": "entity", "hash": "sha256:" + "1" * 64, "sources": []}


@pytest.mark.parametrize(
    "doc",
    [
        {"version": "1", "files": {"_E.md": ENTRY}},
        {"version": None, "files": {"_E.md": ENTRY}},
        {"files": {"_E.md": ENTRY}},
        {"version": 1.0, "files": {"_E.md": ENTRY}},
        {"version": True, "files": {"_E.md": ENTRY}},
        {"version": 1, "files": {"_E.md": ENTRY | {"corrections": []}}},
        {"version": 1, "files": {"_E.md": ENTRY | {"kind": "summary"}}},
        {"version": 1, "files": {"_E.md": ENTRY | {"kind": "Entity"}}},
    ],
    ids=["str-1", "null", "missing", "float-1.0", "bool-true", "unknown-field", "unknown-kind", "kind-case"],
)
def test_bad_manifest_raises_manifest_error(S, E, notes, state, doc):
    write(notes, "a.md", "a")
    _raw_manifest(notes, doc)
    for what, fn in [("Manifest.load", lambda: S.Manifest.load(notes)),
                     ("scan", lambda: S.scan(notes, state_path=state))]:
        try:
            fn()
        except E.ManifestError:
            continue
        raise AssertionError(f"{what} with a bad manifest\n  input:    {json.dumps(doc)}\n"
                             f"  expected: ManifestError\n  actual:   no exception")


def test_manifest_version_int_1_ok(S, notes):
    _raw_manifest(notes, {"version": 1, "files": {"_E.md": ENTRY}})
    expect(tuple(e.path for e in S.Manifest.load(notes).entries()), ("_E.md",), "version 1 loads", ENTRY)


# =========================================================================== P-32: default state path


@pytest.mark.skipif(not IS_LINUX, reason="XDG_DATA_HOME redirection is Linux-specific")
@pytest.mark.parametrize("folder", ["plain", "Notes Café ñ 日本"])
def test_default_state_path_dir_is_sha256_of_utf8_root(S, tmp_path, monkeypatch, folder):
    import platformdirs

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    real = tmp_path / folder
    real.mkdir()
    (real / "sub").mkdir()
    given = real / "sub" / ".."
    digest = hashlib.sha256(str(real.resolve()).encode("utf-8")).hexdigest()
    expected = pathlib.Path(platformdirs.user_data_dir("archivist")) / "vaults" / digest / "state.json"
    actual = pathlib.Path(S.default_state_path(given))
    expect(actual, expected, "default state path = user_data_dir/vaults/sha256(utf8 str(resolved root))/state.json",
           str(given))
    expect(actual.parent.name, digest, "state dir name", str(real.resolve()))


# =========================================================================== P-33: existence for orphan checks


@pytest.mark.parametrize(
    "source,setup",
    [
        ("sub/.hidden.md", lambda n: write(n, "sub/.hidden.md", "h")),
        (".obsidian", lambda n: write(n, ".obsidian/app.json", "{}")),
        ("empty-dir", lambda n: (n / "empty-dir").mkdir()),
        ("_Other.md", lambda n: write(n, "_Other.md", generated_md("entity", "Other"))),
        ("data.bin", lambda n: write(n, "data.bin", b"\x00")),
    ],
    ids=["hidden-file", "hidden-folder", "empty-folder", "generated-file", "non-source-file"],
)
def test_any_existing_file_or_folder_prevents_orphan(S, notes, state, source, setup):
    setup(notes)
    text = generated_md("entity", "X")
    write(notes, "_X.md", text)
    write_manifest(notes, {"_X.md": ("entity", sha(text), [source])})
    r = S.scan(notes, state_path=state)
    expect(r.orphaned, (), f"source {source!r} exists on disk (any file or folder) -> not orphaned", notes)
    target = notes / source
    if target.is_dir():
        shutil.rmtree(target)
    else:
        target.unlink()
    r = S.scan(notes, state_path=state)
    expect(r.orphaned, ("_X.md",), f"after removing {source!r} -> orphaned", notes)

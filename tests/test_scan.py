"""Tests for archivist.scan (docs/contracts/scan.md). tmp_path folders only."""

from __future__ import annotations

import hashlib
import json
import os
import unicodedata
from pathlib import Path

import pydantic
import pytest

from archivist.errors import ArchivistError, ManifestError, StateError
from archivist.scan import (
    Manifest,
    ManifestEntry,
    ScanError,
    ScanResult,
    commit_state,
    default_state_path,
    hash_file,
    scan,
)

MARKER = "---\narchivist: companion\nsource: a.pdf\n---\nbody\n"


def sha(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def write(root: Path, rel: str, data: str | bytes = "x") -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        data = data.encode()
    path.write_bytes(data)
    return path


def snapshot(*folders: Path) -> dict[str, tuple[bytes | None, int]]:
    out = {}
    for folder in folders:
        if not folder.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(folder):
            for name in dirnames + filenames:
                p = Path(dirpath) / name
                st = p.lstat()
                data = p.read_bytes() if p.is_file() and not p.is_symlink() else None
                out[str(p)] = (data, st.st_mtime_ns)
    return out


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    root = tmp_path / "notes"
    root.mkdir()
    return root


@pytest.fixture
def state(tmp_path: Path) -> Path:
    return tmp_path / "appdata" / "state.json"


@pytest.fixture(autouse=True)
def xdg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Never touch the real app-data folder."""
    data_home = tmp_path / "xdg-data"
    monkeypatch.setenv("XDG_DATA_HOME", str(data_home))
    return data_home


def check(actual, expected, what: str) -> None:
    assert actual == expected, f"{what}: expected {expected!r}, actual {actual!r}"


# --- hashing and default path -------------------------------------------------


def test_hash_file_matches_sha256(vault: Path) -> None:
    data = b"hello\x00world\n" * 10000
    path = write(vault, "a.bin", data)
    check(hash_file(path), sha(data), "hash of a.bin")
    check(hash_file(str(path)), sha(data), "hash via str path")
    empty = write(vault, "e.txt", b"")
    check(hash_file(empty), sha(b""), "hash of empty file")


def test_hash_file_missing_raises_oserror(vault: Path) -> None:
    with pytest.raises(FileNotFoundError):
        hash_file(vault / "nope.txt")


def test_default_state_path_uses_platformdirs(vault: Path, xdg: Path) -> None:
    digest = hashlib.sha256(str(vault.resolve()).encode()).hexdigest()
    expected = xdg / "archivist" / "vaults" / digest / "state.json"
    check(default_state_path(vault), expected, "default state path")
    check(default_state_path(str(vault)), expected, "default state path (str)")
    assert not xdg.exists(), "default_state_path must not create folders"


def test_root_must_be_existing_folder(tmp_path: Path, state: Path) -> None:
    missing = tmp_path / "missing"
    a_file = write(tmp_path, "file.md")
    for bad in (missing, a_file):
        with pytest.raises(ArchivistError):
            scan(bad, state_path=state)
        with pytest.raises(ArchivistError):
            commit_state(bad, [], state_path=state)
        with pytest.raises(ArchivistError):
            Manifest.load(bad)
        with pytest.raises(ArchivistError):
            default_state_path(bad)
    assert not state.exists()


# --- source selection ---------------------------------------------------------


def test_new_sources_and_extension_filter(vault: Path, state: Path) -> None:
    for rel in [
        "a.md", "b.MARKDOWN", "c.txt", "sub/d.PDF", "sub/deep/e.jpeg", "f.png",
        "g.webp", "h.tif", "i.tiff", "j.bmp", "k.gif", "l.jpg", "m.mp3", "n.m4a",
        "o.wav", "p.ogg", "q.oga", "r.opus", "s.flac", "t.aac",
    ]:
        write(vault, rel)
    for rel in ["x.docx", "y.py", "noext", "z.md.bak"]:
        write(vault, rel)
    result = scan(vault, state_path=state)
    expected = tuple(sorted([
        "a.md", "b.MARKDOWN", "c.txt", "sub/d.PDF", "sub/deep/e.jpeg", "f.png",
        "g.webp", "h.tif", "i.tiff", "j.bmp", "k.gif", "l.jpg", "m.mp3", "n.m4a",
        "o.wav", "p.ogg", "q.oga", "r.opus", "s.flac", "t.aac",
    ]))
    check(result.new, expected, "new")
    assert result.stale, "no state yet -> stale"
    for name in ("changed", "deleted", "orphaned", "edited", "missing", "errors"):
        check(getattr(result, name), (), name)


def test_hidden_paths(vault: Path, state: Path) -> None:
    write(vault, "a.md")
    write(vault, ".hidden.md")
    write(vault, ".obsidian/x.md")
    write(vault, "sub/.git/y.txt")
    write(vault, ".archivist/z.md")
    write(vault, "sub/.archivist/w.md")
    check(scan(vault, state_path=state).new, ("a.md",), "new without hidden")
    check(
        scan(vault, state_path=state, include_hidden=True).new,
        (".hidden.md", ".obsidian/x.md", "a.md", "sub/.git/y.txt"),
        "new with include_hidden",
    )


def test_symlinks_are_skipped(vault: Path, tmp_path: Path, state: Path) -> None:
    outside = tmp_path / "outside"
    write(outside, "secret.md")
    write(vault, "real.md")
    (vault / "link.md").symlink_to(vault / "real.md")
    (vault / "linkdir").symlink_to(outside, target_is_directory=True)
    (vault / "dangling.md").symlink_to(vault / "nothing.md")
    check(scan(vault, state_path=state).new, ("real.md",), "new")


def test_generated_files_are_not_sources(vault: Path, state: Path) -> None:
    write(vault, "note.md", "plain\n")
    write(vault, "gen.md", MARKER)
    write(vault, "gen_crlf.MD", MARKER.replace("\n", "\r\n"))
    write(vault, "gen_bom.md", "\ufeff" + MARKER)
    write(vault, "gen_empty.md", "---\narchivist:\n---\n")
    write(vault, "indented.md", "---\n  archivist: companion\n---\n")
    write(vault, "not_closed.md", "---\narchivist: companion\nno end\n")
    write(vault, "nested.md", "---\nmeta:\n  archivist: x\n---\n")
    write(vault, "late.md", "\n---\narchivist: companion\n---\n")
    write(vault, "marker.txt", MARKER)  # only .md files are checked
    write(vault, "listed.md", "listed in the manifest\n")
    m = Manifest.load(vault)
    m.record(ManifestEntry(path="listed.md", kind="entity", hash=sha(b"listed in the manifest\n")))
    m.save()
    check(
        scan(vault, state_path=state).new,
        ("indented.md", "late.md", "marker.txt", "nested.md", "not_closed.md", "note.md"),
        "new",
    )


def test_nfc_paths(vault: Path, state: Path) -> None:
    nfd = unicodedata.normalize("NFD", "café.md")
    write(vault, nfd)
    result = scan(vault, state_path=state)
    check(result.new, (unicodedata.normalize("NFC", "café.md"),), "new (NFC)")


# --- state record -------------------------------------------------------------


def test_commit_then_clean(vault: Path, state: Path) -> None:
    write(vault, "a.md")
    write(vault, "sub/b.pdf", b"%PDF")
    first = scan(vault, state_path=state)
    commit_state(vault, first.new, state_path=state)
    assert state.exists()
    second = scan(vault, state_path=state)
    expected = ScanResult(
        new=(), changed=(), deleted=(), orphaned=(), edited=(), missing=(),
        errors=(), stale=False,
    )
    check(second, expected, "scan after commit")
    data = json.loads(state.read_text())
    check(data["version"], 1, "state version")
    check(data["root"], str(vault.resolve()), "state root")
    check(sorted(data["files"]), ["a.md", "sub/b.pdf"], "state files")
    check(data["files"]["sub/b.pdf"]["hash"], sha(b"%PDF"), "recorded hash")
    leftovers = [p.name for p in state.parent.iterdir() if p.name != "state.json"]
    check(leftovers, [], "temp files left next to state")


def test_empty_vault_commit_makes_it_fresh(vault: Path, state: Path) -> None:
    assert scan(vault, state_path=state).stale
    commit_state(vault, [], state_path=state)
    check(scan(vault, state_path=state).stale, False, "stale after empty commit")


def test_changed_vs_touched(vault: Path, state: Path) -> None:
    a = write(vault, "a.md", "one\n")
    b = write(vault, "b.md", "two\n")
    commit_state(vault, ["a.md", "b.md"], state_path=state)
    a.write_text("ONE, edited\n")
    st = b.stat()
    os.utime(b, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    result = scan(vault, state_path=state)
    check(result.changed, ("a.md",), "changed")
    check(result.new, (), "new")
    assert result.stale
    commit_state(vault, ["a.md"], state_path=state)
    check(scan(vault, state_path=state).stale, False, "stale after commit")


def test_same_size_and_mtime_is_not_hashed(vault: Path, state: Path) -> None:
    a = write(vault, "a.md", "aaaa")
    commit_state(vault, ["a.md"], state_path=state)
    st = a.stat()
    a.write_text("bbbb")
    os.utime(a, ns=(st.st_atime_ns, st.st_mtime_ns))
    check(scan(vault, state_path=state).changed, (), "changed (P-12 shortcut)")


def test_deleted_and_commit_removes(vault: Path, state: Path) -> None:
    write(vault, "a.md")
    write(vault, "b.md")
    write(vault, "c.md", "plain")
    commit_state(vault, ["a.md", "b.md", "c.md"], state_path=state)
    (vault / "a.md").unlink()
    write(vault, "c.md", MARKER)  # became an app-owned file
    result = scan(vault, state_path=state)
    check(result.deleted, ("a.md", "c.md"), "deleted")
    commit_state(vault, ["a.md", "c.md"], state_path=state)
    result = scan(vault, state_path=state)
    check(result.deleted, (), "deleted after commit")
    check(result.stale, False, "stale")
    files = json.loads(state.read_text())["files"]
    check(sorted(files), ["b.md"], "state files")


def test_commit_leaves_other_paths_alone(vault: Path, state: Path) -> None:
    write(vault, "a.md", "1")
    write(vault, "b.md", "1")
    commit_state(vault, ["a.md", "b.md"], state_path=state)
    write(vault, "a.md", "22")
    write(vault, "b.md", "22")
    commit_state(vault, ["a.md"], state_path=state)
    check(scan(vault, state_path=state).changed, ("b.md",), "changed")


def test_commit_ignores_non_sources(vault: Path, state: Path) -> None:
    write(vault, "a.docx")
    write(vault, ".archivist/x.md")
    write(vault, "gen.md", "\ufeff" + MARKER.replace("\n", "\r\n"))
    write(vault, "real.md")
    (vault / "link.md").symlink_to(vault / "real.md")
    (vault / "linkdir").symlink_to(vault, target_is_directory=True)
    commit_state(
        vault,
        ["a.docx", ".archivist/x.md", "nope.md", "gen.md", "link.md", "linkdir/real.md"],
        state_path=state,
    )
    check(json.loads(state.read_text())["files"], {}, "state files")


@pytest.mark.parametrize(
    "bad", ["/abs.md", "../x.md", "a/../b.md", "a\\b.md", "./a.md", "a//b.md", "a/./b.md", ""]
)
def test_commit_rejects_malformed_paths(vault: Path, state: Path, bad: str) -> None:
    write(vault, "a.md")
    with pytest.raises(ArchivistError):
        commit_state(vault, ["a.md", bad], state_path=state)
    with pytest.raises(ArchivistError):
        commit_state(vault, {bad: sha(b"x")}, state_path=state)
    assert not state.exists(), f"state written despite malformed path {bad!r}"


@pytest.mark.skipif(os.name != "posix", reason="literal backslash and drive-like names are POSIX-only")
def test_commit_accepts_literal_posix_names_that_look_like_windows_paths(vault: Path, state: Path) -> None:
    names = ["a\\b.md", "C:notes.md", "D:/n.md"]
    for name in names:
        write(vault, name)
    for bad in ("x\\y.md", "E:missing.md"):
        with pytest.raises(ArchivistError):
            commit_state(vault, [bad], state_path=state)
    commit_state(vault, names, state_path=state)
    check(sorted(json.loads(state.read_text())["files"]), sorted(names), "literal names recorded")
    (vault / "a\\b.md").unlink()
    commit_state(vault, ["a\\b.md"], state_path=state)  # a recorded name can be dropped
    check(sorted(json.loads(state.read_text())["files"]), ["C:notes.md", "D:/n.md"], "deleted name dropped")


def test_commit_hidden_follows_include_hidden(vault: Path, state: Path) -> None:
    write(vault, ".h.md")
    write(vault, ".obsidian/n.md")
    commit_state(vault, [".h.md", ".obsidian/n.md"], state_path=state)
    check(json.loads(state.read_text())["files"], {}, "state without include_hidden")
    commit_state(vault, [".h.md", ".obsidian/n.md"], state_path=state, include_hidden=True)
    check(
        sorted(json.loads(state.read_text())["files"]),
        [".h.md", ".obsidian/n.md"],
        "state with include_hidden",
    )
    result = scan(vault, state_path=state, include_hidden=True)
    check(result.stale, False, "stale with include_hidden")
    # without include_hidden the records are no longer sources -> deleted
    check(scan(vault, state_path=state).deleted, (".h.md", ".obsidian/n.md"), "deleted")
    commit_state(vault, [".h.md"], state_path=state)
    check(sorted(json.loads(state.read_text())["files"]), [".obsidian/n.md"], "after removal")


def test_commit_with_expected_hashes(vault: Path, state: Path) -> None:
    write(vault, "a.md", "v1")
    write(vault, "b.md", "v1")
    write(vault, "c.md", "v1")
    commit_state(vault, {"a.md": sha(b"v1"), "b.md": sha(b"v1")}, state_path=state)
    check(scan(vault, state_path=state).new, ("c.md",), "new after first commit")
    # the sync processed v1, but the user edited b.md and c.md meanwhile
    write(vault, "b.md", "v2, edited during sync")
    write(vault, "c.md", "v2, edited during sync")
    commit_state(
        vault, {"b.md": sha(b"v1"), "c.md": sha(b"v1"), "a.md": sha(b"v1")}, state_path=state
    )
    result = scan(vault, state_path=state)
    check(result.changed, ("b.md",), "changed (old record kept)")
    check(result.new, ("c.md",), "new (absence kept)")
    commit_state(vault, {"b.md": hash_file(vault / "b.md")}, state_path=state)
    check(scan(vault, state_path=state).changed, (), "changed after matching commit")
    # a vanished path is removed even with an expected hash
    (vault / "a.md").unlink()
    commit_state(vault, {"a.md": sha(b"v1")}, state_path=state)
    check(sorted(json.loads(state.read_text())["files"]), ["b.md"], "state files")


def test_nfd_names_found_by_nfc_path(vault: Path, state: Path) -> None:
    nfc = unicodedata.normalize("NFC", "Ångström/café.md")
    nfd = unicodedata.normalize("NFD", nfc)
    assert nfc != nfd
    write(vault, nfd, "note")
    gen_nfc = unicodedata.normalize("NFC", "Ångström/café.md.md")
    write(vault, unicodedata.normalize("NFD", gen_nfc), MARKER + "edited\n")
    names = os.listdir(vault)
    if unicodedata.normalize("NFD", "Ångström") not in names:
        pytest.skip("file system normalises names")
    result = scan(vault, state_path=state)
    check(result.new, (nfc,), "new")
    commit_state(vault, {nfc: sha(b"note")}, state_path=state)
    check(sorted(json.loads(state.read_text())["files"]), [nfc], "state files")
    m = Manifest.load(vault)
    m.record(ManifestEntry(path=gen_nfc, kind="companion", hash=sha(MARKER.encode()), sources=(nfc,)))
    m.save()
    result = scan(vault, state_path=state)
    check(result.missing, (), "missing")
    check(result.orphaned, (), "orphaned")
    check(result.edited, (gen_nfc,), "edited")
    check(result.new, (), "new")


def test_corrupt_state_raises(vault: Path, state: Path) -> None:
    state.parent.mkdir(parents=True)
    for content in ("{not json", '{"version": 99, "root": "/", "files": {}}', "[]"):
        state.write_text(content)
        with pytest.raises(StateError):
            scan(vault, state_path=state)
        with pytest.raises(StateError):
            commit_state(vault, [], state_path=state)
        check(state.read_text(), content, "state file must stay untouched")


def test_default_state_path_is_used(vault: Path, xdg: Path) -> None:
    write(vault, "a.md")
    assert scan(vault).stale
    assert not xdg.exists(), "scan must not create the app-data folder"
    commit_state(vault, ["a.md"])
    assert default_state_path(vault).is_file()
    check(scan(vault).stale, False, "stale with default state path")


# --- manifest -----------------------------------------------------------------


def test_manifest_roundtrip(vault: Path) -> None:
    m = Manifest.load(vault)
    check(m.entries(), (), "entries of missing manifest")
    assert not (vault / ".archivist").exists()
    b = ManifestEntry(path="b.pdf.md", kind="companion", hash=sha(b"b"), sources=("b.pdf",))
    a = ManifestEntry(path="_A.md", kind="entity", hash=sha(b"a"))
    m.record(b)
    m.record(a)
    m.record(b.model_copy(update={"hash": sha(b"b2")}))
    m.remove("nothing.md")
    check([e.path for e in m.entries()], ["_A.md", "b.pdf.md"], "sorted entries")
    check(m.get("b.pdf.md").hash, sha(b"b2"), "replaced entry")
    check(m.get("zzz"), None, "absent entry")
    m.save()
    path = vault / ".archivist" / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    check(
        data,
        {
            "version": 1,
            "files": {
                "_A.md": {"kind": "entity", "hash": sha(b"a"), "sources": []},
                "b.pdf.md": {"kind": "companion", "hash": sha(b"b2"), "sources": ["b.pdf"]},
            },
        },
        "manifest json",
    )
    check(sorted(p.name for p in path.parent.iterdir()), ["manifest.json"], "files in .archivist")
    loaded = Manifest.load(vault)
    check(loaded.entries(), m.entries(), "entries after reload")
    loaded.remove("_A.md")
    loaded.save()
    check([e.path for e in Manifest.load(vault).entries()], ["b.pdf.md"], "after remove")


@pytest.mark.parametrize(
    "content",
    [
        "{oops",
        '{"version": 2, "files": {}}',
        '{"version": "1", "files": {}}',
        '{"version": null, "files": {}}',
        '{"version": 1.0, "files": {}}',
        '{"version": true, "files": {}}',
        '{"files": {}}',
        '{"version": 1, "files": {}, "extra": 1}',
        '{"version": 1, "files": {"a.md": {"kind": "entity", "hash": "x", "sources": [], "z": 1}}}',
        '{"version": 1, "files": {"a.md": {"kind": "bogus", "hash": "x", "sources": []}}}',
        '{"version": 1, "files": {"a.md": {"kind": "entity"}}}',
        '{"version": 1, "files": {"../a.md": {"kind": "entity", "hash": "x", "sources": []}}}',
    ],
)
def test_bad_manifest_raises(vault: Path, state: Path, content: str) -> None:
    write(vault, ".archivist/manifest.json", content)
    with pytest.raises(ManifestError):
        Manifest.load(vault)
    with pytest.raises(ManifestError):
        scan(vault, state_path=state)


def test_manifest_lists(vault: Path, state: Path) -> None:
    write(vault, "src/kept.pdf", b"%PDF")
    write(vault, "src/edited.pdf", b"%PDF")
    write(vault, "folder/x.md", "note")
    for rel in ["src/kept.pdf.md", "src/edited.pdf.md", "folder/folder.md", "_E.md"]:
        write(vault, rel, MARKER)
    write(vault, "src/orphan.pdf.md", MARKER)
    write(vault, "gone/old.pdf.md", MARKER)
    write(vault, "src/edited.pdf.md", MARKER + "user fix\n")
    m = Manifest.load(vault)
    h = sha(MARKER.encode())
    m.record(ManifestEntry(path="src/kept.pdf.md", kind="companion", hash=h, sources=("src/kept.pdf",)))
    m.record(ManifestEntry(path="src/edited.pdf.md", kind="companion", hash=h, sources=("src/edited.pdf",)))
    m.record(ManifestEntry(path="src/orphan.pdf.md", kind="companion", hash=h, sources=("src/orphan.pdf",)))
    # orphaned wins over missing (P-13): the generated file is gone too
    m.record(ManifestEntry(path="gone/x.pdf.md", kind="companion", hash=h, sources=("gone/x.pdf",)))
    m.record(ManifestEntry(path="folder/folder.md", kind="folder_summary", hash=h, sources=("folder",)))
    m.record(ManifestEntry(path="_aliases.md", kind="aliases", hash=h, sources=("",)))
    m.record(ManifestEntry(path="_E.md", kind="entity", hash=h))
    m.record(ManifestEntry(path="_Missing.md", kind="entity", hash=h))
    m.save()
    result = scan(vault, state_path=state)
    check(result.orphaned, ("gone/x.pdf.md", "src/orphan.pdf.md"), "orphaned")
    check(result.missing, ("_Missing.md", "_aliases.md"), "missing")
    check(result.edited, ("src/edited.pdf.md",), "edited")
    # gone/old.pdf.md carries the marker but no manifest entry -> not a source
    check(result.new, ("folder/x.md", "src/edited.pdf", "src/kept.pdf"), "new")
    check(result.errors, (), "errors")


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs POSIX non-root")
def test_unreadable_file_is_an_error(vault: Path, state: Path) -> None:
    write(vault, "ok.md")
    bad = write(vault, "bad.md")
    commit_state(vault, ["ok.md", "bad.md"], state_path=state)
    write(vault, "bad.md", "edited, so its size differs and it must be opened")
    write(vault, "locked/old.md")
    commit_state(vault, ["locked/old.md"], state_path=state)
    write(vault, "new_bad.txt")
    (vault / "new_bad.txt").chmod(0)
    bad.chmod(0)
    locked = vault / "locked"
    write(vault, "locked/inner.md")
    locked.chmod(0)
    try:
        result = scan(vault, state_path=state)
    finally:
        bad.chmod(0o644)
        (vault / "new_bad.txt").chmod(0o644)
        locked.chmod(0o755)
    check([e.path for e in result.errors], ["bad.md", "locked", "new_bad.txt"], "error paths")
    assert all(isinstance(e, ScanError) and e.message for e in result.errors), result.errors
    check(result.new, (), "new")
    check(result.deleted, (), "deleted")


# --- safety and typed objects -------------------------------------------------


def test_scan_writes_nothing(vault: Path, state: Path, xdg: Path, tmp_path: Path) -> None:
    write(vault, "a.md")
    write(vault, "b.md")
    write(vault, "gen.md", MARKER)
    commit_state(vault, ["a.md", "b.md"], state_path=state)
    m = Manifest.load(vault)
    m.record(ManifestEntry(path="gen.md", kind="entity", hash=sha(b"old")))
    m.save()
    write(vault, "b.md", "changed")
    before = snapshot(tmp_path)
    scan(vault, state_path=state, include_hidden=True)
    scan(vault)
    hash_file(vault / "a.md")
    check(snapshot(tmp_path), before, "files after scan")


def test_typed_objects_are_strict(vault: Path, state: Path) -> None:
    with pytest.raises(pydantic.ValidationError):
        ManifestEntry(path="a.md", kind="other", hash="x")
    with pytest.raises(pydantic.ValidationError):
        ManifestEntry(path="a.md", kind="entity", hash="x", extra=1)
    with pytest.raises(pydantic.ValidationError):
        ManifestEntry(path="a.md", kind="entity", hash="x", sources=["a"])
    with pytest.raises(pydantic.ValidationError):
        ManifestEntry(path="../a.md", kind="entity", hash="x")
    entry = ManifestEntry(path="a.md", kind="entity", hash="x")
    check(entry.sources, (), "default sources")
    with pytest.raises(pydantic.ValidationError):
        entry.path = "b.md"
    result = scan(vault, state_path=state)
    assert isinstance(result, ScanResult)
    with pytest.raises(pydantic.ValidationError):
        result.stale = False


# --- round 3: symlink safety, cheap rescans, stat cache, lock (P-45..P-48) ----

posix_non_root = pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason="needs POSIX non-root"
)


def test_save_refuses_symlinked_app_dir(vault: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    write(outside, "manifest.json", '{"version": 1, "files": {"x.md": '
          '{"kind": "entity", "hash": "sha256:0", "sources": []}}}')
    before = snapshot(outside)
    (vault / ".archivist").symlink_to(outside, target_is_directory=True)
    m = Manifest.load(vault)
    check(m.entries(), (), "entries read through a symlinked .archivist")
    m.record(ManifestEntry(path="_E.md", kind="entity", hash=sha(b"e")))
    with pytest.raises(ManifestError):
        m.save()
    check(snapshot(outside), before, "outside folder after refused save")
    assert (vault / ".archivist").is_symlink()


def test_save_refuses_app_dir_that_is_a_file(vault: Path) -> None:
    write(vault, ".archivist", "not a folder")
    m = Manifest(vault)
    m.record(ManifestEntry(path="_E.md", kind="entity", hash=sha(b"e")))
    with pytest.raises(ManifestError):
        m.save()
    check((vault / ".archivist").read_text(), "not a folder", ".archivist file content")


def test_save_replaces_symlinked_manifest_file_not_its_target(vault: Path, tmp_path: Path) -> None:
    target = write(tmp_path, "outside/target.json", "precious")
    (vault / ".archivist").mkdir()
    (vault / ".archivist" / "manifest.json").symlink_to(target)
    check(Manifest.load(vault).entries(), (), "entries via symlinked manifest.json")
    m = Manifest(vault)
    m.record(ManifestEntry(path="_E.md", kind="entity", hash=sha(b"e")))
    m.save()
    check(target.read_text(), "precious", "symlink target after save")
    assert not (vault / ".archivist" / "manifest.json").is_symlink()
    check([e.path for e in Manifest.load(vault).entries()], ["_E.md"], "entries")


@posix_non_root
def test_manifest_checks_never_follow_symlinks(vault: Path, tmp_path: Path, state: Path) -> None:
    outside = tmp_path / "outside"
    secret = write(outside, "x.md.md", MARKER)
    write(outside, "src.pdf", b"%PDF")
    (vault / "linked").symlink_to(outside, target_is_directory=True)
    (vault / "direct.md").symlink_to(secret)
    write(vault, "gen.md", MARKER)
    h = sha(MARKER.encode())
    m = Manifest.load(vault)
    m.record(ManifestEntry(path="linked/x.md.md", kind="companion", hash=h))
    m.record(ManifestEntry(path="direct.md", kind="entity", hash=h))
    m.record(ManifestEntry(path="gen.md", kind="companion", hash=h, sources=("linked/src.pdf",)))
    m.save()
    manifest_json = json.loads((vault / ".archivist" / "manifest.json").read_text())
    for rel in ("linked/x.md.md", "direct.md"):
        assert "size" not in manifest_json["files"][rel], (rel, manifest_json["files"][rel])
    secret.chmod(0)  # reading it would show up as an error
    try:
        result = scan(vault, state_path=state)
    finally:
        secret.chmod(0o644)
    check(result.missing, ("direct.md", "linked/x.md.md"), "missing")
    check(result.orphaned, ("gen.md",), "orphaned")
    check(result.edited, (), "edited")
    check(result.errors, (), "errors")


@posix_non_root
def test_unchanged_sources_are_not_opened(vault: Path, state: Path) -> None:
    count = 5000
    paths = []
    for i in range(count):
        rel = f"d{i % 50}/n{i}.md" if i % 2 else f"d{i % 50}/n{i}.txt"
        write(vault, rel, f"---\ntitle: {i}\n---\nnote {i}\n")
        paths.append(rel)
    commit_state(vault, paths, state_path=state)
    edited = vault / "d1/n1.md"
    edited.write_text("edited content, different size\n")
    for rel in paths:
        (vault / rel).chmod(0)  # chmod changes neither size nor mtime
    try:
        result = scan(vault, state_path=state)
    finally:
        for rel in paths:
            (vault / rel).chmod(0o644)
    # only the edited file (size differs) had to be opened
    check([e.path for e in result.errors], ["d1/n1.md"], "error paths")
    check(result.changed, (), "changed")
    check(result.new, (), "new")
    check(result.deleted, (), "deleted")


def test_marker_check_reads_at_most_64k(vault: Path, state: Path) -> None:
    filler = "x: y\n" * 14000  # ~70 KiB
    write(vault, "late_close.md", "---\narchivist: companion\n" + filler + "---\n")
    write(vault, "early_close.md", "---\narchivist: companion\n---\n" + filler)
    check(scan(vault, state_path=state).new, ("late_close.md",), "new")


def test_manifest_stat_cache(vault: Path, state: Path) -> None:
    gen = write(vault, "a.pdf.md", MARKER)
    h = sha(MARKER.encode())
    m = Manifest.load(vault)
    m.record(ManifestEntry(path="a.pdf.md", kind="companion", hash=h))
    m.record(ManifestEntry(path="_wrong.md", kind="entity", hash=sha(b"other")))
    write(vault, "_wrong.md", MARKER)
    m.record(ManifestEntry(path="_wrong.md", kind="entity", hash=sha(b"other")))
    m.record(ManifestEntry(path="_later.md", kind="entity", hash=h))  # not on disk yet
    m.save()
    files = json.loads((vault / ".archivist" / "manifest.json").read_text())["files"]
    st = gen.stat()
    check(
        (files["a.pdf.md"].get("size"), files["a.pdf.md"].get("mtime_ns")),
        (st.st_size, st.st_mtime_ns),
        "stat cache of a.pdf.md",
    )
    for rel in ("_wrong.md", "_later.md"):
        assert "size" not in files[rel] and "mtime_ns" not in files[rel], (rel, files[rel])
    # the cache survives load/save without record()
    Manifest.load(vault).save()
    files2 = json.loads((vault / ".archivist" / "manifest.json").read_text())["files"]
    check(files2, files, "manifest after load/save round trip")
    result = scan(vault, state_path=state)
    check(result.edited, ("_wrong.md",), "edited")
    check(result.missing, ("_later.md",), "missing")
    # same size, new mtime: cache miss -> hashed -> edited
    gen.write_text(MARKER.replace("body", "BODY"))
    os.utime(gen, ns=(st.st_atime_ns, st.st_mtime_ns + 7_000_000_000))
    check(scan(vault, state_path=state).edited, ("_wrong.md", "a.pdf.md"), "edited after change")


@posix_non_root
def test_manifest_stat_cache_skips_hashing(vault: Path, state: Path) -> None:
    gen = write(vault, "a.pdf.md", MARKER)
    m = Manifest.load(vault)
    m.record(ManifestEntry(path="a.pdf.md", kind="companion", hash=sha(MARKER.encode())))
    m.save()
    gen.chmod(0)  # hashing it would fail and show up as an error
    try:
        result = scan(vault, state_path=state)
    finally:
        gen.chmod(0o644)
    check(result.errors, (), "errors")
    check(result.edited, (), "edited")


def test_manifest_without_stat_cache_is_valid(vault: Path, state: Path) -> None:
    write(vault, "a.pdf.md", MARKER + "user fix\n")
    write(vault, ".archivist/manifest.json", json.dumps({
        "version": 1,
        "files": {"a.pdf.md": {"kind": "companion", "hash": sha(MARKER.encode()), "sources": []}},
    }))
    check([e.path for e in Manifest.load(vault).entries()], ["a.pdf.md"], "entries")
    check(scan(vault, state_path=state).edited, ("a.pdf.md",), "edited")


def test_concurrent_writes_are_serialised(vault: Path, state: Path) -> None:
    import threading

    for i in range(20):
        write(vault, f"n{i}.md", f"note {i}")
    errors: list[BaseException] = []

    def commit(i: int) -> None:
        try:
            commit_state(vault, [f"n{i}.md"], state_path=state)
            m = Manifest.load(vault)
            m.record(ManifestEntry(path=f"_E{i}.md", kind="entity", hash=sha(b"x")))
            m.save()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=commit, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    check(errors, [], "errors in threads")
    files = json.loads(state.read_text())["files"]
    check(sorted(files), sorted(f"n{i}.md" for i in range(20)), "state files")
    leftovers = [p.name for p in state.parent.iterdir() if p.name != "state.json"]
    leftovers += [p.name for p in (vault / ".archivist").iterdir() if p.name != "manifest.json"]
    check(leftovers, [], "temp files left")

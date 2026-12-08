"""hash_file and default_state_path."""

from __future__ import annotations

import hashlib
import os
import pathlib
import re

import pytest

from scan_helpers import IS_LINUX, check, expect, sha, write

HASH_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"hello\n",
        "Grimble the NPC — café\n".encode("utf-8"),
        bytes(range(256)) * 4,
        b"\r\n\x00\xff" * 1000,
    ],
    ids=["empty", "ascii", "utf8", "all-bytes", "binary"],
)
def test_hash_file_matches_hashlib(S, tmp_path, data):
    p = write(tmp_path, "f.bin", data)
    expected = "sha256:" + hashlib.sha256(data).hexdigest()
    actual = S.hash_file(p)
    expect(actual, expected, "hash_file must be 'sha256:' + sha256 hex", f"{len(data)} bytes {data[:20]!r}...")
    check(bool(HASH_RE.match(actual)), "hash format must be sha256: + 64 lowercase hex", data[:20],
          HASH_RE.pattern, actual)


def test_hash_file_large_file(S, tmp_path):
    data = os.urandom(1024 * 1024) * 5 + b"tail"  # > 5 MiB, forces chunked reading
    p = write(tmp_path, "big.bin", data)
    expect(S.hash_file(p), sha(data), "hash_file of a 5 MiB file", "5 MiB random file + b'tail'")


def test_hash_file_accepts_str_and_pathlike(S, tmp_path):
    p = write(tmp_path, "a.md", b"abc")
    expect(S.hash_file(str(p)), sha(b"abc"), "hash_file(str path)", str(p))
    expect(S.hash_file(p), sha(b"abc"), "hash_file(pathlib.Path)", repr(p))


def test_hash_file_non_ascii_name(S, tmp_path):
    p = write(tmp_path, "Café ñote.md", b"content")
    expect(S.hash_file(p), sha(b"content"), "hash_file on a non-ASCII file name", str(p))


def test_hash_file_writes_nothing(S, tmp_path):
    d = tmp_path / "d"
    p = write(d, "a.md", b"abc")
    before = sorted(os.listdir(d))
    S.hash_file(p)
    expect(sorted(os.listdir(d)), before, "hash_file must not create files", str(d))


# --------------------------------------------------------------------------- default_state_path


def _expected_default(root: pathlib.Path) -> pathlib.Path:
    import platformdirs

    digest = hashlib.sha256(str(root.resolve()).encode("utf-8")).hexdigest()
    return pathlib.Path(platformdirs.user_data_dir("archivist")) / "vaults" / digest / "state.json"


@pytest.mark.skipif(not IS_LINUX, reason="XDG_DATA_HOME redirection is Linux-specific")
def test_default_state_path_location(S, tmp_path, monkeypatch, notes):
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg))
    expected = _expected_default(notes)
    actual = S.default_state_path(notes)
    expect(pathlib.Path(actual), expected, "default_state_path", f"root={notes}, XDG_DATA_HOME={xdg}")
    check(isinstance(actual, pathlib.Path), "default_state_path must return pathlib.Path", notes,
          "pathlib.Path", type(actual))
    check(str(actual).startswith(str(xdg)), "default state path must be under the app-data folder",
          f"XDG_DATA_HOME={xdg}", f"prefix {xdg}", actual)
    check(not str(pathlib.Path(actual).resolve()).startswith(str(notes.resolve())),
          "state must live outside the notes folder", notes, "outside", actual)


@pytest.mark.skipif(not IS_LINUX, reason="XDG_DATA_HOME redirection is Linux-specific")
def test_default_state_path_uses_resolved_root(S, tmp_path, monkeypatch, notes):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    (notes / "sub").mkdir()
    via_str = S.default_state_path(str(notes))
    via_dots = S.default_state_path(notes / "sub" / "..")
    monkeypatch.chdir(notes.parent)
    via_relative = S.default_state_path("notes")
    expect(pathlib.Path(via_relative), pathlib.Path(via_str),
           "relative and absolute root must give the same state path", "root='notes' vs absolute")
    expect(pathlib.Path(via_dots), pathlib.Path(via_str),
           "root with '..' must give the same state path", f"{notes}/sub/..")
    other = tmp_path / "other"
    other.mkdir()
    check(pathlib.Path(S.default_state_path(other)) != pathlib.Path(via_str),
          "different roots must get different state paths", f"{notes} vs {other}", "different", via_str)


@pytest.mark.skipif(not IS_LINUX, reason="XDG_DATA_HOME redirection is Linux-specific")
def test_default_state_path_symlinked_root(S, tmp_path, monkeypatch, notes):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    link = tmp_path / "notes-link"
    try:
        os.symlink(notes, link, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks not supported")
    expect(pathlib.Path(S.default_state_path(link)), pathlib.Path(S.default_state_path(notes)),
           "a symlink to the root resolves to the same state path", f"{link} -> {notes}")


@pytest.mark.skipif(not IS_LINUX, reason="XDG_DATA_HOME redirection is Linux-specific")
def test_default_state_path_used_by_commit_and_scan(S, tmp_path, monkeypatch, notes):
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg))
    write(notes, "a.md", "# a\n")
    r1 = S.scan(notes)
    expect(r1.new, ("a.md",), "first scan with default state path", notes)
    check(not xdg.exists() or not any(xdg.rglob("*")), "scan must write nothing (no state file)",
          notes, "empty app-data dir", sorted(str(p) for p in xdg.rglob("*")) if xdg.exists() else [])
    S.commit_state(notes, ["a.md"])
    expected_path = _expected_default(notes)
    check(expected_path.is_file(), "commit_state without state_path writes the default state file",
          notes, str(expected_path), sorted(str(p) for p in xdg.rglob("*")) if xdg.exists() else [])
    r2 = S.scan(notes)
    expect((r2.new, r2.stale), ((), False), "rescan after commit with default state path (new, stale)", notes)

"""Unreadable files, bad roots, corrupt state."""

from __future__ import annotations

import os

import pytest

from scan_helpers import IS_POSIX, LISTS, check, expect, is_root, write

needs_chmod = pytest.mark.skipif(not IS_POSIX or is_root(),
                                 reason="chmod 000 has no effect on this platform or when running as root")


@pytest.fixture
def unreadable():
    made = []

    def make(p):
        os.chmod(p, 0)
        made.append(p)
        return p

    yield make
    for p in made:  # restore so tmp_path cleanup works
        try:
            os.chmod(p, 0o644)
        except OSError:
            pass


@needs_chmod
@pytest.mark.parametrize("name", ["locked.md", "locked.pdf", "sub/locked.m4a"])
def test_unreadable_file_reported_in_errors_only(S, notes, state, unreadable, name):
    write(notes, "a.md", "a")
    write(notes, "z/b.txt", "b")
    unreadable(write(notes, name, "secret"))
    r = S.scan(notes, state_path=state)
    expect(tuple(e.path for e in r.errors), (name,), "unreadable file appears in errors", f"{name} chmod 000")
    for lst in LISTS:
        check(name not in getattr(r, lst), f"unreadable file must not be in {lst}", f"{name} chmod 000",
              f"{name} absent", getattr(r, lst))
    expect(r.new, ("a.md", "z/b.txt"), "scan continues past an unreadable file", f"{name} chmod 000")
    msg = r.errors[0].message
    check(isinstance(msg, str) and msg.strip() != "", "error has a non-empty message", name, "non-empty str", msg)


@needs_chmod
def test_several_unreadable_files_sorted(S, notes, state, unreadable):
    write(notes, "ok.md", "ok")
    for n in ["c.md", "a/b.md", "B.txt"]:
        unreadable(write(notes, n, "x"))
    r = S.scan(notes, state_path=state)
    expect(tuple(e.path for e in r.errors), ("B.txt", "a/b.md", "c.md"), "errors sorted by path", notes)
    expect(r.new, ("ok.md",), "readable file still new", notes)


@needs_chmod
def test_unreadable_generated_candidate_in_errors(S, notes, state, unreadable):
    # An .md must be read to look for the frontmatter marker; if it can't be read it's an error.
    unreadable(write(notes, "maybe-generated.md", "---\narchivist: entity\n---\n"))
    r = S.scan(notes, state_path=state)
    expect(tuple(e.path for e in r.errors), ("maybe-generated.md",), "unreadable .md in errors", notes)
    expect(r.new, (), "and not in new", notes)


def test_nonexistent_root_raises(S, E, tmp_path, state):
    missing = tmp_path / "does-not-exist"
    with pytest.raises(E.ArchivistError):
        S.scan(missing, state_path=state)
    expect(missing.exists(), False, "scan of a missing root must not create it", str(missing))
    with pytest.raises(E.ArchivistError):
        S.commit_state(missing, ["a.md"], state_path=state)
    expect(state.exists(), False, "failed commit_state must not create a state file", str(missing))


def test_root_is_a_file_raises(S, E, tmp_path, state):
    f = write(tmp_path, "file.md", "x")
    with pytest.raises(E.ArchivistError):
        S.scan(f, state_path=state)


@pytest.mark.parametrize("content", [b"{not json", b"", b"\x00\xff\xfe garbage", b"[1, 2, 3]"],
                         ids=["truncated", "empty", "binary", "wrong-shape"])
def test_corrupt_state_raises_state_error(S, E, notes, state, content):
    write(notes, "a.md", "a")
    state.parent.mkdir(parents=True)
    state.write_bytes(content)
    with pytest.raises(E.StateError):
        S.scan(notes, state_path=state)
    expect(state.read_bytes(), content, "scan must not modify a corrupt state file", str(state))


def test_state_error_from_truncated_real_state(S, E, notes, state):
    write(notes, "a.md", "a")
    S.commit_state(notes, ["a.md"], state_path=state)
    data = state.read_bytes()
    state.write_bytes(data[: len(data) // 2])
    with pytest.raises(E.StateError):
        S.scan(notes, state_path=state)

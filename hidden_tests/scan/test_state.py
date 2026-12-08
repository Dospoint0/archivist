"""commit_state and the new / changed / deleted lists and the stale flag."""

from __future__ import annotations

import os

from scan_helpers import check, expect, summary, write


def _commit_all(S, notes, state):
    r = S.scan(notes, state_path=state)
    S.commit_state(notes, r.new + r.changed + r.deleted, state_path=state)
    return r


def _clean(r):
    return {"new": (), "changed": (), "deleted": (), "orphaned": (), "edited": (), "missing": (),
            "errors": (), "stale": False}


def _bump_mtime(p, seconds=10):
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + seconds * 1_000_000_000))


def test_commit_then_rescan_is_clean(S, notes, state):
    write(notes, "a.md", "# a\n")
    write(notes, "sub/b.pdf", b"%PDF fake")
    write(notes, "sub/deep/c.m4a", b"audio")
    r1 = S.scan(notes, state_path=state)
    expect(r1.new, ("a.md", "sub/b.pdf", "sub/deep/c.m4a"), "first scan new", notes)
    S.commit_state(notes, r1.new, state_path=state)
    check(state.is_file(), "commit_state creates the state file (and its parent folders)", notes,
          f"file at {state}", state.exists())
    r2 = S.scan(notes, state_path=state)
    expect(summary(r2), _clean(r2), "rescan after committing everything", notes)


def test_commit_state_accepts_any_iterable(S, notes, state):
    write(notes, "a.md", "a")
    write(notes, "b.md", "b")
    S.commit_state(notes, (p for p in ["a.md", "b.md"]), state_path=str(state))
    r = S.scan(notes, state_path=state)
    expect((r.new, r.stale), ((), False), "commit_state with a generator and str state_path", notes)


def test_commit_state_creates_nested_parent_folders(S, tmp_path, notes):
    state = tmp_path / "x" / "y" / "z" / "state.json"
    write(notes, "a.md", "a")
    S.commit_state(notes, ["a.md"], state_path=state)
    check(state.is_file(), "commit_state creates missing parent folders", notes, f"file {state}",
          sorted(str(p) for p in (tmp_path / "x").rglob("*")) if (tmp_path / "x").exists() else [])


def test_edit_content_is_changed(S, notes, state):
    p = write(notes, "a.md", "original\n")
    write(notes, "b.md", "other\n")
    _commit_all(S, notes, state)
    p.write_text("original, now edited with more text\n")
    r = S.scan(notes, state_path=state)
    expect(r.changed, ("a.md",), "content edited (size differs) -> changed", notes)
    expect((r.new, r.deleted), ((), ()), "edit: new and deleted", notes)
    expect(r.stale, True, "edit -> stale", notes)


def test_same_size_edit_with_new_mtime_is_changed(S, notes, state):
    p = write(notes, "a.md", "AAAA\n")
    _commit_all(S, notes, state)
    p.write_text("BBBB\n")
    _bump_mtime(p)
    r = S.scan(notes, state_path=state)
    expect(r.changed, ("a.md",), "same size, different content, different mtime -> changed", notes)
    expect(r.stale, True, "stale after same-size edit", notes)


def test_touch_is_not_changed(S, notes, state):
    p = write(notes, "a.md", "content\n")
    q = write(notes, "img.png", b"\x89PNG fake")
    _commit_all(S, notes, state)
    _bump_mtime(p, 3600)
    st = q.stat()
    os.utime(q, ns=(st.st_atime_ns, st.st_mtime_ns - 86_400 * 1_000_000_000))
    r = S.scan(notes, state_path=state)
    expect(summary(r), _clean(r), "mtime changed (forward and backward), same content -> not changed", notes)


def test_rewrite_identical_content_is_not_changed(S, notes, state):
    p = write(notes, "a.md", "same\n")
    _commit_all(S, notes, state)
    p.write_text("same\n")
    _bump_mtime(p)
    r = S.scan(notes, state_path=state)
    expect(summary(r), _clean(r), "file rewritten with identical bytes -> not changed", notes)


def test_touch_then_commit_still_clean(S, notes, state):
    p = write(notes, "a.md", "same\n")
    _commit_all(S, notes, state)
    _bump_mtime(p)
    S.commit_state(notes, ["a.md"], state_path=state)
    p.write_text("diff\n")  # same size, new content
    _bump_mtime(p, 20)
    r = S.scan(notes, state_path=state)
    expect(r.changed, ("a.md",), "after re-commit of a touched file, a later edit is still detected", notes)


def test_delete_is_deleted(S, notes, state):
    write(notes, "a.md", "a")
    p = write(notes, "sub/b.pdf", b"b")
    _commit_all(S, notes, state)
    p.unlink()
    (notes / "sub").rmdir()
    r = S.scan(notes, state_path=state)
    expect(r.deleted, ("sub/b.pdf",), "deleted source -> deleted", notes)
    expect((r.new, r.changed), ((), ()), "delete: new and changed", notes)
    expect(r.stale, True, "delete -> stale", notes)
    S.commit_state(notes, r.deleted, state_path=state)
    r2 = S.scan(notes, state_path=state)
    expect(summary(r2), _clean(r2), "commit_state of a deleted path removes its record", notes)


def test_rename_is_deleted_plus_new(S, notes, state):
    p = write(notes, "old.md", "x")
    _commit_all(S, notes, state)
    p.rename(notes / "new.md")
    r = S.scan(notes, state_path=state)
    expect((r.new, r.deleted, r.changed), (("new.md",), ("old.md",), ()), "rename -> (new, deleted, changed)",
           notes)


def test_file_becoming_hidden_or_unsupported_is_deleted(S, notes, state):
    write(notes, "a.md", "a")
    write(notes, "b.md", "b")
    _commit_all(S, notes, state)
    (notes / "a.md").rename(notes / ".a.md")
    (notes / "b.md").rename(notes / "b.docx")
    r = S.scan(notes, state_path=state)
    expect(r.deleted, ("a.md", "b.md"), "a path that is no longer a source is deleted", notes)
    expect(r.new, (), "hidden/unsupported files are not new", notes)


def test_partial_commit_new(S, notes, state):
    for n in ["a.md", "b.md", "c.md"]:
        write(notes, n, n)
    S.commit_state(notes, ["b.md"], state_path=state)
    r = S.scan(notes, state_path=state)
    expect(r.new, ("a.md", "c.md"), "partial commit: uncommitted paths stay new", notes)
    expect(r.stale, True, "partial commit -> still stale", notes)


def test_partial_commit_changed_and_deleted(S, notes, state):
    for n in ["a.md", "b.md", "c.md", "d.md"]:
        write(notes, n, n)
    _commit_all(S, notes, state)
    (notes / "a.md").write_text("a edited\n")
    (notes / "b.md").write_text("b edited\n")
    (notes / "c.md").unlink()
    (notes / "d.md").unlink()
    write(notes, "e.md", "e")
    write(notes, "f.md", "f")
    r1 = S.scan(notes, state_path=state)
    expect((r1.new, r1.changed, r1.deleted), (("e.md", "f.md"), ("a.md", "b.md"), ("c.md", "d.md")),
           "before partial commit (new, changed, deleted)", notes)
    S.commit_state(notes, ["a.md", "c.md", "e.md"], state_path=state)
    r2 = S.scan(notes, state_path=state)
    expect((r2.new, r2.changed, r2.deleted), (("f.md",), ("b.md",), ("d.md",)),
           "after commit_state(['a.md','c.md','e.md']): other paths untouched", notes)
    expect(r2.stale, True, "still stale", notes)


def test_partial_commit_keeps_old_record_of_uncommitted_change(S, notes, state):
    a = write(notes, "a.md", "v1")
    write(notes, "b.md", "b")
    _commit_all(S, notes, state)
    a.write_text("version 2 of a")
    S.commit_state(notes, ["b.md"], state_path=state)
    r = S.scan(notes, state_path=state)
    expect(r.changed, ("a.md",), "committing other paths must not refresh an uncommitted path's record", notes)


def test_scan_does_not_update_state(S, notes, state):
    write(notes, "a.md", "a")
    S.scan(notes, state_path=state)
    check(not state.exists(), "scan must not create the state file", notes, "no file", state.exists())
    r = S.scan(notes, state_path=state)
    expect((r.new, r.stale), (("a.md",), True), "second scan without commit is unchanged", notes)
    _commit_all(S, notes, state)
    before = state.read_bytes()
    (notes / "a.md").write_text("changed!")
    S.scan(notes, state_path=state)
    expect(state.read_bytes(), before, "scan must not modify the state file", notes)
    expect(S.scan(notes, state_path=state).changed, ("a.md",), "change persists across scans", notes)


def test_state_is_per_state_path(S, tmp_path, notes, state):
    write(notes, "a.md", "a")
    S.commit_state(notes, ["a.md"], state_path=state)
    other_state = tmp_path / "other-app-data" / "state.json"
    r = S.scan(notes, state_path=other_state)
    expect((r.new, r.stale), (("a.md",), True), "a different state_path has no record yet", notes)


def test_explicit_state_path_leaves_app_data_alone(S, notes, state, xdg_guard):
    write(notes, "a.md", "a")
    S.scan(notes, state_path=state)
    S.commit_state(notes, ["a.md"], state_path=state)
    S.scan(notes, state_path=state)
    leaked = sorted(str(p) for p in xdg_guard.rglob("*")) if xdg_guard.exists() else []
    expect(leaked, [], "with an explicit state_path nothing is written to the default app-data folder",
           f"XDG_DATA_HOME={xdg_guard}")

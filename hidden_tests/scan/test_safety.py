"""D8 safety: scan / hash_file write nothing; commit_state writes only the state file;
Manifest.save writes only <root>/.archivist/manifest.json."""

from __future__ import annotations

import os

import pytest

from scan_helpers import (
    can_symlink,
    diff_snapshots,
    expect,
    generated_md,
    sha,
    snapshot,
    write,
    write_manifest,
)


def _rich_vault(tmp_path, notes):
    write(notes, "a.md", "# a\n")
    write(notes, "Café/ñ.txt", "text\n")
    write(notes, "sub/deep/r.pdf", b"%PDF fake")
    write(notes, "sub/deep/r.pdf.md", generated_md("companion", "r.pdf"))
    write(notes, "img.PNG", b"\x89PNG")
    write(notes, "ignored.docx", b"docx")
    write(notes, ".obsidian/workspace.json", "{}")
    write(notes, ".hidden.md", "hidden")
    write(notes, "_E.md", generated_md("entity", "E"))
    write_manifest(notes, {
        "sub/deep/r.pdf.md": ("companion", sha(generated_md("companion", "r.pdf")), ["sub/deep/r.pdf"]),
        "_E.md": ("entity", sha("old content"), []),     # edited
        "_gone.md": ("entity", sha("x"), []),            # missing
    })
    if can_symlink(tmp_path):
        os.symlink(notes / "a.md", notes / "link.md")


def _tree_outside(tmp_path, notes, state):
    """Snapshot of everything under tmp_path except the notes folder and the state folder."""
    snap = snapshot(tmp_path)
    nrel = notes.relative_to(tmp_path).as_posix()
    srel = state.parent.relative_to(tmp_path).as_posix()
    return {k: v for k, v in snap.items()
            if not (k == nrel or k.startswith(nrel + "/") or k == srel or k.startswith(srel + "/"))}


@pytest.mark.parametrize("include_hidden", [False, True])
def test_scan_leaves_notes_folder_identical(S, tmp_path, notes, state, include_hidden):
    _rich_vault(tmp_path, notes)
    before = snapshot(notes)
    outside_before = _tree_outside(tmp_path, notes, state)
    S.scan(notes, state_path=state, include_hidden=include_hidden)
    after = snapshot(notes)
    expect(diff_snapshots(before, after), "added=[] removed=[] modified=[]",
           "scan must leave every file byte-identical (content, mtime, mode) and add/remove nothing", notes)
    expect(state.parent.exists(), False, "scan must not create the state file or its folder", str(state))
    expect(diff_snapshots(outside_before, _tree_outside(tmp_path, notes, state)), "added=[] removed=[] modified=[]",
           "scan must write nothing anywhere else", str(tmp_path))


def test_scan_after_commit_leaves_everything_identical(S, tmp_path, notes, state):
    _rich_vault(tmp_path, notes)
    r = S.scan(notes, state_path=state)
    S.commit_state(notes, r.new, state_path=state)
    (notes / "a.md").write_text("# a changed\n")
    before = snapshot(notes)
    state_before = snapshot(state.parent)
    S.scan(notes, state_path=state)
    expect(diff_snapshots(before, snapshot(notes)), "added=[] removed=[] modified=[]",
           "rescan must leave the notes folder identical", notes)
    expect(diff_snapshots(state_before, snapshot(state.parent)), "added=[] removed=[] modified=[]",
           "rescan must not touch the state folder", str(state.parent))


def test_commit_state_writes_nothing_in_notes(S, tmp_path, notes, state):
    _rich_vault(tmp_path, notes)
    r = S.scan(notes, state_path=state)
    before = snapshot(notes)
    outside_before = _tree_outside(tmp_path, notes, state)
    S.commit_state(notes, r.new, state_path=state)
    expect(diff_snapshots(before, snapshot(notes)), "added=[] removed=[] modified=[]",
           "commit_state (first) must write nothing inside the notes folder", notes)
    (notes / "img.PNG").unlink()
    before = snapshot(notes)
    S.commit_state(notes, ["img.PNG"], state_path=state)
    expect(diff_snapshots(before, snapshot(notes)), "added=[] removed=[] modified=[]",
           "commit_state must write nothing inside the notes folder", notes)
    expect(sorted(p.name for p in state.parent.iterdir()), [state.name],
           "state folder holds only the state file (no temp file left)", str(state.parent))
    expect(diff_snapshots(outside_before, _tree_outside(tmp_path, notes, state)), "added=[] removed=[] modified=[]",
           "commit_state must write nothing outside the state folder", str(tmp_path))


def test_manifest_save_writes_only_manifest(S, tmp_path, notes):
    write(notes, "a.md", "a")
    write(notes, "sub/b.pdf", b"b")
    before = snapshot(notes)
    m = S.Manifest.load(notes)
    m.record(S.ManifestEntry(path="sub/b.pdf.md", kind="companion", hash=sha("x"), sources=("sub/b.pdf",)))
    m.save()
    after = snapshot(notes)
    added = sorted(set(after) - set(before))
    expect(added, [".archivist", ".archivist/manifest.json"],
           "Manifest.save adds only .archivist/manifest.json (and the folder)", notes)
    expect({k: after[k] for k in before}, before, "Manifest.save leaves existing files identical", notes)
    # Saving again with an existing .archivist folder changes only manifest.json.
    write(notes, ".archivist/user-thing.txt", "keep")
    before2 = snapshot(notes)
    m.remove("sub/b.pdf.md")
    m.save()
    after2 = snapshot(notes)
    expect(sorted(set(after2) ^ set(before2)), [], "second save adds/removes nothing", notes)
    changed = sorted(k for k in before2 if before2[k] != after2[k])
    expect(changed, [".archivist/manifest.json"], "second save modifies only manifest.json", notes)

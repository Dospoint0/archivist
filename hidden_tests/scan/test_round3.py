"""Contract clarifications, round 3 (P-45 to P-48)."""

from __future__ import annotations

import json
import os
import pathlib
import time
import unicodedata

import pytest

from scan_helpers import (
    IS_LINUX,
    IS_POSIX,
    LISTS,
    can_symlink,
    check,
    diff_snapshots,
    expect,
    generated_md,
    is_root,
    sha,
    snapshot,
    summary,
    write,
    write_manifest,
)

NO_DIFF = "added=[] removed=[] modified=[]"
CLEAN = {n: () for n in LISTS} | {"errors": (), "stale": False}


@pytest.fixture
def symlinks(tmp_path):
    if not can_symlink(tmp_path):
        pytest.skip("symlinks not supported")


needs_chmod = pytest.mark.skipif(not IS_POSIX or is_root(),
                                 reason="chmod 000 ineffective on this platform or when running as root")


def _bump_mtime(p, seconds=10):
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + seconds * 1_000_000_000))


def _raw_manifest(root, files: dict) -> None:
    m = root / ".archivist" / "manifest.json"
    m.parent.mkdir(parents=True, exist_ok=True)
    m.write_text(json.dumps({"version": 1, "files": files}), encoding="utf-8")


# =========================================================================== (a) P-45: Manifest.save never follows .archivist


def _prepare_archivist(kind, tmp_path, notes):
    """Make <notes>/.archivist something other than a real folder. Returns a description."""
    link = notes / ".archivist"
    if kind == "outside-folder":
        out = tmp_path / "outside"
        write(out, "manifest.json", '{"version": 1, "files": {}}')
        write(out, "keep.txt", "keep me")
        os.symlink(out, link, target_is_directory=True)
    elif kind == "outside-empty-folder":
        out = tmp_path / "outside-empty"
        out.mkdir()
        os.symlink(out, link, target_is_directory=True)
    elif kind == "inside-folder":
        write(notes, "real-archive/readme.txt", "inside")
        os.symlink(notes / "real-archive", link, target_is_directory=True)
    elif kind == "dangling":
        os.symlink(tmp_path / "nowhere", link, target_is_directory=True)
    elif kind == "regular-file":
        link.write_text("not a folder")
    else:  # pragma: no cover
        raise ValueError(kind)
    return f".archivist is {kind}"


@pytest.mark.parametrize("kind", ["outside-folder", "outside-empty-folder", "inside-folder", "dangling",
                                  "regular-file"])
def test_manifest_save_refuses_non_folder_archivist(S, E, tmp_path, notes, kind):
    if kind != "regular-file" and not can_symlink(tmp_path):
        pytest.skip("symlinks not supported")
    write(notes, "a.md", "a")
    m = S.Manifest.load(notes)  # loaded before .archivist exists -> empty manifest
    m.record(S.ManifestEntry(path="a.md.md", kind="companion", hash=sha("x"), sources=("a.md",)))
    desc = _prepare_archivist(kind, tmp_path, notes)
    before = snapshot(tmp_path)
    try:
        m.save()
    except E.ManifestError:
        pass
    else:
        raise AssertionError(f"Manifest.save when .archivist is not a real folder\n  input:    {desc}\n"
                             f"  expected: ManifestError\n  actual:   no exception")
    expect(diff_snapshots(before, snapshot(tmp_path)), NO_DIFF,
           "Manifest.save must write nothing anywhere (notes folder, symlink target, elsewhere)", desc)
    if kind == "dangling":
        check(not (tmp_path / "nowhere").exists(), "dangling symlink target must not be created", desc,
              "absent", (tmp_path / "nowhere").exists())


def test_manifest_save_real_folder_still_works(S, notes):
    (notes / ".archivist").mkdir()
    m = S.Manifest.load(notes)
    m.record(S.ManifestEntry(path="_E.md", kind="entity", hash=sha("x")))
    m.save()
    expect(tuple(e.path for e in S.Manifest.load(notes).entries()), ("_E.md",),
           "save into an existing real .archivist folder", notes)


# =========================================================================== (b) P-45: generated paths through symlinks


def _symlinked_entries(tmp_path, notes):
    """Generated files reachable only through symlinks. Returns {entry path: on-disk target file}."""
    out = tmp_path / "outside"
    write(out, "gen.md", generated_md("entity", "outside one"))
    write(out, "other.md", generated_md("entity", "outside two"))
    write(notes, "real/inner.md", generated_md("entity", "inside"))
    os.symlink(out, notes / "linkdir", target_is_directory=True)
    os.symlink(out / "other.md", notes / "link.md")
    os.symlink(notes / "real", notes / "alias", target_is_directory=True)
    os.symlink(notes / "real" / "inner.md", notes / "inlink.md")
    return {
        "linkdir/gen.md": out / "gen.md",          # parent folder is a symlink to outside
        "link.md": out / "other.md",               # the file itself is a symlink to outside
        "alias/inner.md": notes / "real/inner.md",  # parent folder is a symlink inside the root
        "inlink.md": notes / "real/inner.md",       # the file itself is a symlink inside the root
    }


@pytest.mark.parametrize("hash_matches", [True, False], ids=["hash-matches", "hash-differs"])
def test_symlinked_generated_paths_are_missing(S, tmp_path, notes, state, symlinks, hash_matches):
    targets = _symlinked_entries(tmp_path, notes)
    files = {p: ("entity", sha(t.read_bytes()) if hash_matches else sha("something else"), [])
             for p, t in targets.items()}
    files["real/inner.md"] = ("entity", sha((notes / "real/inner.md").read_bytes()), [])  # control: intact
    write_manifest(notes, files)
    before = snapshot(tmp_path)
    r = S.scan(notes, state_path=state)
    s = summary(r)
    inp = f"entries reached through symlinks: {sorted(targets)}; manifest hash matches target: {hash_matches}"
    expect(s["missing"], tuple(sorted(targets)), "a generated path through a symlink is not present -> missing",
           inp)
    expect((s["edited"], s["orphaned"], s["errors"]), ((), (), ()), "(edited, orphaned, errors)", inp)
    expect(diff_snapshots(before, snapshot(tmp_path)), NO_DIFF, "scan writes nothing", inp)


def test_symlinked_generated_path_orphaned_per_sources(S, tmp_path, notes, state, symlinks):
    targets = _symlinked_entries(tmp_path, notes)
    write(notes, "a.pdf", b"%PDF")
    write_manifest(notes, {
        "linkdir/gen.md": ("companion", sha("x"), ["gone.pdf"]),
        "link.md": ("companion", sha("x"), ["a.pdf"]),
    })
    r = S.scan(notes, state_path=state)
    inp = f"linkdir/gen.md sources [gone.pdf]; link.md sources [a.pdf]; symlinks {sorted(targets)}"
    expect((r.orphaned, r.missing, r.edited), (("linkdir/gen.md",), ("link.md",), ()),
           "(orphaned, missing, edited) for generated paths through symlinks", inp)


@needs_chmod
def test_symlinked_generated_target_is_not_read(S, tmp_path, notes, state, symlinks):
    targets = _symlinked_entries(tmp_path, notes)
    write_manifest(notes, {p: ("entity", sha("does not match"), []) for p in targets})
    # Lock only the targets outside the root: real/inner.md is a scan candidate (marker check)
    # in its own right, so locking it would legitimately produce an error.
    locked = sorted({t for t in targets.values() if notes not in t.parents})
    for t in locked:
        os.chmod(t, 0)
    try:
        r = S.scan(notes, state_path=state)
    finally:
        for t in locked:
            os.chmod(t, 0o644)
    inp = f"symlink targets made unreadable (chmod 000): {[str(t) for t in locked]}"
    expect(r.missing, tuple(sorted(targets)), "entries through symlinks -> missing", inp)
    expect((r.edited, tuple(e.path for e in r.errors)), ((), ()),
           "symlink targets are never read: no edited, no errors", inp)


# =========================================================================== (c) P-45: orphan check and symlinked source folders


def test_orphan_check_does_not_traverse_symlinked_folder(S, tmp_path, notes, state, symlinks):
    out = tmp_path / "outside"
    write(out, "a.pdf", b"%PDF a")
    write(out, "sub/x.pdf", b"%PDF x")
    write(notes, "real/b.pdf", b"%PDF b")
    os.symlink(out, notes / "linkdir", target_is_directory=True)
    os.symlink(notes / "real", notes / "alias", target_is_directory=True)
    sources = {
        "c1.md": ["linkdir/a.pdf"],
        "c2.md": ["linkdir/sub/x.pdf"],
        "c3.md": ["alias/b.pdf"],
        "c4.md": ["real/b.pdf"],
        "c5.md": ["linkdir/a.pdf", "real/b.pdf"],
        "c6.md": ["linkdir/sub"],
    }
    files = {}
    for path, src in sources.items():
        text = generated_md("companion", path)
        write(notes, path, text)
        files[path] = ("companion", sha(text), src)
    write_manifest(notes, files)
    r = S.scan(notes, state_path=state)
    expect(r.orphaned, ("c1.md", "c2.md", "c3.md", "c6.md"),
           "sources reachable only through a symlinked folder don't exist for the orphan check", sources)
    expect((r.missing, r.edited), ((), ()), "(missing, edited)", sources)


# =========================================================================== (d) P-47: manifest stat cache


def test_manifest_with_and_without_stat_fields_loads(S, notes, state):
    t1, t2, t3, t4 = (generated_md("entity", n) for n in ("one", "two", "three", "four"))
    p1 = write(notes, "_One.md", t1)
    write(notes, "_Two.md", t2)
    write(notes, "_Three.md", t3)
    write(notes, "_Four.md", t4)
    st = p1.stat()
    _raw_manifest(notes, {
        "_One.md": {"kind": "entity", "hash": sha(t1), "sources": [], "size": st.st_size, "mtime_ns": st.st_mtime_ns},
        "_Two.md": {"kind": "entity", "hash": sha(t2), "sources": []},
        "_Three.md": {"kind": "entity", "hash": sha(t3), "sources": [], "size": 0, "mtime_ns": 0},
        "_Four.md": {"kind": "entity", "hash": sha("not four"), "sources": [], "size": 1, "mtime_ns": 1},
    })
    m = S.Manifest.load(notes)
    expect(m.entries(), (
        S.ManifestEntry(path="_Four.md", kind="entity", hash=sha("not four")),
        S.ManifestEntry(path="_One.md", kind="entity", hash=sha(t1)),
        S.ManifestEntry(path="_Three.md", kind="entity", hash=sha(t3)),
        S.ManifestEntry(path="_Two.md", kind="entity", hash=sha(t2)),
    ), "entries load with and without optional size/mtime_ns (not ManifestEntry fields)", notes)
    r = S.scan(notes, state_path=state)
    expect((r.edited, r.missing, r.orphaned, r.errors), (("_Four.md",), (), (), ()),
           "(edited, missing, orphaned, errors): stale stat values force a re-hash", notes)
    m.save()
    expect(S.Manifest.load(notes).entries(), m.entries(), "save + load round trip keeps entries", notes)


def _recorded(S, notes, rel, text, kind="entity", sources=()):
    p = write(notes, rel, text)
    m = S.Manifest.load(notes)
    m.record(S.ManifestEntry(path=rel, kind=kind, hash=S.hash_file(p), sources=tuple(sources)))
    m.save()
    return p


def test_same_size_edit_of_generated_file_is_edited(S, notes, state):
    p = _recorded(S, notes, "_E.md", "---\narchivist: entity\n---\nAAAA\n")
    expect(S.scan(notes, state_path=state).edited, (), "baseline: recorded file intact", notes)
    p.write_text("---\narchivist: entity\n---\nBBBB\n")  # same size
    _bump_mtime(p)
    r = S.scan(notes, state_path=state)
    expect(r.edited, ("_E.md",), "generated file: same size, new mtime, new content -> edited", notes)
    expect(r.stale, True, "edited -> stale", notes)


def test_same_size_edit_after_reload_and_resave(S, notes, state):
    p = _recorded(S, notes, "_E.md", "---\narchivist: entity\n---\nAAAA\n")
    S.Manifest.load(notes).save()  # re-save from loaded manifest keeps the cache consistent
    p.write_text("---\narchivist: entity\n---\nCCCC\n")
    _bump_mtime(p, 30)
    expect(S.scan(notes, state_path=state).edited, ("_E.md",), "edited detected after reload + resave", notes)


def test_touched_generated_file_not_edited(S, notes, state):
    p = _recorded(S, notes, "_E.md", generated_md("entity", "E"))
    _bump_mtime(p, 3600)
    r = S.scan(notes, state_path=state)
    expect((r.edited, r.missing), ((), ()), "generated file touched without edit -> not edited", notes)


def test_record_with_mismatching_hash_does_not_cache(S, notes, state):
    p = write(notes, "_E.md", generated_md("entity", "E"))
    m = S.Manifest.load(notes)
    m.record(S.ManifestEntry(path="_E.md", kind="entity", hash=sha("what the app wrote earlier")))
    m.save()
    r = S.scan(notes, state_path=state)
    expect(r.edited, ("_E.md",), "record() must not cache stat when the file's hash differs -> edited",
           f"{p.name} content != manifest hash")


def test_record_of_missing_file_then_file_appears(S, notes, state):
    m = S.Manifest.load(notes)
    m.record(S.ManifestEntry(path="_E.md", kind="entity", hash=sha("expected\n")))
    m.save()
    expect(S.scan(notes, state_path=state).missing, ("_E.md",), "recorded but absent -> missing", notes)
    write(notes, "_E.md", "different\n")
    expect(S.scan(notes, state_path=state).edited, ("_E.md",), "file appears with other content -> edited",
           notes)


# =========================================================================== (e) P-46: huge unclosed frontmatter


def test_huge_unclosed_frontmatter_is_source(S, notes, state):
    p = notes / "huge.md"
    line = b"x" * 99 + b"\n"
    chunk = line * 10_000  # 1 MB
    with open(p, "wb") as f:
        f.write(b"---\narchivist: companion\n")
        for _ in range(50):
            f.write(chunk)
    try:
        write(notes, "small.md", "s")
        t0 = time.perf_counter()
        r = S.scan(notes, state_path=state)
        elapsed = time.perf_counter() - t0
        inp = "huge.md: '---\\narchivist: companion\\n' + 50 MB of 'xxx' lines, never closed"
        expect(r.new, ("huge.md", "small.md"), "unclosed frontmatter -> source, even in a 50 MB file", inp)
        expect(r.errors, (), "no errors", inp)
        S.commit_state(notes, r.new, state_path=state)
        expect(summary(S.scan(notes, state_path=state)), CLEAN, "commit + rescan of the 50 MB file", inp)
        check(elapsed < 120, "scan of a 50 MB file completes (generous 120 s bound)", inp, "< 120 s",
              f"{elapsed:.1f} s")
    finally:
        p.unlink(missing_ok=True)


# =========================================================================== (f) scaling


def _build_vault(root: pathlib.Path, n: int, nfd_share: int) -> list[str]:
    """n committed-to-be files over n/100 folders with non-ASCII names; every nfd_share-th file
    (0 = none) is stored on disk with an NFD name. Returns NFC paths."""
    paths = []
    for i in range(n):
        folder = unicodedata.normalize("NFC", f"Café {i // 100:04d}")
        name = unicodedata.normalize("NFC", f"Ñoño {i:05d}.md" if i % 3 else f"résumé {i:05d}.pdf")
        rel = f"{folder}/{name}"
        nfd_file = nfd_share and i % nfd_share == 0
        on_disk = f"{folder}/{unicodedata.normalize('NFD', name)}" if nfd_file else rel
        write(root, on_disk, f"note {i}\n")
        paths.append(rel)
    return paths


def _best_scan_time(S, root, state, runs=3):
    best = float("inf")
    result = None
    for _ in range(runs):
        t0 = time.perf_counter()
        result = S.scan(root, state_path=state)
        best = min(best, time.perf_counter() - t0)
    return best, result


@pytest.mark.parametrize("nfd_share", [0, 4], ids=["nfc-names", "some-nfd-on-disk"])
def test_rescan_scales_roughly_linearly(S, tmp_path, nfd_share):
    if nfd_share and not IS_LINUX:
        pytest.skip("NFD on-disk names are only created reliably on Linux")
    times = {}
    for n in (2000, 8000):
        root = tmp_path / f"notes-{n}"
        root.mkdir()
        state = tmp_path / f"state-{n}" / "state.json"
        paths = _build_vault(root, n, nfd_share)
        if nfd_share:
            d = root / unicodedata.normalize("NFC", "Café 0000")
            nfd0 = unicodedata.normalize("NFD", unicodedata.normalize("NFC", "résumé 00000.pdf"))
            if nfd0 not in os.listdir(d):
                pytest.skip("filesystem normalises file names")
        S.commit_state(root, paths, state_path=state)
        times[n], r = _best_scan_time(S, root, state)
        expect(summary(r), CLEAN, f"rescan of {n} unchanged committed files", f"{n} files, nfd_share={nfd_share}")
    ratio = times[8000] / max(times[2000], 1e-6)
    check(ratio < 8, "scan time 8000 vs 2000 unchanged files must be well under quadratic (16x)",
          f"N=2000: {times[2000]:.4f} s, N=8000: {times[8000]:.4f} s, nfd_share={nfd_share}",
          "ratio < 8", f"ratio {ratio:.2f}")

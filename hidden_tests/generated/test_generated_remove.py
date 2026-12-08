"""remove_generated (P-41, D8, D15)."""

from __future__ import annotations

from gen_helpers import (  # noqa: F401  (fixtures)
    T0,
    check,
    errs,
    expect_raises,
    files,
    gen,
    manifest,
    scan_mod,
    snapshot,
    vault,
    write_user_file,
)

USER_BYTES = b"user note\n"


def write(gen, vault, manifest, path, kind="entity"):
    return gen.write_generated(vault, manifest, path=path, kind=kind, title="T", body="B",
                               model="m", generated=T0)


def test_remove_deletes_file_and_entry(gen, vault, manifest):
    write_user_file(vault, "notes/mine.md", USER_BYTES)
    actual = write(gen, vault, manifest, "notes/_Grimble.md")
    other = write(gen, vault, manifest, "notes/_Other.md")
    gen.remove_generated(vault, manifest, actual)
    check("file exists after remove", actual, False, (vault / actual).exists())
    check("manifest entry after remove", actual, None, manifest.get(actual))
    check("remaining manifest paths", actual, (other,), tuple(e.path for e in manifest.entries()))
    check("remaining files", actual, sorted(["notes/mine.md", other]), files(vault))
    check("user file bytes", actual, USER_BYTES, (vault / "notes/mine.md").read_bytes())


def test_remove_when_file_already_absent(gen, vault, manifest):
    actual = write(gen, vault, manifest, "_Grimble.md")
    (vault / actual).unlink()
    gen.remove_generated(vault, manifest, actual)  # must not raise
    check("manifest entry after remove", actual, None, manifest.get(actual))
    check("files", actual, [], files(vault))


def test_remove_entry_without_file_recorded_directly(gen, vault, manifest, scan_mod):
    e = scan_mod.ManifestEntry(path="a/_Gone.md", kind="entity", hash="sha256:" + "3" * 64,
                               sources=())
    manifest.record(e)
    gen.remove_generated(vault, manifest, "a/_Gone.md")
    check("manifest entry after remove", "a/_Gone.md", None, manifest.get("a/_Gone.md"))


def test_remove_refuses_user_file(gen, vault, manifest, errs, tmp_path):
    write_user_file(vault, "notes/Grimble.md", USER_BYTES)
    generated = write(gen, vault, manifest, "notes/Grimble.md")  # -> notes/_Grimble.md
    check("collision path", "notes/Grimble.md", "notes/_Grimble.md", generated)
    before_files = snapshot(tmp_path)
    before_entries = manifest.entries()
    expect_raises(errs.ArchivistError, "remove a path not in the manifest", "notes/Grimble.md",
                  lambda: gen.remove_generated(vault, manifest, "notes/Grimble.md"))
    check("user file bytes", "notes/Grimble.md", USER_BYTES,
          (vault / "notes/Grimble.md").read_bytes())
    check("all files unchanged", "notes/Grimble.md", before_files, snapshot(tmp_path))
    check("manifest entries unchanged", "notes/Grimble.md", before_entries, manifest.entries())


def test_remove_refuses_unknown_nonexistent_path(gen, vault, manifest, errs, tmp_path):
    before = snapshot(tmp_path)
    expect_raises(errs.ArchivistError, "remove a path not in the manifest", "nothing/here.md",
                  lambda: gen.remove_generated(vault, manifest, "nothing/here.md"))
    check("files unchanged", "nothing/here.md", before, snapshot(tmp_path))
    check("manifest entries", "nothing/here.md", (), manifest.entries())


def test_remove_leaves_no_temp_files(gen, vault, manifest):
    actual = write(gen, vault, manifest, "x/_A.md")
    keep = write(gen, vault, manifest, "x/_B.md")
    gen.remove_generated(vault, manifest, actual)
    remaining = [p for p in files(vault) if not p.startswith(".archivist/")]
    check("files after remove (outside .archivist/)", actual, [keep], remaining)

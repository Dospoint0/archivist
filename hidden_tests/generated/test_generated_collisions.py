"""write_generated name choice (D60, P-36) and user-file safety (D8)."""

from __future__ import annotations

from gen_helpers import (  # noqa: F401  (fixtures)
    T0,
    T1,
    check,
    check_true,
    files,
    gen,
    manifest,
    scan_mod,
    sha,
    vault,
    write_user_file,
)

USER_BYTES = b"# My own Grimble note\r\nHand-written.\n"
# A user file that even looks app-generated; it is not in the manifest, so it is a user file.
LOOKALIKE_BYTES = (
    b"---\narchivist: companion\nmodel: x\n---\n# lookalike\n"
)


def write(gen, vault, manifest, path, *, kind="companion", body="Body.", generated=T0, **kw):
    params = dict(path=path, kind=kind, title="T", body=body, model="m", generated=generated)
    if kind == "companion":
        params.update(sources=(path[: -len(".md")],), source_hash="sha256:" + "2" * 64)
    params.update(kw)
    return gen.write_generated(vault, manifest, **params), params


def test_user_file_at_path_gets_underscore(gen, vault, manifest, scan_mod):
    write_user_file(vault, "notes/Grimble.md.md", USER_BYTES)
    actual, params = write(gen, vault, manifest, "notes/Grimble.md.md")
    check("returned path", params, "notes/_Grimble.md.md", actual)
    check("user file bytes", params, USER_BYTES, (vault / "notes/Grimble.md.md").read_bytes())
    data = (vault / "notes/_Grimble.md.md").read_bytes()
    check("manifest entry at actual path", params,
          scan_mod.ManifestEntry(path="notes/_Grimble.md.md", kind="companion", hash=sha(data),
                                 sources=("notes/Grimble.md",)),
          manifest.get("notes/_Grimble.md.md"))
    check("manifest entry at requested path", params, None, manifest.get("notes/Grimble.md.md"))
    check("files", params, ["notes/Grimble.md.md", "notes/_Grimble.md.md"], files(vault))


def test_user_files_at_both_get_double_underscore(gen, vault, manifest):
    write_user_file(vault, "notes/Grimble.md", USER_BYTES)
    write_user_file(vault, "notes/_Grimble.md", USER_BYTES + b"2")
    actual, params = write(gen, vault, manifest, "notes/Grimble.md", kind="entity")
    check("returned path", params, "notes/__Grimble.md", actual)
    check("user file 1 bytes", params, USER_BYTES, (vault / "notes/Grimble.md").read_bytes())
    check("user file 2 bytes", params, USER_BYTES + b"2",
          (vault / "notes/_Grimble.md").read_bytes())
    check("manifest paths", params, ("notes/__Grimble.md",),
          tuple(e.path for e in manifest.entries()))


def test_root_level_collision(gen, vault, manifest):
    write_user_file(vault, "x.md", USER_BYTES)
    actual, params = write(gen, vault, manifest, "x.md", kind="entity")
    check("returned path", params, "_x.md", actual)
    check("user file bytes", params, USER_BYTES, (vault / "x.md").read_bytes())


def test_lookalike_user_file_not_in_manifest_is_skipped(gen, vault, manifest):
    write_user_file(vault, "a/doc.pdf.md", LOOKALIKE_BYTES)
    actual, params = write(gen, vault, manifest, "a/doc.pdf.md")
    check("returned path", params, "a/_doc.pdf.md", actual)
    check("user file bytes", params, LOOKALIKE_BYTES, (vault / "a/doc.pdf.md").read_bytes())


def test_different_kind_entry_is_skipped(gen, vault, manifest):
    first, _ = write(gen, vault, manifest, "notes/Thing.md", kind="entity", body="Entity.")
    check("first path", "entity at notes/Thing.md", "notes/Thing.md", first)
    entity_bytes = (vault / first).read_bytes()
    entity_entry = manifest.get(first)
    actual, params = write(gen, vault, manifest, "notes/Thing.md", kind="folder_summary",
                           body="Summary.", sources=("notes",))
    check("returned path", params, "notes/_Thing.md", actual)
    check("entity file bytes", params, entity_bytes, (vault / first).read_bytes())
    check("entity manifest entry", params, entity_entry, manifest.get(first))
    check("new entry kind", params, "folder_summary", getattr(manifest.get(actual), "kind", None))


def test_different_kind_entry_skipped_even_when_its_file_is_missing(gen, vault, manifest,
                                                                     scan_mod):
    held = scan_mod.ManifestEntry(path="notes/X.md", kind="entity", hash=sha(b"x"), sources=())
    manifest.record(held)
    actual, params = write(gen, vault, manifest, "notes/X.md", kind="companion")
    check("returned path", params, "notes/_X.md", actual)
    check("notes/X.md created", params, False, (vault / "notes/X.md").exists())
    check("held entry unchanged", params, held, manifest.get("notes/X.md"))


def test_user_file_then_different_kind_entry(gen, vault, manifest, scan_mod):
    write_user_file(vault, "n/Y.md", USER_BYTES)
    manifest.record(scan_mod.ManifestEntry(path="n/_Y.md", kind="aliases", hash=sha(b"a"),
                                           sources=()))
    actual, params = write(gen, vault, manifest, "n/Y.md", kind="entity")
    check("returned path", params, "n/__Y.md", actual)
    check("user file bytes", params, USER_BYTES, (vault / "n/Y.md").read_bytes())


def test_same_kind_entry_reused_and_stable(gen, vault, manifest, scan_mod):
    write_user_file(vault, "notes/Grimble.md.md", USER_BYTES)
    first, _ = write(gen, vault, manifest, "notes/Grimble.md.md", body="v1")
    check("first path", "v1", "notes/_Grimble.md.md", first)
    for i, body in enumerate(["v2", "v2", "v3"], start=2):
        actual, params = write(gen, vault, manifest, "notes/Grimble.md.md", body=body,
                               generated=T1)
        check(f"regeneration #{i} path", params, first, actual)
        text = (vault / actual).read_text(encoding="utf-8")
        check_true(f"regeneration #{i} content", params, text.endswith(f"\n{body}\n"),
                   f"text ending with {body!r}", text[-40:])
    check("user file bytes", "after regenerations", USER_BYTES,
          (vault / "notes/Grimble.md.md").read_bytes())
    check("files", "after regenerations", ["notes/Grimble.md.md", "notes/_Grimble.md.md"],
          files(vault))
    check("manifest paths", "after regenerations", ("notes/_Grimble.md.md",),
          tuple(e.path for e in manifest.entries()))


def test_same_kind_entry_reused_after_manifest_reload(gen, vault, manifest, scan_mod):
    write_user_file(vault, "notes/Grimble.md.md", USER_BYTES)
    first, _ = write(gen, vault, manifest, "notes/Grimble.md.md", body="v1")
    manifest.save()
    reloaded = scan_mod.Manifest.load(vault)
    actual, params = write(gen, vault, reloaded, "notes/Grimble.md.md", body="v2")
    check("path after reload", params, first, actual)
    check("files", params,
          [".archivist/manifest.json", "notes/Grimble.md.md", "notes/_Grimble.md.md"],
          files(vault))


def test_same_kind_entry_at_requested_path_reused(gen, vault, manifest):
    first, _ = write(gen, vault, manifest, "a/b.md", kind="entity", body="v1")
    actual, params = write(gen, vault, manifest, "a/b.md", kind="entity", body="v2")
    check("path", params, "a/b.md", first)
    check("regenerated path", params, "a/b.md", actual)
    check("files", params, ["a/b.md"], files(vault))


def test_never_overwrites_user_files(gen, vault, manifest):
    users = {
        "notes/Grimble.md": USER_BYTES,
        "notes/_Grimble.md": b"underscore user note\n",
        "notes/report.pdf.md": LOOKALIKE_BYTES,
        "notes/notes.md": b"folder note by the user\n",
    }
    for rel, data in users.items():
        write_user_file(vault, rel, data)
    write(gen, vault, manifest, "notes/Grimble.md", kind="entity")
    write(gen, vault, manifest, "notes/report.pdf.md", kind="companion")
    write(gen, vault, manifest, "notes/notes.md", kind="folder_summary", sources=("notes",))
    write(gen, vault, manifest, "notes/Grimble.md", kind="entity", body="again", generated=T1)
    for rel, data in users.items():
        check("user file bytes after writes", rel, data, (vault / rel).read_bytes())
    check("manifest paths", "4 writes",
          ("notes/__Grimble.md", "notes/_notes.md", "notes/_report.pdf.md"),
          tuple(e.path for e in manifest.entries()))

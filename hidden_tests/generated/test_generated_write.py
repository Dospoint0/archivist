"""write_generated: writing, manifest recording, edits, missing files, unchanged content,
path validation, temp files (contract: docs/contracts/generated.md, D8, D11, D15, D58, D59)."""

from __future__ import annotations

import os
import re
from datetime import datetime, timezone

import pytest

from gen_helpers import (  # noqa: F401  (fixtures)
    OLD_MTIME_NS,
    T0,
    T1,
    T1_STR,
    check,
    check_text,
    check_true,
    errs,
    expect_raises,
    files,
    gen,
    generated_line,
    manifest,
    scan_mod,
    sha,
    snapshot,
    vault,
    write_user_file,
)


def entry(scan_mod, path, kind, data: bytes, sources=()):
    return scan_mod.ManifestEntry(path=path, kind=kind, hash=sha(data), sources=tuple(sources))


def write_companion(gen, vault, manifest, *, body="Page 1\n\nText.", generated=T0, **kw):
    src = "Campaign/Session 3/report.pdf"
    params = dict(
        path="Campaign/Session 3/report.pdf.md",
        kind="companion",
        title="report.pdf",
        body=body,
        model="PyMuPDF 1.26.5",
        sources=(src,),
        source_hash="sha256:" + "1" * 64,
        generated=generated,
    )
    params.update(kw)
    return gen.write_generated(vault, manifest, **params), params


def write_entity(gen, vault, manifest, *, path="_Grimble.md", body="Status: alive.",
                 generated=T0, **kw):
    params = dict(path=path, kind="entity", title="Grimble", body=body, model="qwen3-4b",
                  extra={"aliases": ("Grim",)}, generated=generated)
    params.update(kw)
    return gen.write_generated(vault, manifest, **params), params


# --------------------------------------------------------------------------- #
# Basic write
# --------------------------------------------------------------------------- #
def test_companion_write_creates_folders_and_matches_render(gen, vault, manifest, scan_mod):
    write_user_file(vault, "Campaign/Session 3/report.pdf", b"%PDF-1.4 fake")
    actual, params = write_companion(gen, vault, manifest)
    check("returned path", params, "Campaign/Session 3/report.pdf.md", actual)
    target = vault / "Campaign/Session 3/report.pdf.md"
    check_true("file exists", params, target.is_file(), "file created", files(vault))
    expected_text = gen.render_generated(
        kind="companion", title="report.pdf", body=params["body"], model="PyMuPDF 1.26.5",
        generated=T0, source="report.pdf", source_hash=params["source_hash"],
    )
    data = target.read_bytes()
    check("file bytes == render_generated(...).encode('utf-8')", params,
          expected_text.encode("utf-8"), data)
    check("no BOM", params, False, data.startswith(b"\xef\xbb\xbf"))
    check("manifest entry", params,
          entry(scan_mod, actual, "companion", data, ("Campaign/Session 3/report.pdf",)),
          manifest.get(actual))


def test_companion_source_is_file_name_of_first_source(gen, vault, manifest):
    actual, params = write_companion(gen, vault, manifest)
    text = (vault / actual).read_text(encoding="utf-8")
    lines = text.split("\n")
    check("source line", params, "source: report.pdf", lines[2])
    check("source_hash line", params, "source_hash: sha256:" + "1" * 64, lines[3])


def test_creates_deeply_nested_missing_folders(gen, vault, manifest):
    actual, params = write_entity(gen, vault, manifest, path="a/b/c/d/_Grimble.md")
    check("returned path", params, "a/b/c/d/_Grimble.md", actual)
    check_true("file exists", params, (vault / "a/b/c/d/_Grimble.md").is_file(),
               "file created", files(vault))


def test_entity_write_matches_render_and_records_empty_sources(gen, vault, manifest, scan_mod):
    actual, params = write_entity(gen, vault, manifest)
    check("returned path", params, "_Grimble.md", actual)
    expected_text = gen.render_generated(kind="entity", title="Grimble", body="Status: alive.",
                                         model="qwen3-4b", generated=T0,
                                         extra={"aliases": ("Grim",)})
    data = (vault / "_Grimble.md").read_bytes()
    check("file bytes", params, expected_text.encode("utf-8"), data)
    check("manifest entry", params, entry(scan_mod, "_Grimble.md", "entity", data, ()),
          manifest.get("_Grimble.md"))


def test_folder_summary_has_no_source_line(gen, vault, manifest, scan_mod):
    params = dict(path="notes/notes.md", kind="folder_summary", title="notes",
                  body="Summary.", model="qwen3-4b", sources=("notes",), generated=T0)
    (vault / "notes").mkdir()
    actual = gen.write_generated(vault, manifest, **params)
    check("returned path", params, "notes/notes.md", actual)
    expected_text = gen.render_generated(kind="folder_summary", title="notes", body="Summary.",
                                         model="qwen3-4b", generated=T0)
    data = (vault / "notes/notes.md").read_bytes()
    check("file bytes", params, expected_text.encode("utf-8"), data)
    check("manifest entry", params,
          entry(scan_mod, "notes/notes.md", "folder_summary", data, ("notes",)),
          manifest.get("notes/notes.md"))


def test_manifest_not_saved_until_save(gen, vault, manifest, scan_mod):
    actual, params = write_entity(gen, vault, manifest)
    mpath = vault / ".archivist" / "manifest.json"
    check("manifest.json exists before save()", params, False, mpath.exists())
    check("fresh Manifest.load before save()", params, None,
          scan_mod.Manifest.load(vault).get(actual))
    manifest.save()
    data = (vault / actual).read_bytes()
    check("fresh Manifest.load after save()", params,
          entry(scan_mod, actual, "entity", data, ()), scan_mod.Manifest.load(vault).get(actual))


def test_generated_defaults_to_now_utc(gen, vault, manifest):
    before = datetime.now(timezone.utc).replace(microsecond=0)
    actual, params = write_entity(gen, vault, manifest, generated=None)
    after = datetime.now(timezone.utc)
    value = generated_line((vault / actual).read_text(encoding="utf-8"))
    check_true("generated format", params,
               value is not None and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", value)
               is not None, "YYYY-MM-DDTHH:MM:SSZ", value)
    ts = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    check_true("generated is now (UTC)", params, before <= ts <= after,
               f"between {before.isoformat()} and {after.isoformat()}", value)


# --------------------------------------------------------------------------- #
# Unchanged / changed content (P-40)
# --------------------------------------------------------------------------- #
def test_unchanged_content_not_rewritten(gen, vault, manifest):
    actual, params = write_entity(gen, vault, manifest, generated=T0)
    target = vault / actual
    os.utime(target, ns=(OLD_MTIME_NS, OLD_MTIME_NS))
    before_bytes = target.read_bytes()
    before_entry = manifest.get(actual)

    again, _ = write_entity(gen, vault, manifest, generated=T1)
    check("returned path on regeneration", params, actual, again)
    check("bytes unchanged (generated not bumped)", {**params, "generated": T1},
          before_bytes, target.read_bytes())
    check("mtime_ns unchanged", {**params, "generated": T1}, OLD_MTIME_NS,
          target.stat().st_mtime_ns)
    check("manifest entry unchanged", {**params, "generated": T1}, before_entry,
          manifest.get(actual))
    check("files in vault", params, [actual], files(vault))


def test_changed_content_rewritten(gen, vault, manifest, scan_mod):
    actual, _ = write_entity(gen, vault, manifest, body="Status: alive.", generated=T0)
    again, params = write_entity(gen, vault, manifest, body="Status: dead.", generated=T1)
    check("returned path", params, actual, again)
    data = (vault / actual).read_bytes()
    expected_text = gen.render_generated(kind="entity", title="Grimble", body="Status: dead.",
                                         model="qwen3-4b", generated=T1,
                                         extra={"aliases": ("Grim",)})
    check("file bytes after change", params, expected_text.encode("utf-8"), data)
    check("generated bumped", params, T1_STR, generated_line(data.decode("utf-8")))
    check("manifest entry updated", params, entry(scan_mod, actual, "entity", data, ()),
          manifest.get(actual))


def test_changed_model_rewritten(gen, vault, manifest):
    actual, _ = write_entity(gen, vault, manifest, generated=T0)
    _, params = write_entity(gen, vault, manifest, model="better-model", generated=T1)
    text = (vault / actual).read_text(encoding="utf-8")
    check("model line after model change", params, "model: better-model", text.split("\n")[2])


# --------------------------------------------------------------------------- #
# Edited files (D58, P-37)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("new_body", ["Status: alive.", "Status: dead."], ids=["same", "new"])
def test_edited_file_raises_and_is_untouched(gen, vault, manifest, errs, new_body):
    actual, _ = write_entity(gen, vault, manifest, body="Status: alive.")
    target = vault / actual
    edited = target.read_bytes() + b"\nUser correction: Grimble is a place.\n"
    target.write_bytes(edited)
    before_entry = manifest.get(actual)
    params = dict(path="_Grimble.md", body=new_body, note="file edited by user")
    exc = expect_raises(errs.ArchivistError, "write over edited file", params,
                        lambda: write_entity(gen, vault, manifest, body=new_body, generated=T1))
    check("exception type", params, "EditedFileError", type(exc).__name__)
    check_true("EditedFileError is the errors.EditedFileError class", params,
               isinstance(exc, errs.EditedFileError), "isinstance EditedFileError", type(exc))
    check("edited file bytes unchanged", params, edited, target.read_bytes())
    check("manifest entry unchanged", params, before_entry, manifest.get(actual))
    check("files in vault (no temp/underscore files)", params, [actual], files(vault))


def test_edited_error_is_archivist_error_subclass(errs):
    check("issubclass(EditedFileError, ArchivistError)", "archivist.errors", True,
          issubclass(errs.EditedFileError, errs.ArchivistError))


def test_overwrite_edited_true_overwrites(gen, vault, manifest, scan_mod):
    actual, _ = write_entity(gen, vault, manifest, body="Status: alive.")
    target = vault / actual
    target.write_bytes(target.read_bytes() + b"\nUser correction.\n")
    again, params = write_entity(gen, vault, manifest, body="Status: dead.", generated=T1,
                                 overwrite_edited=True)
    check("returned path", params, actual, again)
    expected_text = gen.render_generated(kind="entity", title="Grimble", body="Status: dead.",
                                         model="qwen3-4b", generated=T1,
                                         extra={"aliases": ("Grim",)})
    data = target.read_bytes()
    check("file bytes after overwrite_edited=True", params, expected_text.encode("utf-8"), data)
    check("manifest entry updated", params, entry(scan_mod, actual, "entity", data, ()),
          manifest.get(actual))
    check("files in vault", params, [actual], files(vault))


def test_overwrite_edited_with_same_content_restores_file(gen, vault, manifest, scan_mod):
    actual, _ = write_entity(gen, vault, manifest, body="Status: alive.", generated=T0)
    target = vault / actual
    original = target.read_bytes()
    target.write_bytes(original + b"\nUser correction.\n")
    _, params = write_entity(gen, vault, manifest, body="Status: alive.", generated=T0,
                             overwrite_edited=True)
    check("file bytes restored", params, original, target.read_bytes())
    check("manifest entry", params, entry(scan_mod, actual, "entity", original, ()),
          manifest.get(actual))


# --------------------------------------------------------------------------- #
# Missing files (D59)
# --------------------------------------------------------------------------- #
def test_missing_file_rewritten_at_same_path(gen, vault, manifest, scan_mod):
    actual, _ = write_entity(gen, vault, manifest, generated=T0)
    (vault / actual).unlink()
    again, params = write_entity(gen, vault, manifest, generated=T1)
    check("returned path after deletion", params, actual, again)
    expected_text = gen.render_generated(kind="entity", title="Grimble", body="Status: alive.",
                                         model="qwen3-4b", generated=T1,
                                         extra={"aliases": ("Grim",)})
    data = (vault / actual).read_bytes()
    check("recreated bytes", params, expected_text.encode("utf-8"), data)
    check("manifest entry", params, entry(scan_mod, actual, "entity", data, ()),
          manifest.get(actual))
    check("files in vault", params, [actual], files(vault))


def test_missing_file_rewritten_after_manifest_reload(gen, vault, manifest, scan_mod):
    actual, _ = write_companion(gen, vault, manifest)
    manifest.save()
    (vault / actual).unlink()
    reloaded = scan_mod.Manifest.load(vault)
    again, params = write_companion(gen, vault, reloaded, generated=T1)
    check("returned path after deletion", params, actual, again)
    check_true("file recreated", params, (vault / actual).is_file(), "file exists", files(vault))
    data = (vault / actual).read_bytes()
    check("manifest hash", params, sha(data), reloaded.get(actual).hash)


# --------------------------------------------------------------------------- #
# Path validation
# --------------------------------------------------------------------------- #
INVALID_PATHS = [
    "../escape.md",
    "notes/../../escape.md",
    "notes/../x.md",
    "..",
    "notes\\x.md",
    "notes/x.txt",
    "notes/x",
    "notes/x.md.bak",
    "",
    "./x.md",
]


def _assert_rejected(gen, errs, tmp_path, vault, manifest, path):
    before = snapshot(tmp_path)
    params = dict(path=path, kind="entity", title="X", body="b", model="m", generated=T0)
    expect_raises(errs.ArchivistError, "invalid path rejected", params,
                  lambda: gen.write_generated(vault, manifest, **params))
    check("files under tmp_path unchanged (nothing written)", params, before, snapshot(tmp_path))
    check("manifest entries", params, (), manifest.entries())


@pytest.mark.parametrize("path", INVALID_PATHS)
def test_invalid_path_rejected(gen, errs, tmp_path, vault, manifest, path):
    _assert_rejected(gen, errs, tmp_path, vault, manifest, path)


def test_absolute_path_rejected(gen, errs, tmp_path, vault, manifest):
    outside = tmp_path / "outside"
    outside.mkdir()
    _assert_rejected(gen, errs, tmp_path, vault, manifest, str(outside / "x.md"))
    check("outside file created", str(outside / "x.md"), False, (outside / "x.md").exists())


def test_absolute_path_inside_root_rejected(gen, errs, tmp_path, vault, manifest):
    _assert_rejected(gen, errs, tmp_path, vault, manifest, str(vault / "x.md"))


# --------------------------------------------------------------------------- #
# Temp files
# --------------------------------------------------------------------------- #
def test_no_temp_files_left_behind(gen, vault, manifest, errs):
    write_user_file(vault, "notes/Grimble.md", b"my own note\n")
    write_entity(gen, vault, manifest, path="notes/_Grimble.md", generated=T0)
    write_entity(gen, vault, manifest, path="notes/_Grimble.md", generated=T1)  # unchanged
    write_entity(gen, vault, manifest, path="notes/_Grimble.md", body="New.", generated=T1)
    write_entity(gen, vault, manifest, path="notes/Grimble.md", kind="folder_summary")
    target = vault / "notes/_Grimble.md"
    target.write_bytes(target.read_bytes() + b"edit\n")
    try:
        write_entity(gen, vault, manifest, path="notes/_Grimble.md", body="Newer.")
    except errs.EditedFileError:
        pass
    write_entity(gen, vault, manifest, path="notes/_Grimble.md", body="Newest.",
                 overwrite_edited=True)
    expected = ["notes/Grimble.md", "notes/_Grimble.md", "notes/__Grimble.md"]
    check("all files in vault", "sequence of writes in notes/", sorted(expected), files(vault))

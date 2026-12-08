"""Round-2 clarifications of docs/contracts/generated.md (P-35r, P-36r, P-40r, P-49..P-52)."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import pytest

from gen_helpers import (  # noqa: F401  (fixtures)
    OLD_MTIME_NS,
    T0,
    T0_STR,
    T1,
    WARNING_TEXT,
    check,
    check_text,
    check_true,
    errs,
    expect_raises,
    files,
    gen,
    generated_line,
    manifest,
    q,
    scan_mod,
    sha,
    snapshot,
    vault,
    write_user_file,
)

HASH = "sha256:" + "4" * 64
USER_BYTES = b"user note\n"


def header_lines(text: str) -> list[str]:
    lines = text.split("\n")
    return lines[1:lines.index("---", 1)]


def render(gen, **overrides) -> str:
    kw = dict(kind="entity", title="Grimble", body="Body.", model="qwen3-4b", generated=T0)
    kw.update(overrides)
    return gen.render_generated(**kw)


def write(gen, vault, manifest, path, *, kind="entity", body="Body.", generated=T0, **kw):
    params = dict(path=path, kind=kind, title="T", body=body, model="m", generated=generated)
    if kind == "companion":
        params.update(sources=(path[: -len(".md")].replace("_", ""),), source_hash=HASH)
    params.update(kw)
    return gen.write_generated(vault, manifest, **params), params


# --------------------------------------------------------------------------- #
# Quoting (P-35r)
# --------------------------------------------------------------------------- #
MUST_QUOTE_R2 = [
    # bools
    "y", "Y", "n", "N", "on", "ON", "off", "Off", "yes", "No",
    # ints
    "0x1F", "0x1f", "0o17", "0b1", "1_000", "+1", "+42", "017",
    # floats
    "1e3", "1E3", "1.5e-3", ".inf", ".Inf", ".INF", "+.inf", ".nan", ".NaN", ".NAN",
    # sexagesimal
    "1:30", "190:20:30",
    # dates / timestamps
    "2026-12-08", "2026-12-08T11:00:00Z", "2026-12-08 11:00:00", "2026-12-08t11:00:00.5+03:00",
    # ends in ':'
    "foo:", "Grimble the NPC:",
    # tab / control characters
    "a\tb", "tab\tinside text", "bell\x07here", "nul\x00x", "esc\x1b[0m",
    # merge key / value key
    "=", "<<",
]

STILL_PLAIN_R2 = [
    "foo:bar",
    "a=b",
    "x << y",
    "yesterday",
    "only",
    "nano",
    "infinity war",
    "Session 1:30 notes",
    "Mon 2026-12-08 notes",
    "v1e3",
]


@pytest.mark.parametrize("value", MUST_QUOTE_R2)
def test_r2_model_value_quoted(gen, value):
    hdr = header_lines(render(gen, model=value))
    check("model line", {"model": value}, f"model: {q(value)}", hdr[1])


@pytest.mark.parametrize("value", MUST_QUOTE_R2)
def test_r2_string_extra_quoted(gen, value):
    hdr = header_lines(render(gen, extra={"status": value}))
    check("extra string line", {"extra": {"status": value}}, f"status: {q(value)}", hdr[2])


@pytest.mark.parametrize("value", MUST_QUOTE_R2)
def test_r2_tuple_item_quoted(gen, value):
    hdr = header_lines(render(gen, extra={"aliases": ("plain", value)}))
    check("aliases block", {"aliases": ("plain", value)},
          ["aliases:", "  - plain", f"  - {q(value)}"], hdr[2:5])


@pytest.mark.parametrize("value", STILL_PLAIN_R2)
def test_r2_safe_values_stay_plain(gen, value):
    hdr = header_lines(render(gen, model=value))
    check("model line", {"model": value}, f"model: {value}", hdr[1])


@pytest.mark.parametrize("char", ["\x7f", "\x9f"], ids=["DEL", "C1-x9f"])
def test_r2_non_printable_written_as_u_escape(gen, char):
    value = f"a{char}b"
    hdr = header_lines(render(gen, model=value))
    lower = "\\u" + format(ord(char), "04x")
    upper = "\\u" + format(ord(char), "04X")
    accepted = {f'model: "a{lower}b"', f'model: "a{upper}b"'}
    check_true("model line uses \\uXXXX escape", {"model": value}, hdr[1] in accepted,
               sorted(accepted), hdr[1])


# --------------------------------------------------------------------------- #
# Time truncation (P-49)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "dt, expected",
    [
        (datetime(2026, 12, 8, 11, 0, 59, 999999), "2026-12-08T11:00:59Z"),
        (datetime(2026, 12, 31, 23, 59, 59, 999999), "2026-12-31T23:59:59Z"),
        (datetime(2026, 12, 8, 11, 0, 0, 500000), "2026-12-08T11:00:00Z"),
        (datetime(2027, 1, 1, 2, 59, 59, 999999, tzinfo=timezone(timedelta(hours=3))),
         "2026-12-31T23:59:59Z"),
    ],
    ids=["999999", "year-end-999999", "half-second", "aware-999999"],
)
def test_r2_microseconds_truncated(gen, dt, expected):
    check("generated value", dt, expected, generated_line(render(gen, generated=dt)))


# --------------------------------------------------------------------------- #
# Line endings (P-50)
# --------------------------------------------------------------------------- #
PREFIX = (
    "---\narchivist: entity\nmodel: qwen3-4b\n"
    f"generated: {T0_STR}\n---\n{WARNING_TEXT}\n\n# Grimble\n"
)


@pytest.mark.parametrize(
    "body, expected_tail",
    [
        ("a\r\nb", "\na\nb\n"),
        ("a\rb", "\na\nb\n"),
        ("a\r\n\r\nb\r\n", "\na\n\nb\n"),
        ("a\r\r\n\nb", "\na\n\n\nb\n"),
        ("text\r\n\r\n\r\n", "\ntext\n"),
        ("text\r\r", "\ntext\n"),
        ("\r\n\r\n", ""),
    ],
    ids=["crlf", "cr", "crlf-blank", "mixed", "trailing-crlf", "trailing-cr", "only-crlf"],
)
def test_r2_body_line_endings_normalised(gen, body, expected_tail):
    text = render(gen, body=body)
    check_text("full text", {"body": body}, PREFIX + expected_tail, text)
    check("CR count", {"body": body}, 0, text.count("\r"))


@pytest.mark.parametrize("value, normalised",
                         [("a\r\nb", "a\nb"), ("a\rb", "a\nb"), ("a\r\n", "a\n")])
def test_r2_extra_string_line_endings(gen, value, normalised):
    text = render(gen, extra={"status": value})
    check("extra line", {"status": value}, f"status: {q(normalised)}", header_lines(text)[2])
    check("CR count", {"status": value}, 0, text.count("\r"))


def test_r2_extra_tuple_line_endings(gen):
    items = ("x\r\ny", "p\rq")
    text = render(gen, extra={"aliases": items})
    expected = ["aliases:", "  - " + q("x\ny"), "  - " + q("p\nq")]
    check("aliases block", {"aliases": items}, expected, header_lines(text)[2:5])
    check("CR count", {"aliases": items}, 0, text.count("\r"))


# --------------------------------------------------------------------------- #
# Field rules (P-51)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "kw",
    [
        dict(kind="companion", sources=(), source_hash=HASH),
        dict(kind="companion", sources=("notes/a.pdf",), source_hash=None),
        dict(kind="companion", sources=("notes/a.pdf",)),
        dict(kind="entity", sources=(), source_hash=HASH),
        dict(kind="folder_summary", sources=("notes",), source_hash=HASH),
        dict(kind="aliases", sources=("notes",), source_hash=HASH),
    ],
    ids=["companion-no-sources", "companion-hash-none", "companion-hash-omitted",
         "entity-with-hash", "folder-summary-with-hash", "aliases-with-hash"],
)
def test_r2_field_rules_rejected(gen, errs, tmp_path, vault, manifest, kw):
    params = dict(path="notes/a.pdf.md", title="a.pdf", body="b", model="m", generated=T0, **kw)
    before = snapshot(tmp_path)
    expect_raises(errs.ArchivistError, "field rules (P-51)", params,
                  lambda: gen.write_generated(vault, manifest, **params))
    check("files unchanged", params, before, snapshot(tmp_path))
    check("manifest entries", params, (), manifest.entries())


def test_r2_title_written_verbatim(gen, vault, manifest):
    title = "Grimble: the NPC #1 — “ok” [x]"
    actual, params = write(gen, vault, manifest, "_Grimble.md", title=title)
    text = (vault / actual).read_text(encoding="utf-8")
    check_true("title line verbatim", params, f"\n# {title}\n" in text, f"# {title}", text)


# --------------------------------------------------------------------------- #
# Stable collision names (P-36r)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", ["companion", "entity", "folder_summary"])
def test_r2_name_stays_after_user_file_deleted(gen, vault, manifest, kind):
    extra = {"sources": ("notes",)} if kind == "folder_summary" else {}
    write_user_file(vault, "notes/x.md", USER_BYTES)
    first, _ = write(gen, vault, manifest, "notes/x.md", kind=kind, body="v1", **extra)
    check("first path", kind, "notes/_x.md", first)
    (vault / "notes/x.md").unlink()
    for body in ["v1", "v2"]:
        actual, params = write(gen, vault, manifest, "notes/x.md", kind=kind, body=body,
                               generated=T1, **extra)
        check("path after the user file was deleted", params, "notes/_x.md", actual)
        check("files", params, ["notes/_x.md"], files(vault))
        check("manifest paths (no stale entry)", params, ("notes/_x.md",),
              tuple(e.path for e in manifest.entries()))
    text = (vault / "notes/_x.md").read_text(encoding="utf-8")
    check_true("content updated", "v2", text.endswith("\nv2\n"), "ends with v2", text[-20:])


def test_r2_name_stays_after_both_user_files_deleted(gen, vault, manifest):
    write_user_file(vault, "x.md", USER_BYTES)
    write_user_file(vault, "_x.md", USER_BYTES)
    first, _ = write(gen, vault, manifest, "x.md")
    check("first path", "x.md", "__x.md", first)
    (vault / "x.md").unlink()
    (vault / "_x.md").unlink()
    actual, params = write(gen, vault, manifest, "x.md", body="v2")
    check("path after deletions", params, "__x.md", actual)
    check("files", params, ["__x.md"], files(vault))
    check("manifest paths", params, ("__x.md",), tuple(e.path for e in manifest.entries()))


def test_r2_name_stays_after_manifest_reload(gen, vault, manifest, scan_mod):
    write_user_file(vault, "n/x.md", USER_BYTES)
    first, _ = write(gen, vault, manifest, "n/x.md")
    manifest.save()
    (vault / "n/x.md").unlink()
    reloaded = scan_mod.Manifest.load(vault)
    actual, params = write(gen, vault, reloaded, "n/x.md", body="v2")
    check("path after reload + deletion", params, first, actual)
    check("manifest paths", params, (first,), tuple(e.path for e in reloaded.entries()))


def test_r2_companion_with_other_source_not_reused(gen, vault, manifest, scan_mod):
    held_bytes = b"---\narchivist: companion\n---\nheld\n"
    write_user_file(vault, "n/a.pdf.md", held_bytes)
    held = scan_mod.ManifestEntry(path="n/a.pdf.md", kind="companion", hash=sha(held_bytes),
                                  sources=("n/other.pdf",))
    manifest.record(held)
    params = dict(path="n/a.pdf.md", kind="companion", title="a.pdf", body="b", model="m",
                  sources=("n/a.pdf",), source_hash=HASH, generated=T0)
    actual = gen.write_generated(vault, manifest, **params)
    check("returned path", params, "n/_a.pdf.md", actual)
    check("held file bytes", params, held_bytes, (vault / "n/a.pdf.md").read_bytes())
    check("held entry", params, held, manifest.get("n/a.pdf.md"))
    check("new entry sources", params, ("n/a.pdf",),
          getattr(manifest.get("n/_a.pdf.md"), "sources", None))


# --------------------------------------------------------------------------- #
# Unchanged content updates sources (P-40r)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "kind, old_sources, new_sources",
    [
        ("folder_summary", ("notes",), ("notes", "notes/sub")),
        ("entity", (), ("a.md", "b.md")),
        ("entity", ("a.md",), ()),
    ],
)
def test_r2_unchanged_write_updates_sources(gen, vault, manifest, scan_mod, kind, old_sources,
                                            new_sources):
    actual, _ = write(gen, vault, manifest, "notes/_S.md", kind=kind, sources=old_sources,
                      generated=T0)
    target = vault / actual
    os.utime(target, ns=(OLD_MTIME_NS, OLD_MTIME_NS))
    before = target.read_bytes()
    again, params = write(gen, vault, manifest, "notes/_S.md", kind=kind, sources=new_sources,
                          generated=T1)
    check("returned path", params, actual, again)
    check("bytes unchanged", params, before, target.read_bytes())
    check("mtime_ns unchanged", params, OLD_MTIME_NS, target.stat().st_mtime_ns)
    check("manifest entry", params,
          scan_mod.ManifestEntry(path=actual, kind=kind, hash=sha(before), sources=new_sources),
          manifest.get(actual))


# --------------------------------------------------------------------------- #
# Paths (P-52)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("path", ["notes/x.MD", "notes/x.Md", "notes/x.mD", "X.MD"])
def test_r2_upper_case_md_rejected(gen, errs, tmp_path, vault, manifest, path):
    params = dict(path=path, kind="entity", title="X", body="b", model="m", generated=T0)
    before = snapshot(tmp_path)
    expect_raises(errs.ArchivistError, "upper-case .md extension", params,
                  lambda: gen.write_generated(vault, manifest, **params))
    check("files unchanged", params, before, snapshot(tmp_path))
    check("manifest entries", params, (), manifest.entries())


def test_r2_folder_at_candidate_is_taken(gen, vault, manifest):
    (vault / "notes/x.md").mkdir(parents=True)
    actual, params = write(gen, vault, manifest, "notes/x.md")
    check("returned path", params, "notes/_x.md", actual)
    check("folder still a folder", params, True, (vault / "notes/x.md").is_dir())


def test_r2_folder_and_user_file_on_ladder(gen, vault, manifest):
    write_user_file(vault, "notes/x.md", USER_BYTES)
    (vault / "notes/_x.md").mkdir()
    actual, params = write(gen, vault, manifest, "notes/x.md")
    check("returned path", params, "notes/__x.md", actual)
    check("user file bytes", params, USER_BYTES, (vault / "notes/x.md").read_bytes())
    check("folder still a folder", params, True, (vault / "notes/_x.md").is_dir())


REMOVE_INVALID = [
    "../victim.md",
    "notes/../../victim.md",
    "notes/../_G.md",
    "notes\\_G.md",
    "./notes/_G.md",
    "notes/sub/../_G.md",
    "notes/_G.MD",
    "notes/_G.txt",
    "",
]


@pytest.mark.parametrize("path", REMOVE_INVALID)
def test_r2_remove_validates_path(gen, errs, tmp_path, vault, manifest, path):
    (tmp_path / "victim.md").write_bytes(USER_BYTES)
    write(gen, vault, manifest, "notes/_G.md")
    before_files = snapshot(tmp_path)
    before_entries = manifest.entries()
    expect_raises(errs.ArchivistError, "remove_generated invalid path", path,
                  lambda: gen.remove_generated(vault, manifest, path))
    check("files unchanged", path, before_files, snapshot(tmp_path))
    check("manifest entries unchanged", path, before_entries, manifest.entries())


def test_r2_remove_rejects_absolute_path_of_generated_file(gen, errs, tmp_path, vault, manifest):
    actual, _ = write(gen, vault, manifest, "notes/_G.md")
    path = str(vault / actual)
    before_files = snapshot(tmp_path)
    before_entries = manifest.entries()
    expect_raises(errs.ArchivistError, "remove_generated absolute path", path,
                  lambda: gen.remove_generated(vault, manifest, path))
    check("files unchanged", path, before_files, snapshot(tmp_path))
    check("manifest entries unchanged", path, before_entries, manifest.entries())

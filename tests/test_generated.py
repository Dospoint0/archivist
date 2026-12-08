"""Tests for archivist.generated (docs/contracts/generated.md). tmp_path only."""

from __future__ import annotations

import hashlib
import json
import os
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from archivist.errors import ArchivistError, EditedFileError
from archivist.generated import (
    WARNING,
    remove_generated,
    render_generated,
    write_generated,
)
from archivist.scan import Manifest, ManifestEntry, hash_file

T0 = datetime(2026, 12, 8, 11, 0, 0)
T1 = datetime(2026, 12, 9, 12, 30, 15)
HASH = "sha256:" + "a" * 64


def sha(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def render(**kw) -> str:
    args = dict(kind="entity", title="T", body="", model="m", generated=T0)
    args.update(kw)
    return render_generated(**args)


def header_value(text: str, key: str) -> str:
    for line in text.split("\n"):
        if line.startswith(f"{key}:"):
            return line[len(key) + 1 :].lstrip(" ")
    raise AssertionError(f"{key} not in {text!r}")


def write(root: Path, manifest: Manifest, **kw) -> str:
    args = dict(path="x.md", kind="entity", title="T", body="b", model="m", generated=T0)
    args.update(kw)
    return write_generated(root, manifest, **args)


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    root = tmp_path / "vault"
    root.mkdir()
    return root


# ---------------------------------------------------------------- render


def test_render_companion_layout() -> None:
    text = render_generated(
        kind="companion",
        title="report.pdf",
        body="Hello\n\nWorld\n\n\n",
        model="PyMuPDF 1.26.5",
        generated=T0,
        source="report.pdf",
        source_hash=HASH,
    )
    expected = (
        "---\n"
        "archivist: companion\n"
        "source: report.pdf\n"
        f"source_hash: {HASH}\n"
        "model: PyMuPDF 1.26.5\n"
        "generated: 2026-12-08T11:00:00Z\n"
        "---\n"
        f"{WARNING}\n"
        "\n"
        "# report.pdf\n"
        "\n"
        "Hello\n\nWorld\n"
    )
    assert text == expected, f"\nexpected {expected!r}\nactual   {text!r}"


def test_warning_text() -> None:
    assert WARNING == (
        "<!-- App-owned file. You may correct it; your corrections are kept, "
        "but the app may rewrite other parts. -->"
    )


def test_render_extra_and_empty_body() -> None:
    text = render(
        kind="entity",
        title="Grimble",
        extra={"aliases": ("Grim", "G. the Great"), "tags": (), "status": "alive"},
    )
    expected = (
        "---\narchivist: entity\nmodel: m\n"
        "aliases:\n  - Grim\n  - G. the Great\n"
        "tags: []\nstatus: alive\n"
        "generated: 2026-12-08T11:00:00Z\n---\n"
        f"{WARNING}\n\n# Grimble\n"
    )
    assert text == expected, f"\nexpected {expected!r}\nactual   {text!r}"


def test_render_body_crlf_and_newline_only() -> None:
    assert render(body="a\r\nb\r\n").endswith("# T\n\na\nb\n")
    assert render(body="\n\n").endswith("# T\n")
    assert "\r" not in render(body="x\ry")


def test_render_timezones() -> None:
    aware = datetime(2026, 12, 8, 14, 0, 0, 999, tzinfo=timezone(timedelta(hours=3)))
    assert header_value(render(generated=aware), "generated") == "2026-12-08T11:00:00Z"
    assert header_value(render(generated=T1), "generated") == "2026-12-09T12:30:15Z"


@pytest.mark.parametrize(
    "value",
    [
        "", " lead", "trail ", "a: b", "a #b", "-x", "?x", ":x", ",x", "[x", "]x",
        "{x", "}x", "#x", "&x", "*x", "!x", "|x", ">x", "'x", '"x', "%x", "@x", "`x",
        "a\nb", "true", "TRUE", "No", "yes", "off", "null", "Null", "~", "1.5", "42",
        "-3", "0x1F", "1e3", ".inf", "-.INF", ".NaN", "2026-12-08", "1:30", "key:",
        "tab\there", "ctl\x7f", "y", "N", "on", "0o17", "0b1", "1_000", "+1", "=", "<<",
        "2026-12-08T11:00:00Z", "line\u2028sep",
    ],
)
def test_render_quotes_unsafe_values(value: str) -> None:
    got = header_value(render(model=value), "model")
    assert got.startswith('"'), f"input {value!r}: expected quoted, got {got!r}"
    assert json.loads(got) == value, f"input {value!r}: {got!r} does not decode back"


@pytest.mark.parametrize(
    "value",
    ["PyMuPDF 1.26.5", "report.pdf", HASH, "Grimble", "a:b", "a#b", "notes/x.md",
     "Éowyn", "v1.2.3", "2026-12-08.md"],
)
def test_render_plain_safe_values(value: str) -> None:
    got = header_value(render(model=value), "model")
    assert got == value, f"input {value!r}: expected plain, got {got!r}"


def test_render_quotes_tuple_items() -> None:
    text = render(extra={"aliases": ("yes", "ok")})
    assert '  - "yes"\n  - ok\n' in text, text


def test_render_quote_uses_json_without_ascii_escape() -> None:
    got = header_value(render(model='Café "x"\n'), "model")
    assert got == json.dumps('Café "x"\n', ensure_ascii=False), got


def test_render_rejects_bad_input() -> None:
    with pytest.raises(ArchivistError):
        render(kind="bogus")
    with pytest.raises(ArchivistError):
        render(title="a\nb")
    with pytest.raises(ArchivistError):
        render(extra={"model": "x"})
    with pytest.raises(ArchivistError):
        render(extra={"bad key": "x"})
    with pytest.raises(TypeError):
        render(extra={"aliases": ["list"]})


# ---------------------------------------------------------------- write


def test_write_companion(vault: Path) -> None:
    (vault / "docs").mkdir()
    (vault / "docs" / "report.pdf").write_bytes(b"%PDF")
    m = Manifest.load(vault)
    actual = write(
        vault, m, path="docs/report.pdf.md", kind="companion", title="report.pdf",
        body="text", model="PyMuPDF 1.26.5", sources=("docs/report.pdf",), source_hash=HASH,
    )
    assert actual == "docs/report.pdf.md"
    data = (vault / actual).read_bytes()
    assert data.decode() == render_generated(
        kind="companion", title="report.pdf", body="text", model="PyMuPDF 1.26.5",
        generated=T0, source="report.pdf", source_hash=HASH,
    )
    entry = m.get(actual)
    assert entry == ManifestEntry(
        path=actual, kind="companion", hash=sha(data), sources=("docs/report.pdf",)
    ), entry
    assert hash_file(vault / actual) == entry.hash
    # caller saves (P-39)
    assert not (vault / ".archivist").exists()
    assert [p.name for p in (vault / "docs").iterdir() if p.name.startswith(".")] == []


def test_write_creates_folders_and_default_time(vault: Path) -> None:
    m = Manifest.load(vault)
    actual = write_generated(
        vault, m, path="a/b/_Grimble.md", kind="entity", title="Grimble", body="", model="m"
    )
    text = (vault / actual).read_text()
    stamp = datetime.strptime(header_value(text, "generated"), "%Y-%m-%dT%H:%M:%SZ")
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    assert abs((now - stamp).total_seconds()) < 60, (now, stamp)


@pytest.mark.parametrize(
    "path", ["", "/abs.md", "../x.md", "a/../x.md", "./x.md", "a//x.md", "a\\x.md",
             "x.txt", "x.MD", ".archivist/x.md"],
)
def test_write_rejects_bad_paths(vault: Path, path: str) -> None:
    m = Manifest.load(vault)
    with pytest.raises(ArchivistError):
        write(vault, m, path=path)
    assert list(vault.iterdir()) == [], f"input {path!r} wrote {list(vault.iterdir())}"
    assert len(m) == 0


def test_write_rejects_other_root(vault: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ArchivistError):
        write(other, Manifest.load(vault))


def test_name_collision_with_user_file(vault: Path) -> None:
    (vault / "notes").mkdir()
    user = vault / "notes" / "Grimble.md.md"
    user.write_bytes(b"mine")
    m = Manifest.load(vault)
    actual = write(vault, m, path="notes/Grimble.md.md")
    assert actual == "notes/_Grimble.md.md", actual
    assert user.read_bytes() == b"mine"
    (vault / "notes" / "_Grimble.md.md").write_bytes(b"mine too")
    m2 = Manifest.load(vault)
    assert write(vault, m2, path="notes/Grimble.md.md") == "notes/__Grimble.md.md"


def test_name_collision_with_other_kind(vault: Path) -> None:
    m = Manifest.load(vault)
    assert write(vault, m, path="x.md", kind="folder_summary") == "x.md"
    assert write(vault, m, path="x.md", kind="entity") == "_x.md"
    # same kind reuses its own file
    assert write(vault, m, path="x.md", kind="entity", body="new") == "_x.md"
    assert write(vault, m, path="x.md", kind="folder_summary", body="new") == "x.md"


def test_same_kind_entry_is_rewritten(vault: Path) -> None:
    m = Manifest.load(vault)
    write(vault, m, body="one")
    write(vault, m, body="two", generated=T1)
    text = (vault / "x.md").read_text()
    assert text.endswith("\ntwo\n") and "2026-12-09T12:30:15Z" in text, text
    assert m.get("x.md").hash == sha(text.encode())


def test_unchanged_content_not_rewritten(vault: Path) -> None:
    m = Manifest.load(vault)
    write(vault, m, body="same")
    before = (vault / "x.md").read_bytes()
    entry = m.get("x.md")
    os.utime(vault / "x.md", ns=(1, 1))
    assert write(vault, m, body="same", generated=T1, sources=("other",)) == "x.md"
    assert (vault / "x.md").read_bytes() == before
    assert os.stat(vault / "x.md").st_mtime_ns == 1
    assert m.get("x.md") == ManifestEntry(
        path="x.md", kind=entry.kind, hash=entry.hash, sources=("other",)
    ), m.get("x.md")  # P-40r


def test_edited_file_raises(vault: Path) -> None:
    m = Manifest.load(vault)
    write(vault, m, body="one")
    (vault / "x.md").write_text("corrected by user\n")
    with pytest.raises(EditedFileError):
        write(vault, m, body="two")
    assert (vault / "x.md").read_text() == "corrected by user\n"
    assert issubclass(EditedFileError, ArchivistError)
    write(vault, m, body="two", overwrite_edited=True)
    assert (vault / "x.md").read_text().endswith("\ntwo\n")
    assert m.get("x.md").hash == hash_file(vault / "x.md")


def test_missing_file_rewritten(vault: Path) -> None:
    m = Manifest.load(vault)
    write(vault, m, body="one")
    (vault / "x.md").unlink()
    assert write(vault, m, body="one") == "x.md"
    assert (vault / "x.md").exists()


def test_symlinked_folder_refused(vault: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (vault / "link").symlink_to(outside, target_is_directory=True)
    m = Manifest.load(vault)
    with pytest.raises(ArchivistError):
        write(vault, m, path="link/x.md")
    assert list(outside.iterdir()) == []


def test_nfd_user_file_is_not_overwritten(vault: Path) -> None:
    nfd = unicodedata.normalize("NFD", "Café.md")
    (vault / nfd).write_bytes(b"mine")
    m = Manifest.load(vault)
    actual = write(vault, m, path=unicodedata.normalize("NFD", "Café.md"))
    assert actual == unicodedata.normalize("NFC", "_Café.md"), actual
    assert (vault / nfd).read_bytes() == b"mine"


def test_manifest_round_trip(vault: Path) -> None:
    m = Manifest.load(vault)
    actual = write(vault, m, path="d/x.md", sources=("d",), kind="folder_summary")
    m.save()
    assert Manifest.load(vault).get(actual) == m.get(actual)


# ---------------------------------------------------------------- remove


def test_remove_generated(vault: Path) -> None:
    m = Manifest.load(vault)
    actual = write(vault, m, path="a/x.md")
    remove_generated(vault, m, actual)
    assert not (vault / actual).exists()
    assert m.get(actual) is None
    # entry whose file is already gone
    write(vault, m, path="a/y.md")
    (vault / "a" / "y.md").unlink()
    remove_generated(vault, m, "a/y.md")
    assert m.get("a/y.md") is None


def test_remove_refuses_user_file(vault: Path) -> None:
    user = vault / "user.md"
    user.write_bytes(b"mine")
    m = Manifest.load(vault)
    with pytest.raises(ArchivistError):
        remove_generated(vault, m, "user.md")
    assert user.read_bytes() == b"mine"


# ---------------------------------------------------------------- round 2


def test_stable_name_after_earlier_candidate_frees(vault: Path) -> None:
    user = vault / "x.md"
    user.write_bytes(b"mine")
    m = Manifest.load(vault)
    assert write(vault, m) == "_x.md"
    user.unlink()  # x.md is free now, but the name never moves (P-36r)
    assert write(vault, m, body="two") == "_x.md"
    assert not user.exists()
    (vault / "_x.md").unlink()  # missing file is recreated at its recorded name
    assert write(vault, m, body="two") == "_x.md"
    assert not user.exists()


def test_companion_ladder_matches_source(vault: Path) -> None:
    m = Manifest.load(vault)
    m.record(ManifestEntry(path="a.pdf.md", kind="companion", hash=HASH, sources=("A.pdf",)))
    kw = dict(path="a.pdf.md", kind="companion", source_hash=HASH, sources=("a.pdf",))
    assert write(vault, m, **kw) == "_a.pdf.md"
    assert m.get("a.pdf.md").sources == ("A.pdf",)
    assert write(vault, m, body="again", **kw) == "_a.pdf.md"


def test_unchanged_does_not_record_when_same_sources(vault: Path) -> None:
    m = Manifest.load(vault)
    write(vault, m, sources=("s",))
    entry = m.get("x.md")
    write(vault, m, sources=("s",), generated=T1)
    assert m.get("x.md") is entry


def test_microseconds_truncated() -> None:
    t = datetime(2026, 12, 8, 11, 0, 0, 999999)
    assert header_value(render(generated=t), "generated") == "2026-12-08T11:00:00Z"
    aware = t.replace(tzinfo=timezone(timedelta(hours=-5)))
    assert header_value(render(generated=aware), "generated") == "2026-12-08T16:00:00Z"


def test_line_endings_in_extra() -> None:
    text = render(extra={"note": "a\r\nb\rc", "list": ("x\r\ny", "ok")})
    assert 'note: "a\\nb\\nc"\n' in text, text
    assert '  - "x\\ny"\n  - ok\n' in text, text
    assert "\r" not in text


@pytest.mark.parametrize(
    "kw",
    [
        dict(kind="companion", source_hash=HASH),
        dict(kind="companion", source="a.pdf"),
        dict(kind="entity", source="a.pdf"),
        dict(kind="entity", source_hash=HASH),
        dict(kind="folder_summary", source="a.pdf", source_hash=HASH),
    ],
)
def test_render_field_rules(kw: dict) -> None:
    with pytest.raises(ArchivistError):
        render(**kw)


def test_write_field_rules(vault: Path) -> None:
    m = Manifest.load(vault)
    with pytest.raises(ArchivistError):
        write(vault, m, path="a.pdf.md", kind="companion", sources=(), source_hash=HASH)
    with pytest.raises(ArchivistError):
        write(vault, m, path="a.pdf.md", kind="companion", sources=("a.pdf",))
    with pytest.raises(ArchivistError):
        write(vault, m, kind="entity", source_hash=HASH)
    assert list(vault.iterdir()) == [] and len(m) == 0


def test_title_verbatim() -> None:
    assert "\n#  *odd* title: yes \n" in render(title=" *odd* title: yes ")


def test_folder_at_candidate_is_taken(vault: Path) -> None:
    (vault / "x.md").mkdir()
    m = Manifest.load(vault)
    assert write(vault, m) == "_x.md"
    assert (vault / "x.md").is_dir()


@pytest.mark.parametrize(
    "path", ["", "/abs.md", "../x.md", "a/../x.md", "./x.md", "a\\x.md", "x.txt", "x.MD"]
)
def test_remove_validates_path(vault: Path, path: str) -> None:
    m = Manifest.load(vault)
    with pytest.raises(ArchivistError):
        remove_generated(vault, m, path)

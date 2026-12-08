"""Round-3 clarifications of docs/contracts/generated.md (P-54 to P-58), plus the round-2
wording changes made at the same time (P-36r fewest-underscores reuse, title line breaks)."""

from __future__ import annotations

import os
import unicodedata
from pathlib import Path

import pytest

from gen_helpers import (  # noqa: F401  (fixtures)
    T0,
    T1,
    check,
    check_true,
    errs,
    expect_raises,
    files,
    gen,
    manifest,
    q,
    scan_mod,
    sha,
    snapshot,
    vault,
    write_user_file,
)

USER_BYTES = b"the user's own note\n"
NFC_NAME = unicodedata.normalize("NFC", "Café.md")
NFD_NAME = unicodedata.normalize("NFD", "Café.md")
assert NFC_NAME != NFD_NAME


def header_lines(text: str) -> list[str]:
    lines = text.split("\n")
    return lines[1:lines.index("---", 1)]


def write(gen, vault, manifest, path, *, kind="entity", body="Body.", generated=T0, **kw):
    params = dict(path=path, kind=kind, title="T", body=body, model="m", generated=generated)
    params.update(kw)
    return gen.write_generated(vault, manifest, **params), params


def listing(folder: Path) -> list[str]:
    return sorted(os.listdir(folder))


@pytest.fixture
def unicode_distinct_fs(tmp_path):
    probe = tmp_path / "probe"
    probe.mkdir()
    (probe / NFC_NAME).write_bytes(b"1")
    (probe / NFD_NAME).write_bytes(b"2")
    if len(os.listdir(probe)) != 2:
        pytest.skip("file system normalises Unicode names; NFC/NFD names can't coexist")
    for p in list(probe.iterdir()):
        p.unlink()
    probe.rmdir()


@pytest.fixture
def case_sensitive_fs(tmp_path):
    probe = tmp_path / "caseprobe"
    probe.mkdir()
    (probe / "a.md").write_bytes(b"1")
    (probe / "A.md").write_bytes(b"2")
    if len(os.listdir(probe)) != 2:
        pytest.skip("file system is case-insensitive")
    for p in list(probe.iterdir()):
        p.unlink()
    probe.rmdir()


# --------------------------------------------------------------------------- #
# P-55 exact on-disk names (NFC app file vs NFD user file)
# --------------------------------------------------------------------------- #
def test_r3_remove_nfc_app_file_keeps_nfd_user_file(gen, vault, manifest, unicode_distinct_fs):
    app_path = "notes/" + NFC_NAME
    actual, _ = write(gen, vault, manifest, app_path)
    check("app path", app_path, app_path, actual)
    write_user_file(vault, "notes/" + NFD_NAME, USER_BYTES)
    gen.remove_generated(vault, manifest, app_path)
    names = listing(vault / "notes")
    check("names in notes/ after remove", app_path, [NFD_NAME], names)
    check("user NFD file bytes", NFD_NAME, USER_BYTES, (vault / "notes" / NFD_NAME).read_bytes())
    check("manifest entry", app_path, None, manifest.get(app_path))


def test_r3_remove_missing_nfc_app_file_keeps_nfd_user_file(gen, vault, manifest,
                                                            unicode_distinct_fs):
    app_path = "notes/" + NFC_NAME
    write(gen, vault, manifest, app_path)
    (vault / app_path).unlink()
    write_user_file(vault, "notes/" + NFD_NAME, USER_BYTES)
    gen.remove_generated(vault, manifest, app_path)
    check("names in notes/", app_path, [NFD_NAME], listing(vault / "notes"))
    check("user NFD file bytes", NFD_NAME, USER_BYTES, (vault / "notes" / NFD_NAME).read_bytes())
    check("manifest entry", app_path, None, manifest.get(app_path))


def test_r3_overwrite_edited_touches_only_exact_nfc_name(gen, vault, manifest,
                                                         unicode_distinct_fs):
    app_path = "notes/" + NFC_NAME
    write(gen, vault, manifest, app_path, body="v1")
    target = vault / app_path
    target.write_bytes(target.read_bytes() + b"user edit\n")
    write_user_file(vault, "notes/" + NFD_NAME, USER_BYTES)
    actual, params = write(gen, vault, manifest, app_path, body="v2", generated=T1,
                           overwrite_edited=True)
    check("returned path", params, app_path, actual)
    check("user NFD file bytes", params, USER_BYTES, (vault / "notes" / NFD_NAME).read_bytes())
    check("names in notes/", params, sorted([NFC_NAME, NFD_NAME]), listing(vault / "notes"))
    text = target.read_bytes().decode("utf-8")
    check_true("app file rewritten", params, text.endswith("\nv2\n"), "ends with v2", text[-20:])


def test_r3_regenerate_changed_content_keeps_nfd_user_file(gen, vault, manifest,
                                                           unicode_distinct_fs):
    app_path = "notes/" + NFC_NAME
    write(gen, vault, manifest, app_path, body="v1")
    write_user_file(vault, "notes/" + NFD_NAME, USER_BYTES)
    actual, params = write(gen, vault, manifest, app_path, body="v2", generated=T1)
    check("returned path", params, app_path, actual)
    check("user NFD file bytes", params, USER_BYTES, (vault / "notes" / NFD_NAME).read_bytes())


def test_r3_missing_app_file_with_nfd_user_file_never_replaces_it(gen, errs, vault, manifest,
                                                                  unicode_distinct_fs):
    app_path = "notes/" + NFC_NAME
    write(gen, vault, manifest, app_path)
    (vault / app_path).unlink()
    write_user_file(vault, "notes/" + NFD_NAME, USER_BYTES)
    try:  # outcome (new name or error) is not specified; only the user file's safety is
        write(gen, vault, manifest, app_path, body="v2", generated=T1)
    except errs.ArchivistError:
        pass
    check("user NFD file bytes", app_path, USER_BYTES,
          (vault / "notes" / NFD_NAME).read_bytes())


def test_r3_nfd_user_file_counts_as_taken_on_ladder(gen, vault, manifest, unicode_distinct_fs):
    write_user_file(vault, "notes/" + NFD_NAME, USER_BYTES)
    app_path = "notes/" + NFC_NAME
    actual, params = write(gen, vault, manifest, app_path)
    check("returned path", params, "notes/_" + NFC_NAME, actual)
    check("user NFD file bytes", params, USER_BYTES, (vault / "notes" / NFD_NAME).read_bytes())
    check("names in notes/", params, sorted([NFD_NAME, "_" + NFC_NAME]),
          listing(vault / "notes"))


def test_r3_case_variant_user_file_counts_as_taken(gen, vault, manifest, case_sensitive_fs):
    write_user_file(vault, "notes/grimble.md", USER_BYTES)
    actual, params = write(gen, vault, manifest, "notes/Grimble.md")
    check("returned path", params, "notes/_Grimble.md", actual)
    check("user file bytes", params, USER_BYTES, (vault / "notes/grimble.md").read_bytes())
    check("names in notes/", params, ["_Grimble.md", "grimble.md"], listing(vault / "notes"))


def test_r3_remove_keeps_case_variant_user_file(gen, vault, manifest, case_sensitive_fs):
    write(gen, vault, manifest, "notes/Grimble.md")
    (vault / "notes/Grimble.md").unlink()
    write_user_file(vault, "notes/grimble.md", USER_BYTES)
    gen.remove_generated(vault, manifest, "notes/Grimble.md")
    check("names in notes/", "notes/Grimble.md", ["grimble.md"], listing(vault / "notes"))
    check("user file bytes", "notes/grimble.md", USER_BYTES,
          (vault / "notes/grimble.md").read_bytes())
    check("manifest entry", "notes/Grimble.md", None, manifest.get("notes/Grimble.md"))


# --------------------------------------------------------------------------- #
# P-56 portable path rules
# --------------------------------------------------------------------------- #
REJECTED = [
    "notes/a:b.md", "notes/a<b.md", "notes/a>b.md", 'notes/a"b.md', "notes/a|b.md",
    "notes/a?b.md", "notes/a*b.md",
    "bad:dir/x.md", "dir<1>/x.md", "q?/x.md",
    "notes/a\x01b.md", "notes/a\tb.md", "notes/a\nb.md", "ctl\x1f/x.md",
    "dir /x.md", "dir./x.md", "notes/sub./x.md",
    "CON", "CON.md", "con.md", "Con.md", "PRN.md", "aux.md", "NUL.md",
    "COM1.md", "com5.md", "COM9.md", "LPT1.md", "lpt9.md",
    "CON/x.md", "notes/nul/x.md", "LPT1/x.md",
]


@pytest.mark.parametrize("path", REJECTED)
def test_r3_non_portable_path_rejected(gen, errs, tmp_path, vault, manifest, path):
    params = dict(path=path, kind="entity", title="X", body="b", model="m", generated=T0)
    before = snapshot(tmp_path)
    before_dirs = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    expect_raises(errs.ArchivistError, "non-portable path (P-56)", params,
                  lambda: gen.write_generated(vault, manifest, **params))
    check("files unchanged", params, before, snapshot(tmp_path))
    check("entries under tmp_path unchanged (no folders created)", params, before_dirs,
          sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")))
    check("manifest entries", params, (), manifest.entries())


@pytest.mark.parametrize("path", ["notes/a:b.md", "CON.md", "dir./x.md", "notes/a|b.md"])
def test_r3_remove_non_portable_path_rejected(gen, errs, vault, manifest, path):
    expect_raises(errs.ArchivistError, "remove_generated non-portable path (P-56)", path,
                  lambda: gen.remove_generated(vault, manifest, path))


@pytest.mark.parametrize("path", ["notes/CONSOLE.md", "notes/Conan.md", "notes/COM10.md",
                                  "notes/LPT.md", "notes/x.y.md", "notes/a-b_c (1).md"])
def test_r3_portable_lookalikes_accepted(gen, vault, manifest, path):
    actual, params = write(gen, vault, manifest, path)
    check("returned path", params, path, actual)
    check_true("file written", params, (vault / path).is_file(), "file exists", files(vault))


# --------------------------------------------------------------------------- #
# P-57 integer-like values quoted
# --------------------------------------------------------------------------- #
INT_LIKE = ["08", "09", "+089", "09_1", "0_9", "+_1", "+_0", "-08", "_1", "1_", "007", "123"]


@pytest.mark.parametrize("value", INT_LIKE)
def test_r3_integer_like_model_quoted(gen, value):
    text = gen.render_generated(kind="entity", title="T", body="b", model=value, generated=T0)
    check("model line", {"model": value}, f"model: {q(value)}", header_lines(text)[1])


@pytest.mark.parametrize("value", INT_LIKE)
def test_r3_integer_like_extra_quoted(gen, value):
    text = gen.render_generated(kind="entity", title="T", body="b", model="m", generated=T0,
                                extra={"status": value, "aliases": (value,)})
    check("extra lines", {"status": value, "aliases": (value,)},
          [f"status: {q(value)}", "aliases:", f"  - {q(value)}"], header_lines(text)[2:5])


# --------------------------------------------------------------------------- #
# P-58 remove_generated leaves non-regular files alone
# --------------------------------------------------------------------------- #
def _record(manifest, scan_mod, path):
    manifest.record(scan_mod.ManifestEntry(path=path, kind="entity", hash=sha(b"x"), sources=()))


def test_r3_remove_leaves_folder(gen, vault, manifest, scan_mod):
    write_user_file(vault, "notes/_D.md/inside.txt", USER_BYTES)
    _record(manifest, scan_mod, "notes/_D.md")
    gen.remove_generated(vault, manifest, "notes/_D.md")
    check("folder still there", "notes/_D.md", True, (vault / "notes/_D.md").is_dir())
    check("folder content", "notes/_D.md", USER_BYTES,
          (vault / "notes/_D.md/inside.txt").read_bytes())
    check("manifest entry", "notes/_D.md", None, manifest.get("notes/_D.md"))


@pytest.mark.parametrize("target_kind", ["inside", "outside", "dangling"])
def test_r3_remove_leaves_symlink(gen, tmp_path, vault, manifest, scan_mod, target_kind):
    if target_kind == "inside":
        target = write_user_file(vault, "notes/real.md", USER_BYTES)
    elif target_kind == "outside":
        target = write_user_file(tmp_path, "outside/real.md", USER_BYTES)
    else:
        target = tmp_path / "nowhere.md"
    link = vault / "notes/_L.md"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)
    _record(manifest, scan_mod, "notes/_L.md")
    before = snapshot(tmp_path)
    gen.remove_generated(vault, manifest, "notes/_L.md")
    check("symlink still there", target_kind, True, link.is_symlink())
    check("symlink target", target_kind, str(target), os.readlink(link))
    check("files unchanged", target_kind, before, snapshot(tmp_path))
    check("manifest entry", target_kind, None, manifest.get("notes/_L.md"))


@pytest.mark.parametrize("real_dir_in_vault", [False, True], ids=["outside", "inside"])
def test_r3_remove_leaves_file_under_symlinked_parent(gen, tmp_path, vault, manifest, scan_mod,
                                                     real_dir_in_vault):
    real = (vault / "realdir") if real_dir_in_vault else (tmp_path / "realdir")
    real.mkdir()
    (real / "_G.md").write_bytes(USER_BYTES)
    (vault / "linked").symlink_to(real, target_is_directory=True)
    _record(manifest, scan_mod, "linked/_G.md")
    before = snapshot(tmp_path)
    gen.remove_generated(vault, manifest, "linked/_G.md")
    check("file under symlinked parent", "linked/_G.md", USER_BYTES,
          (real / "_G.md").read_bytes())
    check("symlinked parent still a symlink", "linked", True, (vault / "linked").is_symlink())
    check("files unchanged", "linked/_G.md", before, snapshot(tmp_path))
    check("manifest entry", "linked/_G.md", None, manifest.get("linked/_G.md"))


def test_r3_remove_under_nested_symlinked_parent(gen, tmp_path, vault, manifest, scan_mod):
    real = tmp_path / "realdir"
    (real / "sub").mkdir(parents=True)
    (real / "sub/_G.md").write_bytes(USER_BYTES)
    (vault / "a").mkdir()
    (vault / "a/linked").symlink_to(real, target_is_directory=True)
    _record(manifest, scan_mod, "a/linked/sub/_G.md")
    gen.remove_generated(vault, manifest, "a/linked/sub/_G.md")
    check("file under symlinked ancestor", "a/linked/sub/_G.md", USER_BYTES,
          (real / "sub/_G.md").read_bytes())
    check("manifest entry", "a/linked/sub/_G.md", None, manifest.get("a/linked/sub/_G.md"))


# --------------------------------------------------------------------------- #
# P-54 publish without clobbering (hook: the contract names os.link)
# --------------------------------------------------------------------------- #
def test_r3_user_file_appearing_before_publish_is_not_overwritten(gen, vault, manifest,
                                                                  monkeypatch):
    real_link = os.link
    target = vault / "notes/x.md"
    state = {"injected": False}

    def racing_link(src, dst, *args, **kwargs):
        if not state["injected"] and os.path.basename(os.fsdecode(dst)) == "x.md":
            state["injected"] = True
            target.write_bytes(USER_BYTES)  # the user saves a file at the target name
        return real_link(src, dst, *args, **kwargs)

    (vault / "notes").mkdir()
    monkeypatch.setattr(os, "link", racing_link)
    actual, params = write(gen, vault, manifest, "notes/x.md")
    monkeypatch.undo()
    if not state["injected"]:
        pytest.skip("os.link was not called for notes/x.md; race can't be simulated black-box")
    check("returned path", params, "notes/_x.md", actual)
    check("user file bytes", params, USER_BYTES, target.read_bytes())
    check("files", params, ["notes/_x.md", "notes/x.md"], files(vault))
    check("manifest paths", params, ("notes/_x.md",), tuple(e.path for e in manifest.entries()))


# --------------------------------------------------------------------------- #
# Round-2 wording changes (P-36r fewest underscores; title line breaks)
# --------------------------------------------------------------------------- #
def test_r3_reuse_entry_across_gap(gen, vault, manifest):
    write_user_file(vault, "n/x.md", USER_BYTES)
    write_user_file(vault, "n/_x.md", USER_BYTES)
    first, _ = write(gen, vault, manifest, "n/x.md", body="v1")
    check("first path", "n/x.md", "n/__x.md", first)
    (vault / "n/_x.md").unlink()  # gap at _x.md; x.md still a user file
    actual, params = write(gen, vault, manifest, "n/x.md", body="v2", generated=T1)
    check("path across the gap", params, "n/__x.md", actual)
    check("files", params, ["n/__x.md", "n/x.md"], files(vault))


def test_r3_reuse_fewest_underscores(gen, vault, manifest, scan_mod):
    for rel in ["n/__x.md", "n/___x.md"]:
        data = write_user_file(vault, rel, b"app " + rel.encode()).read_bytes()
        manifest.record(scan_mod.ManifestEntry(path=rel, kind="entity", hash=sha(data),
                                               sources=()))
    actual, params = write(gen, vault, manifest, "n/x.md", body="v2")
    check("reused path", params, "n/__x.md", actual)
    check("___x.md untouched", params, b"app n/___x.md", (vault / "n/___x.md").read_bytes())
    check("x.md / _x.md not created", params, [False, False],
          [(vault / "n/x.md").exists(), (vault / "n/_x.md").exists()])


@pytest.mark.parametrize("title", ["a\nb", "a\r\nb", "a\rb", "trailing\n"])
def test_r3_title_with_line_break_rejected(gen, errs, tmp_path, vault, manifest, title):
    params = dict(path="_T.md", kind="entity", title=title, body="b", model="m", generated=T0)
    before = snapshot(tmp_path)
    expect_raises(errs.ArchivistError, "title with line break", params,
                  lambda: gen.write_generated(vault, manifest, **params))
    check("files unchanged", params, before, snapshot(tmp_path))
    check("manifest entries", params, (), manifest.entries())

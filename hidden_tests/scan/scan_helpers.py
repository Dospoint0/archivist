"""Plain helper functions for the archivist.scan black-box tests."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys



def write(root: pathlib.Path, rel: str, data: bytes | str = b"x") -> pathlib.Path:
    p = root.joinpath(*rel.split("/"))
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        data = data.encode("utf-8")
    p.write_bytes(data)
    return p


def sha(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return "sha256:" + hashlib.sha256(data).hexdigest()


def describe(root: pathlib.Path) -> str:
    """Human-readable listing of the notes folder, used as the 'input' in messages."""
    if not root.exists():
        return f"{root} (does not exist)"
    lines = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        d = pathlib.Path(dirpath)
        for name in sorted(filenames + [n for n in dirnames if (d / n).is_symlink()]):
            p = d / name
            rel = p.relative_to(root).as_posix()
            if p.is_symlink():
                lines.append(f"{rel} -> {os.readlink(p)} (symlink)")
            else:
                try:
                    size = p.stat().st_size
                except OSError:
                    size = "?"
                lines.append(f"{rel} ({size} bytes)")
    return "notes folder: [" + ", ".join(lines) + "]"


def expect(actual, expected, what: str, inp="") -> None:
    if isinstance(inp, pathlib.Path):
        inp = describe(inp)
    assert actual == expected, (
        f"{what}\n  input:    {inp}\n  expected: {expected!r}\n  actual:   {actual!r}"
    )


def check(cond: bool, what: str, inp="", expected="", actual="") -> None:
    if isinstance(inp, pathlib.Path):
        inp = describe(inp)
    assert cond, f"{what}\n  input:    {inp}\n  expected: {expected}\n  actual:   {actual!r}"


LISTS = ("new", "changed", "deleted", "orphaned", "edited", "missing")


def summary(result) -> dict:
    """All lists of a ScanResult as plain dict (errors as their paths)."""
    d = {name: tuple(getattr(result, name)) for name in LISTS}
    d["errors"] = tuple(e.path for e in result.errors)
    d["stale"] = result.stale
    return d


def snapshot(root: pathlib.Path) -> dict:
    """Map of every entry under root (not following symlinks) to its content."""
    snap = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        d = pathlib.Path(dirpath)
        for name in dirnames:
            p = d / name
            rel = p.relative_to(root).as_posix()
            snap[rel] = ("link", os.readlink(p)) if p.is_symlink() else ("dir",)
        for name in filenames:
            p = d / name
            rel = p.relative_to(root).as_posix()
            if p.is_symlink():
                snap[rel] = ("link", os.readlink(p))
            else:
                st = p.lstat()
                try:
                    data = p.read_bytes()
                except PermissionError:
                    data = None
                snap[rel] = ("file", data, st.st_mtime_ns, st.st_mode)
    return snap


def diff_snapshots(before: dict, after: dict) -> str:
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    modified = sorted(k for k in set(before) & set(after) if before[k] != after[k])
    return f"added={added} removed={removed} modified={modified}"


def write_manifest(root: pathlib.Path, files: dict, version=1) -> pathlib.Path:
    """Write <root>/.archivist/manifest.json by hand in the documented format.

    files: {path: (kind, hash, [sources])}
    """
    doc = {
        "version": version,
        "files": {
            p: {"kind": k, "hash": h, "sources": list(src)} for p, (k, h, src) in files.items()
        },
    }
    m = root / ".archivist" / "manifest.json"
    m.parent.mkdir(parents=True, exist_ok=True)
    m.write_text(json.dumps(doc), encoding="utf-8")
    return m


def generated_md(kind: str = "companion", body: str = "body") -> str:
    return (
        "---\n"
        f"archivist: {kind}\n"
        "generated: 2026-12-08T11:00:00Z\n"
        "---\n"
        "<!-- App-owned file. You may correct it; your corrections are kept, but the app may rewrite other parts. -->\n"
        "\n"
        f"# {body}\n"
    )


def can_symlink(tmp: pathlib.Path) -> bool:
    try:
        target = tmp / "_symlink_probe_target"
        target.write_text("x")
        link = tmp / "_symlink_probe_link"
        os.symlink(target, link)
        link.unlink()
        target.unlink()
        return True
    except (OSError, NotImplementedError, AttributeError):
        return False


def is_root() -> bool:
    return hasattr(os, "geteuid") and os.geteuid() == 0


IS_POSIX = os.name == "posix"
IS_LINUX = sys.platform.startswith("linux")

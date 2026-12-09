"""Shared helpers for the black-box tests of `archivist.writers` (Phase 1 API).

Brief: SPEC.md D7-D9, D14, D19-D25, D30, D58, D60, D68, D95-D103; PROGRESS.md S-7..S-11;
docs/contracts/{common,generated,scan,types,writers}.md ("Phase 1 public API").

Only public names are used: archivist.writers, archivist.facts, archivist.scan,
archivist.types, archivist.generated (render_generated builds the expected header).
Every failure prints the input, the expected value and the actual value.
"""

from __future__ import annotations

import difflib
import hashlib
import importlib
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

MODEL = "writer-test-model"
T0 = datetime(2026, 12, 8, 11, 0, 0)
T1 = datetime(2027, 1, 2, 3, 4, 5)
T2 = datetime(2027, 2, 3, 4, 5, 6)
DASH = "\u2014"  # em dash used in Mention lines (D96)
SEP = "\u203a"  # › used in citation displays (D97)
ALIASES_COMMENT = "<!-- You may edit this file to correct aliases. -->"


# --------------------------------------------------------------------------- reporting
def fail(what: str, inp: Any, expected: Any, actual: Any) -> None:
    pytest.fail(
        f"{what}\n  input:    {inp!r}\n  expected: {expected!r}\n  actual:   {actual!r}",
        pytrace=False,
    )


def check(what: str, inp: Any, expected: Any, actual: Any) -> None:
    if expected != actual:
        fail(what, inp, expected, actual)


def check_true(what: str, inp: Any, cond: bool, expected_desc: str, actual: Any) -> None:
    if not cond:
        fail(what, inp, expected_desc, actual)


def check_text(what: str, inp: Any, expected: str, actual: Any) -> None:
    if expected != actual:
        diff = (
            "\n".join(
                difflib.unified_diff(
                    expected.splitlines(), str(actual).splitlines(), "expected", "actual", lineterm=""
                )
            )
            if isinstance(actual, str)
            else "(actual is not a str)"
        )
        pytest.fail(
            f"{what}\n  input:    {inp!r}\n  expected:\n{expected}\n  actual:\n{actual}\n  diff:\n{diff}",
            pytrace=False,
        )


# --------------------------------------------------------------------------- modules
def mod(name: str):
    try:
        return importlib.import_module(name)
    except ImportError as exc:  # pragma: no cover - reported as a test failure
        fail("import the module under test", f"import {name}", "module importable", f"{type(exc).__name__}: {exc}")


def W():
    return mod("archivist.writers")


def F():
    return mod("archivist.facts")


def T():
    return mod("archivist.types")


def S():
    return mod("archivist.scan")


def G():
    return mod("archivist.generated")


# --------------------------------------------------------------------------- files
def sha_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def put_file(root: Path, rel: str, data: str | bytes, mtime: int | None = None) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        data = data.encode("utf-8")
    p.write_bytes(data)
    if mtime is not None:
        os.utime(p, (mtime, mtime))
    return p


def snapshot_bytes(root: Path) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.is_symlink():
            out[p.relative_to(root).as_posix()] = p.read_bytes()
    return out


def read(root: Path, rel: str) -> str:
    p = root / rel
    if not p.is_file():
        fail("generated file must exist", rel, "a file on disk", sorted(snapshot_bytes(root)))
    return p.read_bytes().decode("utf-8")


def split_generated(text: str) -> tuple[dict, list[str]]:
    """Return (frontmatter dict, lines after the closing ---)."""
    import yaml

    lines = text.split("\n")
    if not lines or lines[0] != "---":
        fail("generated file starts with frontmatter", text[:200], "first line '---'", lines[:1])
    try:
        end = lines.index("---", 1)
    except ValueError:
        fail("frontmatter closed by ---", text[:300], "a closing '---' line", "none")
    header = yaml.safe_load("\n".join(lines[1:end])) or {}
    return header, lines[end + 1 :]


def body_of(text: str) -> str:
    """Body after the '# Title' line and the blank line following it."""
    _, rest = split_generated(text)
    for i, line in enumerate(rest):
        if line.startswith("# "):
            body = "\n".join(rest[i + 1 :])
            return body.lstrip("\n")
    fail("generated file has a '# title' line", text, "a '# ' line", rest)
    return ""


def section_lines(text: str, heading: str) -> list[str]:
    """Non-blank lines under `heading` up to the next '## ' heading."""
    lines = text.split("\n")
    if heading not in lines:
        fail(f"section {heading!r} present", text, heading, lines)
    i = lines.index(heading) + 1
    out = []
    while i < len(lines) and not lines[i].startswith("## "):
        if lines[i].strip():
            out.append(lines[i])
        i += 1
    return out


WIKILINK = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]*))?\]\]")


def wikilinks(text: str) -> list[tuple[str, str | None]]:
    return [(m.group(1), m.group(2)) for m in WIKILINK.finditer(text)]


def expected_file(*, kind: str, title: str, body: str, model: str, now: datetime, **kw) -> str:
    return G().render_generated(kind=kind, title=title, body=body, model=model, generated=now, **kw)


# --------------------------------------------------------------------------- typed inputs
def loc(heading: str | None = None, page: int | None = None, timestamp: str | None = None):
    return T().Location(heading=heading, page=page, timestamp=timestamp)


def fact(entity: str, file: str, date: str, text: str = "", *, kind: str | None = None,
         heading: str | None = None, page: int | None = None, timestamp: str | None = None,
         position: int = 0, quote: str | None = None):
    t = T()
    if kind is None:
        kind = "fact" if text else "mention"
    return t.Fact(
        entity=entity,
        kind=kind,
        text=text,
        quote=quote if quote is not None else (text or entity),
        source=t.Citation(file=file, location=loc(heading, page, timestamp)),
        date=date,
        position=position,
    )


def ent(name: str, type_: str = "person", aliases: tuple[str, ...] = ()):
    return T().Entity(name=name, type=type_, aliases=tuple(sorted(aliases)))


def result(file: str, entities=(), facts=()):
    return T().ExtractionResult(file=file, entities=tuple(entities), facts=tuple(facts))


# --------------------------------------------------------------------------- sync driver
@dataclass
class Run:
    snap: Any
    plan: Any
    report: Any
    before: dict[str, bytes]
    after: dict[str, bytes]
    manifest_before: set[str]
    manifest_after: set[str]
    inputs: dict = field(default_factory=dict)


class Vault:
    """A notes folder under tmp_path plus a fact store outside it."""

    def __init__(self, tmp_path: Path, name: str = "vault"):
        self.root = tmp_path / name
        self.root.mkdir(parents=True, exist_ok=True)
        self.store_path = tmp_path / "appdata" / name / "facts.json"

    def put(self, rel: str, data: str | bytes, mtime: int | None = None) -> Path:
        return put_file(self.root, rel, data, mtime)

    def read(self, rel: str) -> str:
        return read(self.root, rel)

    def exists(self, rel: str) -> bool:
        return (self.root / rel).exists()

    def manifest(self):
        return S().Manifest.load(self.root)

    def manifest_paths(self) -> set[str]:
        return {e.path for e in self.manifest().entries()}

    def entry(self, rel: str):
        return self.manifest().get(rel)

    def converter_companion(self, source: str, body: str, model: str = "PyMuPDF 1.0") -> str:
        """Write a converter companion through the shared helper, as a converter would."""
        m = self.manifest()
        h = sha_bytes((self.root / source).read_bytes())
        path = G().write_generated(
            self.root, m, path=source + ".md", kind="companion", title=source.rsplit("/", 1)[-1],
            body=body, model=model, sources=(source,), source_hash=h, generated=T0,
        )
        m.save()
        return path

    def sync(self, *, put=(), drop=(), statuses=None, summaries=(), now=T1, model=MODEL,
             include_hidden: bool = False, save: bool = True) -> Run:
        w, f, s = W(), F(), S()
        manifest = s.Manifest.load(self.root)
        store = f.FactStore.load(self.store_path)
        for r in put:
            store.put(r)
        for d in drop:
            store.drop(d)
        before = snapshot_bytes(self.root)
        mb = {e.path for e in manifest.entries()}
        snap = w.snapshot(self.root, manifest, include_hidden=include_hidden)
        after_snap = snapshot_bytes(self.root)
        if after_snap != before:
            changed = sorted(set(before) ^ set(after_snap) | {k for k in before if before.get(k) != after_snap.get(k)})
            fail("writers.snapshot must only read", str(self.root), "no file changed", changed)
        p = w.plan(snap, store.results(), model=model, state=store.writer_state,
                   statuses=statuses or {}, summaries=list(summaries))
        report = w.write(self.root, manifest, p, store=store, now=now)
        if save:
            manifest.save()
            store.save()
        after = snapshot_bytes(self.root)
        ma = {e.path for e in manifest.entries()}
        return Run(snap, p, report, before, after, mb, ma,
                   inputs={"put": [r.file for r in put], "drop": list(drop), "now": now})


def assert_only_manifest_files_changed(run: Run, *, extra_allowed: set[str] = frozenset()) -> None:
    """Safety (D8, D15): every non-manifest file byte-identical; changes only to manifest-listed files."""
    owned = run.manifest_before | run.manifest_after | {".archivist/manifest.json"} | set(extra_allowed)
    changed = {k for k in run.before if run.after.get(k) != run.before[k]}
    added = set(run.after) - set(run.before)
    bad_changed = sorted(p for p in changed if p not in owned)
    bad_added = sorted(p for p in added if p not in owned)
    if bad_changed or bad_added:
        fail(
            "only manifest-listed files may change (D8, D15)",
            run.inputs,
            "changed/added/removed paths all in the manifest (before or after)",
            {"changed or removed non-manifest": bad_changed, "added non-manifest": bad_added},
        )
    # files that are user files before must stay byte-identical
    for path, data in run.before.items():
        if path not in owned and run.after.get(path) != data:
            fail("user file byte-identical after writing", path, data[:200], (run.after.get(path) or b"<deleted>")[:200])


def nat_key(s: str):
    return [int(t) if t.isdigit() else t.casefold() for t in re.split(r"(\d+)", s)]

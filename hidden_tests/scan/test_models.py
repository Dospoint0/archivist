"""Typed objects: ManifestEntry, ScanError, ScanResult (strict, frozen, extra forbidden)."""

from __future__ import annotations

import pydantic
import pytest

from scan_helpers import check, expect

H = "sha256:" + "0" * 64


def _entry_kwargs():
    return dict(path="a.pdf.md", kind="companion", hash=H, sources=("a.pdf",))


def _result_kwargs(S):
    return dict(new=("a.md",), changed=(), deleted=(), orphaned=(), edited=(), missing=(),
                errors=(S.ScanError(path="x.md", message="Permission denied"),), stale=True)


def _raises_validation(fn, what, inp):
    try:
        out = fn()
    except pydantic.ValidationError:
        return
    raise AssertionError(f"{what}\n  input:    {inp}\n  expected: pydantic.ValidationError\n  actual:   {out!r}")


# --------------------------------------------------------------------------- valid construction


def test_manifest_entry_valid(S):
    e = S.ManifestEntry(**_entry_kwargs())
    expect((e.path, e.kind, e.hash, e.sources), ("a.pdf.md", "companion", H, ("a.pdf",)), "fields", _entry_kwargs())


def test_manifest_entry_sources_default_empty(S):
    e = S.ManifestEntry(path="_E.md", kind="entity", hash=H)
    expect(e.sources, (), "sources defaults to ()", "ManifestEntry without sources")


@pytest.mark.parametrize("kind", ["companion", "entity", "folder_summary", "aliases"])
def test_manifest_entry_all_kinds(S, kind):
    expect(S.ManifestEntry(path="x.md", kind=kind, hash=H).kind, kind, "kind accepted", kind)


def test_scan_result_valid(S):
    kw = _result_kwargs(S)
    r = S.ScanResult(**kw)
    expect(r.errors[0].path, "x.md", "nested ScanError path", kw)
    expect(r.stale, True, "stale", kw)


def test_equal_objects_compare_equal(S):
    expect(S.ManifestEntry(**_entry_kwargs()), S.ManifestEntry(**_entry_kwargs()), "value equality", _entry_kwargs())


# --------------------------------------------------------------------------- missing / extra / wrong type


@pytest.mark.parametrize("field", ["path", "kind", "hash"])
def test_manifest_entry_missing_field(S, field):
    kw = _entry_kwargs()
    del kw[field]
    _raises_validation(lambda: S.ManifestEntry(**kw), f"ManifestEntry without {field!r}", kw)


def test_manifest_entry_extra_field(S):
    kw = _entry_kwargs() | {"model": "x"}
    _raises_validation(lambda: S.ManifestEntry(**kw), "ManifestEntry with extra field", kw)


@pytest.mark.parametrize(
    "field,value",
    [("path", 1), ("path", None), ("kind", "summary"), ("kind", "Companion"), ("hash", 123),
     ("sources", "a.pdf"), ("sources", (1, 2))],
)
def test_manifest_entry_wrong_type(S, field, value):
    kw = _entry_kwargs() | {field: value}
    _raises_validation(lambda: S.ManifestEntry(**kw), f"ManifestEntry with bad {field}", kw)


@pytest.mark.parametrize("field", ["path", "message"])
def test_scan_error_missing_field(S, field):
    kw = {"path": "x.md", "message": "m"}
    del kw[field]
    _raises_validation(lambda: S.ScanError(**kw), f"ScanError without {field!r}", kw)


def test_scan_error_extra_and_wrong_type(S):
    _raises_validation(lambda: S.ScanError(path="x", message="m", code=13), "ScanError extra field", "code=13")
    _raises_validation(lambda: S.ScanError(path=1, message="m"), "ScanError path int", "path=1")
    _raises_validation(lambda: S.ScanError(path="x", message=None), "ScanError message None", "message=None")


@pytest.mark.parametrize("field", ["new", "changed", "deleted", "orphaned", "edited", "missing", "errors", "stale"])
def test_scan_result_missing_field(S, field):
    kw = _result_kwargs(S)
    del kw[field]
    _raises_validation(lambda: S.ScanResult(**kw), f"ScanResult without {field!r}", list(kw))


def test_scan_result_extra_field(S):
    kw = _result_kwargs(S) | {"unchanged": ()}
    _raises_validation(lambda: S.ScanResult(**kw), "ScanResult extra field", list(kw))


@pytest.mark.parametrize(
    "field,value",
    [("stale", "yes"), ("stale", 1), ("new", "a.md"), ("new", (1,)), ("errors", ("oops",)), ("deleted", None)],
)
def test_scan_result_wrong_type(S, field, value):
    kw = _result_kwargs(S) | {field: value}
    _raises_validation(lambda: S.ScanResult(**kw), f"ScanResult bad {field}", {field: value})


# --------------------------------------------------------------------------- immutability


def test_manifest_entry_frozen(S):
    e = S.ManifestEntry(**_entry_kwargs())
    _raises_validation(lambda: setattr(e, "hash", "sha256:" + "f" * 64), "assigning to a frozen ManifestEntry",
                       "e.hash = ...")
    expect(e.hash, H, "hash unchanged after failed assignment", _entry_kwargs())
    check(isinstance(e.sources, tuple), "sources is a tuple (immutable)", _entry_kwargs(), "tuple", type(e.sources))


def test_scan_result_frozen(S):
    r = S.ScanResult(**_result_kwargs(S))
    _raises_validation(lambda: setattr(r, "stale", False), "assigning to a frozen ScanResult", "r.stale = False")
    _raises_validation(lambda: setattr(r.errors[0], "path", "y"), "assigning to a frozen ScanError", "e.path = 'y'")
    for name in ("new", "changed", "deleted", "orphaned", "edited", "missing", "errors"):
        check(isinstance(getattr(r, name), tuple), f"ScanResult.{name} is a tuple", name, "tuple",
              type(getattr(r, name)))


def test_scan_returns_typed_result(S, notes, state):
    from scan_helpers import write

    write(notes, "a.md", "a")
    r = S.scan(notes, state_path=state)
    check(isinstance(r, S.ScanResult), "scan returns a ScanResult", notes, "ScanResult", type(r))
    for name in ("new", "changed", "deleted", "orphaned", "edited", "missing", "errors"):
        check(isinstance(getattr(r, name), tuple), f"scan result {name} is a tuple", notes, "tuple",
              type(getattr(r, name)))
    check(isinstance(r.stale, bool), "stale is a bool", notes, "bool", type(r.stale))

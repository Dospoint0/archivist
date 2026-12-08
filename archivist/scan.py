"""Scan and manifest (docs/contracts/scan.md).

Thin wrapper over the Rust core `archivist._core` (D32, D45): the core walks,
filters, hashes and reads/writes the manifest and state files; this module
provides the typed objects (D47, D51) and the default state path (D53).
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import unicodedata
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import Literal

import platformdirs
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from archivist import _core
from archivist.errors import ArchivistError, ManifestError, StateError

__all__ = [
    "Manifest",
    "ManifestEntry",
    "ManifestKind",
    "ScanError",
    "ScanResult",
    "commit_state",
    "default_state_path",
    "hash_file",
    "scan",
]

ManifestKind = Literal["companion", "entity", "folder_summary", "aliases"]

_MODEL_CONFIG = ConfigDict(strict=True, frozen=True, extra="forbid")


def _check_relative(path: str, *, allow_root: bool) -> str:
    """NFC-normalise a vault-relative `/` path and reject malformed ones (P-3)."""
    path = unicodedata.normalize("NFC", path)
    if path == "":
        if allow_root:
            return path
        raise ValueError("path must not be empty")
    if "\0" in path:
        raise ValueError(f"path contains a NUL byte: {path!r}")
    if path.startswith("/") or any(p in ("", ".", "..") for p in path.split("/")):
        raise ValueError(f"not a normalised vault-relative path: {path!r}")
    return path


class ManifestEntry(BaseModel):
    model_config = _MODEL_CONFIG

    path: str
    kind: ManifestKind
    hash: str
    sources: tuple[str, ...] = ()

    @field_validator("path")
    @classmethod
    def _valid_path(cls, value: str) -> str:
        return _check_relative(value, allow_root=False)

    @field_validator("sources")
    @classmethod
    def _valid_sources(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_check_relative(s, allow_root=True) for s in value)


class ScanError(BaseModel):
    model_config = _MODEL_CONFIG

    path: str
    message: str


class ScanResult(BaseModel):
    model_config = _MODEL_CONFIG

    new: tuple[str, ...]
    changed: tuple[str, ...]
    deleted: tuple[str, ...]
    orphaned: tuple[str, ...]
    edited: tuple[str, ...]
    missing: tuple[str, ...]
    errors: tuple[ScanError, ...]
    stale: bool


@contextmanager
def _core_errors() -> Iterator[None]:
    """Map the Rust core's exceptions to archivist.errors (P-16)."""
    try:
        yield
    except _core.RootError as exc:
        raise ArchivistError(str(exc)) from None
    except _core.ManifestFormatError as exc:
        raise ManifestError(str(exc)) from None
    except _core.StateFormatError as exc:
        raise StateError(str(exc)) from None


def _root(root: str | os.PathLike) -> pathlib.Path:
    """The notes root as an absolute path; must be an existing folder."""
    path = pathlib.Path(os.fsdecode(os.fspath(root)))
    if not path.is_dir():
        raise ArchivistError(f"notes folder does not exist or is not a folder: {path}")
    return path.absolute()


def hash_file(path: str | os.PathLike) -> str:
    """`sha256:<hex>` of the file's raw bytes. Reads only; raises OSError."""
    name = os.fsdecode(os.fspath(path))
    try:
        return _core.hash_file(name)
    except OSError as exc:
        raise type(exc)(exc.errno, exc.strerror, name) from None


def default_state_path(root: str | os.PathLike) -> pathlib.Path:
    """`<user data dir>/vaults/<sha256 of resolved root>/state.json` (D22, D53)."""
    resolved = _root(root).resolve()
    # P-32: SHA-256 of str(resolved root) as UTF-8 (surrogateescape keeps
    # undecodable POSIX names hashable; identical for every valid name).
    digest = hashlib.sha256(
        str(resolved).encode("utf-8", "surrogateescape")
    ).hexdigest()
    base = pathlib.Path(platformdirs.user_data_dir("archivist"))
    return base / "vaults" / digest / "state.json"


def _state_path(
    root: pathlib.Path, state_path: str | os.PathLike | None
) -> pathlib.Path:
    if state_path is None:
        return default_state_path(root)
    return pathlib.Path(os.fsdecode(os.fspath(state_path))).absolute()


def scan(
    root: str | os.PathLike,
    *,
    state_path: str | os.PathLike | None = None,
    include_hidden: bool = False,
) -> ScanResult:
    """Compare the notes folder with the state record and manifest. Writes nothing."""
    root_path = _root(root)
    state = _state_path(root_path, state_path)
    with _core_errors():
        new, changed, deleted, orphaned, edited, missing, errors, stale = _core.scan(
            str(root_path), str(state), bool(include_hidden)
        )
    return ScanResult(
        new=tuple(new),
        changed=tuple(changed),
        deleted=tuple(deleted),
        orphaned=tuple(orphaned),
        edited=tuple(edited),
        missing=tuple(missing),
        errors=tuple(ScanError(path=p, message=m) for p, m in errors),
        stale=stale,
    )


def _commit_path(path: str) -> str:
    """NFC form of a path given to commit_state; malformed ones raise (P-28)."""
    if not isinstance(path, str):
        raise TypeError(f"path must be a string, got {type(path).__name__}")
    path = unicodedata.normalize("NFC", path)
    parts = path.split("/")
    if (
        path == ""
        or "\\" in path
        or "\0" in path
        or path.startswith("/")
        or pathlib.PureWindowsPath(path).drive
        or any(p in ("", ".", "..") for p in parts)
    ):
        raise ArchivistError(f"malformed vault-relative path: {path!r}")
    return path


def commit_state(
    root: str | os.PathLike,
    paths: Iterable[str] | Mapping[str, str],
    *,
    state_path: str | os.PathLike | None = None,
    include_hidden: bool = False,
) -> None:
    """Record size, mtime and hash of the given sources; drop non-sources.

    With a mapping `{path: hash}`, a path whose current content hash differs
    from the given hash keeps its old record (P-27).
    """
    if isinstance(paths, (str, bytes)):
        raise TypeError("paths must be an iterable of path strings, not a string")
    root_path = _root(root)
    expected: dict[str, str | None] = {}
    if isinstance(paths, Mapping):
        for path, hash_ in paths.items():
            if not isinstance(hash_, str):
                raise TypeError(f"hash for {path!r} must be a string")
            expected[_commit_path(path)] = hash_
    else:
        for path in paths:
            expected[_commit_path(path)] = None
    state = _state_path(root_path, state_path)
    with _core_errors():
        _core.commit_state(
            str(root_path), sorted(expected.items()), str(state), bool(include_hidden)
        )


class Manifest:
    """The app's record of every file it generated (D15, D55)."""

    def __init__(
        self, root: str | os.PathLike, entries: Iterable[ManifestEntry] = ()
    ) -> None:
        self._root = _root(root)
        self._entries: dict[str, ManifestEntry] = {}
        for entry in entries:
            self.record(entry)

    @property
    def root(self) -> pathlib.Path:
        return self._root

    @property
    def path(self) -> pathlib.Path:
        """Location of the manifest file."""
        return self._root / ".archivist" / "manifest.json"

    @classmethod
    def load(cls, root: str | os.PathLike) -> Manifest:
        """Read `<root>/.archivist/manifest.json`; a missing file is empty."""
        root_path = _root(root)
        with _core_errors():
            rows = _core.load_manifest(str(root_path))
        entries = []
        for path, kind, hash_, sources in rows:
            try:
                entries.append(
                    ManifestEntry(path=path, kind=kind, hash=hash_, sources=tuple(sources))
                )
            except ValidationError as exc:
                raise ManifestError(
                    f"invalid manifest entry {path!r} in {root_path}: {exc}"
                ) from None
        return cls(root_path, entries)

    def get(self, path: str) -> ManifestEntry | None:
        return self._entries.get(unicodedata.normalize("NFC", path))

    def record(self, entry: ManifestEntry) -> None:
        """Insert or replace the entry with the same path."""
        if not isinstance(entry, ManifestEntry):
            raise TypeError(f"expected ManifestEntry, got {type(entry).__name__}")
        self._entries[entry.path] = entry

    def remove(self, path: str) -> None:
        """Remove the entry for `path`; no error if absent."""
        self._entries.pop(unicodedata.normalize("NFC", path), None)

    def entries(self) -> tuple[ManifestEntry, ...]:
        """All entries, sorted by path."""
        return tuple(self._entries[p] for p in sorted(self._entries))

    def save(self) -> None:
        """Atomically write the manifest; creates `<root>/.archivist/` if needed."""
        rows = [(e.path, e.kind, e.hash, list(e.sources)) for e in self.entries()]
        with _core_errors():
            _core.save_manifest(str(_root(self._root)), rows)

    def __len__(self) -> int:
        return len(self._entries)

    def __repr__(self) -> str:
        return f"Manifest(root={str(self._root)!r}, entries={len(self._entries)})"

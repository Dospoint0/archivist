"""Scan and manifest (docs/contracts/scan.md).

Thin wrapper over the Rust core `archivist._core` (D32, D45): the core walks,
filters, hashes and reads/writes the manifest and state files; this module
provides the typed objects (D47, D51) and the default state path (D53).
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import Annotated, Literal

import platformdirs
from pydantic import (
    BaseModel,
    ConfigDict,
    StringConstraints,
    ValidationError,
    field_validator,
)

from archivist import _core
from archivist.errors import ArchivistError, ManifestError, StateError

__all__ = [
    "CorrectionRemoval",
    "CorrectionReplacement",
    "CorrectionState",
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


_Sha256 = Annotated[str, StringConstraints(pattern=r"\Asha256:[0-9a-f]{64}\z")]


class CorrectionRemoval(BaseModel):
    """Stable structural suppression, optionally scoped to an extraction source."""

    model_config = _MODEL_CONFIG

    section: str
    key: str
    source: str | None = None
    entity: str | None = None
    entity_type: str | None = None
    alias: str | None = None
    quote: str | None = None

    @field_validator("source")
    @classmethod
    def _valid_source(cls, value: str | None) -> str | None:
        if value is None:
            return None
        # A source key, never opened: same rules as ManifestEntry.sources, so a POSIX
        # source literally named `a\\b.md` or `C:x.md` can still carry a correction.
        return _check_relative(value, allow_root=False)


class CorrectionReplacement(BaseModel):
    """User-authored section text bound to the source fingerprint at acceptance."""

    model_config = _MODEL_CONFIG

    section: str
    text: str
    source_fingerprint: _Sha256 | None = None


class CorrectionState(BaseModel):
    """Trusted writer baseline and accepted D58 corrections for an owned file."""

    model_config = _MODEL_CONFIG

    baseline_body: str
    source_fingerprint: _Sha256 | None = None
    last_accepted_hash: _Sha256 | None = None
    user_managed_aliases: bool = False
    removals: tuple[CorrectionRemoval, ...] = ()
    replacements: tuple[CorrectionReplacement, ...] = ()
    identity: str | None = None
    title: str | None = None
    header: tuple[tuple[str, str | tuple[str, ...]], ...] = ()
    mention_rules: tuple[tuple[str, CorrectionRemoval], ...] = ()
    alias_rules: tuple[CorrectionRemoval, ...] = ()
    companion_entities: bool = False
    alias_rows: tuple[tuple[str, tuple[str, ...]], ...] | None = None


class ManifestEntry(BaseModel):
    model_config = _MODEL_CONFIG

    path: str
    kind: ManifestKind
    hash: str
    sources: tuple[str, ...] = ()
    correction: CorrectionState | None = None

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


def _require_manifest_core() -> None:
    if getattr(_core, "_manifest_has_corrections", 0) != 2:
        raise ArchivistError(
            "The native archivist._core extension is out of date; "
            "rebuild it from the same checkout as archivist.scan."
        )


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
    _require_manifest_core()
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


def _commit_path(path: str, literal: Callable[[str], bool]) -> str:
    """NFC form of a path given to commit_state; malformed ones raise (P-28).

    In: the requested path and a check for literal POSIX source names.
    Out: the NFC path. Errors: ArchivistError for a malformed path.
    Why: `a\\b.md` or `C:x.md` usually means a Windows-style mistake, but on POSIX it
    can be the real name of a source; accept it only when `literal` confirms that.
    """
    if not isinstance(path, str):
        raise TypeError(f"path must be a string, got {type(path).__name__}")
    path = unicodedata.normalize("NFC", path)
    parts = path.split("/")
    if (
        path == ""
        or "\0" in path
        or path.startswith("/")
        or any(p in ("", ".", "..") for p in parts)
        or (("\\" in path or pathlib.PureWindowsPath(path).drive) and not literal(path))
    ):
        raise ArchivistError(f"malformed vault-relative path: {path!r}")
    return path


def _literal_posix_source(root: pathlib.Path, state: pathlib.Path) -> Callable[[str], bool]:
    """Check for POSIX names that only look like Windows paths.

    In: the notes root and the source-state file.
    Out: a predicate, true on POSIX when the path exists under root (without following
    a final symlink) or already has a state record (a deleted source being dropped).
    Why: such names must commit end to end; the Rust core still decides what is a source.
    """
    recorded: set[str] | None = None

    def check(path: str) -> bool:
        nonlocal recorded
        if os.name != "posix":
            return False
        if os.path.lexists(root.joinpath(*path.split("/"))):
            return True
        if recorded is None:
            try:
                files = json.loads(state.read_bytes()).get("files", {})
                recorded = set(files) if isinstance(files, dict) else set()
            except (OSError, ValueError, AttributeError):
                recorded = set()  # the core reports a corrupt state itself
        return path in recorded

    return check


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
    state = _state_path(root_path, state_path)
    literal = _literal_posix_source(root_path, state)
    expected: dict[str, str | None] = {}
    if isinstance(paths, Mapping):
        for path, hash_ in paths.items():
            if not isinstance(hash_, str):
                raise TypeError(f"hash for {path!r} must be a string")
            expected[_commit_path(path, literal)] = hash_
    else:
        for path in paths:
            expected[_commit_path(path, literal)] = None
    _require_manifest_core()
    with _core_errors():
        _core.commit_state(
            str(root_path), sorted(expected.items()), str(state), bool(include_hidden)
        )


class Manifest:
    """The app's record of every file it generated (D15, D55).

    Alongside each entry it keeps an internal stat cache (size, mtime_ns) of
    the generated file, valid when its content hash equals the entry hash, so
    `scan` can skip re-hashing unchanged generated files (P-47).
    """

    def __init__(
        self, root: str | os.PathLike, entries: Iterable[ManifestEntry] = ()
    ) -> None:
        self._root = _root(root)
        self._entries: dict[str, ManifestEntry] = {}
        self._stats: dict[str, tuple[int, int]] = {}
        self._retired: dict[str, CorrectionState] = {}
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
        _require_manifest_core()
        with _core_errors():
            rows, retired = _core.load_manifest(str(root_path))
        manifest = cls(root_path)
        for path, kind, hash_, sources, size, mtime_ns, correction_json in rows:
            try:
                correction = (
                    CorrectionState.model_validate_json(correction_json)
                    if correction_json is not None
                    else None
                )
                entry = ManifestEntry(
                    path=path,
                    kind=kind,
                    hash=hash_,
                    sources=tuple(sources),
                    correction=correction,
                )
            except ValidationError as exc:
                raise ManifestError(
                    f"invalid manifest entry {path!r} in {root_path}: {exc}"
                ) from None
            manifest._entries[entry.path] = entry
            if size is not None and mtime_ns is not None:
                manifest._stats[entry.path] = (size, mtime_ns)
        for identity, correction_json in retired:
            try:
                manifest._retired[identity] = CorrectionState.model_validate_json(
                    correction_json
                )
            except ValidationError as exc:
                raise ManifestError(
                    f"invalid retired correction {identity!r} in {root_path}: {exc}"
                ) from None
        return manifest

    def get(self, path: str) -> ManifestEntry | None:
        return self._entries.get(unicodedata.normalize("NFC", path))

    def record(self, entry: ManifestEntry) -> None:
        """Insert or replace the entry with the same path.

        If the file exists and its hash equals `entry.hash`, its current size
        and mtime are cached for the next scan (P-47).
        """
        if not isinstance(entry, ManifestEntry):
            raise TypeError(f"expected ManifestEntry, got {type(entry).__name__}")
        with _core_errors():
            stat = _core.generated_stat(str(self._root), entry.path, entry.hash)
        self._entries[entry.path] = entry
        if stat is None:
            self._stats.pop(entry.path, None)
        else:
            self._stats[entry.path] = stat

    def remove(self, path: str) -> None:
        """Remove the entry for `path`; no error if absent."""
        path = unicodedata.normalize("NFC", path)
        self._entries.pop(path, None)
        self._stats.pop(path, None)

    def entries(self) -> tuple[ManifestEntry, ...]:
        """All entries, sorted by path."""
        return tuple(self._entries[p] for p in sorted(self._entries))

    def retire_correction(self, identity: str, state: CorrectionState) -> None:
        """Remember a correction by logical identity, without owning a path."""
        if not isinstance(identity, str):
            raise TypeError("retired correction identity must be a string")
        if not identity:
            raise ValueError("retired correction identity must not be empty")
        if not isinstance(state, CorrectionState):
            raise TypeError(f"expected CorrectionState, got {type(state).__name__}")
        self._retired[identity] = state

    def retired_corrections(self) -> tuple[tuple[str, CorrectionState], ...]:
        """Return retired corrections in logical identity order."""
        return tuple(sorted(self._retired.items()))

    def forget_retired_correction(self, identity: str) -> None:
        """Forget the retired correction for an identity; no error if absent."""
        self._retired.pop(identity, None)

    def save(self) -> None:
        """Atomically write the manifest; creates `<root>/.archivist/` if needed.

        Raises ManifestError, writing nothing, if `.archivist` exists but is
        not a real folder (e.g. a symlink, P-45).
        """
        _require_manifest_core()
        rows = []
        for e in self.entries():
            size, mtime_ns = self._stats.get(e.path, (None, None))
            correction_json = (
                e.correction.model_dump_json(exclude_defaults=True)
                if e.correction is not None
                else None
            )
            rows.append(
                (e.path, e.kind, e.hash, list(e.sources), size, mtime_ns, correction_json)
            )
        retired = [
            (identity, state.model_dump_json(exclude_defaults=True))
            for identity, state in self.retired_corrections()
        ]
        with _core_errors():
            _core.save_manifest(str(_root(self._root)), rows, retired)

    def __len__(self) -> int:
        return len(self._entries)

    def __repr__(self) -> str:
        return f"Manifest(root={str(self._root)!r}, entries={len(self._entries)})"

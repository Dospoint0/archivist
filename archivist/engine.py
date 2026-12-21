"""In-process engine: status, sync and ask over one notes folder (D12, D26, P-97..P-99).

Everything heavy (models, the txtai index) comes from one injectable `Components`
object, built lazily, so importing this module or calling `status` loads nothing.
See docs/contracts/engine-cli.md, "Public API and test seams".
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import stat
import tempfile
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO, Protocol, runtime_checkable

import platformdirs
from pydantic import BaseModel, ConfigDict

from archivist import writers
from archivist.answer import AnswerModel, DraftAttempt, draft_attempt
from archivist.errors import ArchivistError, EditedFileError, IndexCompatibilityError
from archivist.extraction import ExtractionModel, ExtractionSource, SourceSpan, choose_date, extract_entities
from archivist.facts import FactStore, WriterState
from archivist.generated import render_generated, write_generated
from archivist.index import EmbeddingProfile, IndexDocument, IndexHit, _spans
from archivist.scan import Manifest, ScanResult, commit_state, hash_file, scan
from archivist.search import Ranker, search
from archivist.summarizer import SummaryItem, SummaryModel, summarize_entity, summarize_folder
from archivist.types import Answer, Citation, Claim, Entity, ExtractionResult
from archivist.verify import check_claim

__all__ = [
    "AskModels",
    "Components",
    "Engine",
    "IndexStore",
    "ModelSet",
    "NOT_FOUND_TEXT",
    "SyncIssue",
    "SyncReport",
    "VaultStatus",
    "default_components",
    "extractive_check",
    "read_settings",
    "write_settings",
]

_CONFIG = ConfigDict(strict=True, frozen=True, extra="forbid")

NOT_FOUND_TEXT = "Not found in your notes."

_TEXT = frozenset({".md", ".markdown", ".txt"})
_PDF = frozenset({".pdf"})
_IMAGE = frozenset({".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".gif"})
_AUDIO = frozenset({".mp3", ".m4a", ".wav", ".ogg", ".oga", ".opus", ".flac", ".aac"})
_SETTINGS_VERSION = 1
_RECORD_VERSION = 2


# --- typed results ---------------------------------------------------------------


class SyncIssue(BaseModel):
    model_config = _CONFIG

    path: str
    step: str  # scan | read | convert | extract | summarize | write | index
    message: str


class SyncReport(BaseModel):
    model_config = _CONFIG

    created: tuple[str, ...]
    updated: tuple[str, ...]
    deleted: tuple[str, ...]
    repaired: tuple[str, ...]
    errors: tuple[SyncIssue, ...]


class VaultStatus(BaseModel):
    model_config = _CONFIG

    scan: ScanResult
    underscore_names: tuple[str, ...]
    pending_aliases: tuple[str, ...]


# --- injectable components ---------------------------------------------------------


@dataclass(frozen=True)
class AskModels:
    """The resident ask group (D70, D76)."""

    embedding: EmbeddingProfile
    ranker: Ranker
    answer: AnswerModel | None
    support_check: Callable[[Claim, str], bool] | None = None  # D77-qualified group only
    select: Callable[[str, tuple[str, ...]], int] | None = None


@runtime_checkable
class ModelSet(Protocol):
    """All model access; each context manager is one D41 batch."""

    def model_id(self, role: str) -> str: ...
    def speech(self) -> AbstractContextManager[Any]: ...  # convert.audio.SpeechModel
    def vision(self) -> AbstractContextManager[Any]: ...  # convert.image.VisionModel
    def extraction(self) -> AbstractContextManager[ExtractionModel]: ...
    def summarizer(self) -> AbstractContextManager[SummaryModel]: ...
    def embedding(self) -> AbstractContextManager[EmbeddingProfile]: ...
    def ask(self) -> AbstractContextManager[AskModels]: ...
    def close(self) -> None: ...


@runtime_checkable
class IndexStore(Protocol):
    """The part of `archivist.index.VaultIndex` the engine uses."""

    def update(self, changed: Sequence[IndexDocument], deleted: Sequence[str]) -> None: ...
    def hybrid(self, question: str, *, limit: int) -> tuple[IndexHit, ...]: ...
    def neighbors(self, files: Sequence[str]) -> tuple[str, ...]: ...
    def chunks_for(self, files: Sequence[str]) -> tuple[IndexHit, ...]: ...
    def close(self) -> None: ...


def _open_txtai_index(data_dir: Path, profile: EmbeddingProfile) -> IndexStore:
    from archivist.index import open_index  # txtai itself is imported lazily by Index

    return open_index(data_dir, profile)


class IndexRebuilder(Protocol):
    def __call__(
        self, data_dir: Path, profile: EmbeddingProfile,
        documents: Sequence[IndexDocument], *, expected_marker: str | None,
    ) -> None: ...


def _txtai_marker(data_dir: Path) -> str | None:
    from archivist.index import published_index_marker

    return published_index_marker(data_dir)


def _rebuild_txtai_index(
    data_dir: Path, profile: EmbeddingProfile, documents: Sequence[IndexDocument],
    *, expected_marker: str | None,
) -> None:
    from archivist.index import rebuild_index

    rebuild_index(data_dir, profile, documents, expected_marker=expected_marker)


def _with_index_runtime(cache_dir: Path, call: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a txtai entry point so the index runtime starts with the app cache.

    In: the app-owned cache directory and the txtai-backed callable.
    Out: the same callable, first running `initialize_index_runtime(cache_dir)`.
    Why: otherwise the first vault's index folder becomes the process-wide torch cache;
    initialization stays lazy so `status` still loads nothing.
    """

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        from archivist.index import initialize_index_runtime

        initialize_index_runtime(cache_dir)
        return call(*args, **kwargs)

    return wrapped


@dataclass(frozen=True, kw_only=True)
class Components:
    """Every heavy dependency of the engine, in one injectable object."""

    models: ModelSet
    scan_dpi: int
    open_index: Callable[[Path, EmbeddingProfile], IndexStore] = field(
        default=_open_txtai_index
    )
    index_marker: Callable[[Path], str | None] | None = None
    rebuild_index: IndexRebuilder | None = None
    index_cache_dir: Path | None = None  # app-owned txtai/torch cache, set up before first index use

    def __post_init__(self) -> None:
        if self.open_index is _open_txtai_index:
            if self.index_marker is None:
                object.__setattr__(self, "index_marker", _txtai_marker)
            if self.rebuild_index is None:
                object.__setattr__(self, "rebuild_index", _rebuild_txtai_index)
            if self.index_cache_dir is not None:
                cache = self.index_cache_dir
                object.__setattr__(self, "open_index", _with_index_runtime(cache, self.open_index))
                if self.rebuild_index is _rebuild_txtai_index:
                    object.__setattr__(self, "rebuild_index", _with_index_runtime(cache, _rebuild_txtai_index))
        if isinstance(self.scan_dpi, bool) or not isinstance(self.scan_dpi, int) or self.scan_dpi < 1:
            raise ValueError(f"scan_dpi must be a positive int, got {self.scan_dpi!r}")


def default_components(data_dir: Path | None = None) -> Components:
    """Assemble verified local models on demand; never set up or download here."""
    from archivist.model_assembly import default_components as assemble

    return assemble(data_dir)


def _is_runtime_failure(exc: BaseException) -> bool:
    try:
        from archivist.runtime import ModelRuntimeError
    except ImportError:
        return False
    return isinstance(exc, ModelRuntimeError)


# --- settings (S-25) ------------------------------------------------------------------


def _settings_path(root: Path) -> Path:
    return root / ".archivist" / "settings.json"


def read_settings(root: str | os.PathLike) -> bool:
    """Stored include-hidden flag (default False); never follows links (P-97)."""
    root_path = _root(root)
    folder = root_path / ".archivist"
    try:
        info = os.lstat(folder)
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(info.st_mode):
        return False  # symlinked or odd .archivist: not ours to read
    path = folder / "settings.json"
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(info.st_mode):
        return False
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
        with os.fdopen(fd, "rb") as handle:
            data = json.loads(handle.read().decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise ArchivistError(f"cannot read {path}: {exc}") from exc
    if (
        not isinstance(data, dict)
        or data.get("version") != _SETTINGS_VERSION
        or not isinstance(data.get("include_hidden"), bool)
    ):
        raise ArchivistError(f"invalid settings file {path}")
    return data["include_hidden"]


def write_settings(root: str | os.PathLike, include_hidden: bool) -> None:
    """Store the include-hidden flag in <root>/.archivist/settings.json (S-25)."""
    if not isinstance(include_hidden, bool):
        raise TypeError("include_hidden must be a bool")
    root_path = _root(root)
    folder = root_path / ".archivist"
    try:
        info = os.lstat(folder)
    except FileNotFoundError:
        folder.mkdir()
        info = os.lstat(folder)
    if not stat.S_ISDIR(info.st_mode):
        raise ArchivistError(f"refusing to write settings: {folder} is not a real folder")
    path = folder / "settings.json"
    with contextlib.suppress(FileNotFoundError):
        if not stat.S_ISREG(os.lstat(path).st_mode):
            raise ArchivistError(f"refusing to write settings: {path} is not a regular file")
    data = json.dumps({"version": _SETTINGS_VERSION, "include_hidden": include_hidden}) + "\n"
    temp = folder / f".settings.json.{uuid.uuid4().hex}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(temp, flags, 0o644)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data.encode("utf-8"))
        os.replace(temp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            temp.unlink()
        raise


# --- helpers ----------------------------------------------------------------------------


def _root(root: str | os.PathLike) -> Path:
    path = Path(os.fsdecode(os.fspath(root))).absolute()
    try:
        path = path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ArchivistError(f"cannot resolve notes folder: {path}") from exc
    if not path.is_dir():
        raise ArchivistError(f"notes folder does not exist or is not a folder: {path}")
    return path


def _root_identity(root: Path) -> tuple[int, int]:
    try:
        info = root.stat(follow_symlinks=False)
        if stat.S_ISDIR(info.st_mode) and root.resolve(strict=True) == root:
            return info.st_dev, info.st_ino
    except (OSError, RuntimeError):
        pass
    raise ArchivistError(f"notes folder changed during sync: {root}")


def _check_root_identity(root: Path, expected: tuple[int, int]) -> None:
    if _root_identity(root) != expected:
        raise ArchivistError(f"notes folder changed during sync: {root}")


def _ext(path: str) -> str:
    name = path.rsplit("/", 1)[-1]
    dot = name.rfind(".")
    return name[dot:].lower() if dot > 0 else ""


def _parent(path: str) -> str:
    return path.rpartition("/")[0]


def _ancestors(folder: str) -> Iterator[str]:
    while True:
        yield folder
        if folder == "":
            return
        folder = _parent(folder)


def _depth(folder: str) -> int:
    return 0 if folder == "" else folder.count("/") + 1


def _sha(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _one_line(text: str) -> str:
    return " ".join(text.split())


def extractive_check(claim: Claim, chunk: str) -> bool:
    """D77-off fallback (S-30, S-34): claim text equals its quote, quote is in the raw chunk."""
    quote = claim.quote.strip()
    return bool(quote) and claim.text.strip() == quote and quote in chunk


def _frontmatter(text: str) -> Mapping[str, object]:
    lines = text.lstrip("\ufeff").split("\n")
    if not lines or lines[0].rstrip("\r").rstrip() != "---":
        return {}
    for index, line in enumerate(lines[1:], start=1):
        if line.rstrip("\r").rstrip() == "---":
            import yaml

            try:
                data = yaml.safe_load("\n".join(lines[1:index]))
            except yaml.YAMLError:
                return {}
            return data if isinstance(data, dict) else {}
    return {}


def _extraction_source(file: str, text: str, marker_kind: str, date: str) -> ExtractionSource:
    doc = IndexDocument(file=file, kind="note", text=text, marker_kind=marker_kind)
    spans = tuple(
        SourceSpan(location=location, text=text[start:end], position=start)
        for location, start, end in _spans(doc)
        if text[start:end].strip()
    )
    return ExtractionSource(file=file, date=date, spans=spans)


def _marker_kind(source: str) -> str:
    ext = _ext(source)
    if ext in _PDF:
        return "page"
    if ext in _AUDIO:
        return "timestamp"
    return "markdown"


@contextlib.contextmanager
def _open_regular(
    root: Path, relative: str, identity: tuple[int, int],
) -> Iterator[BinaryIO]:
    """Anchor each component under the chosen root; never open a vault symlink."""
    parts = relative.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise OSError(f"invalid relative file path: {relative!r}")
    if os.open not in os.supports_dir_fd or not hasattr(os, "O_NOFOLLOW"):
        raise OSError("this platform does not support safe vault file opens")
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    file_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with contextlib.ExitStack() as stack:
        parent = os.open(root, directory_flags)
        stack.callback(os.close, parent)
        actual = os.fstat(parent)
        if (actual.st_dev, actual.st_ino) != identity:
            raise OSError(f"notes folder changed during sync: {root}")
        for part in parts[:-1]:
            parent = os.open(part, directory_flags, dir_fd=parent)
            stack.callback(os.close, parent)
        fd = os.open(parts[-1], file_flags, dir_fd=parent)
        with os.fdopen(fd, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise OSError(f"not a regular file: {relative}")
            yield handle


def _physical_path(path: str, physical: Mapping[str, str]) -> str:
    parent, _, name = path.rpartition("/")
    if path in physical:
        return physical[path]
    return f"{physical.get(parent, parent)}/{name}" if parent else name


def _mtime(handle: BinaryIO) -> datetime:
    return datetime.fromtimestamp(os.fstat(handle.fileno()).st_mtime, UTC)


def _source_hashes(state_path: Path) -> dict[str, str]:
    # scan()/commit_state() validate this P-11 record; only the source hashes
    # are needed here to check which requested commits actually took effect.
    try:
        files = json.loads(state_path.read_bytes())["files"]
    except FileNotFoundError:
        return {}
    return {path: record["hash"] for path, record in files.items()}


def _within(path: str, folder: str) -> bool:
    return not folder or path == folder or path.startswith(folder + "/")


@dataclass(frozen=True)
class _IndexRecord:
    marker: str | None
    files: dict[str, str]


def _read_index_record(vault: Path) -> _IndexRecord | None:
    try:
        data = json.loads((vault / "indexed.json").read_bytes())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("version") != _RECORD_VERSION:
        return None
    marker, files = data.get("marker"), data.get("files")
    if marker is not None and not isinstance(marker, str):
        return None
    if not isinstance(files, dict) or not all(isinstance(v, str) for v in files.values()):
        return None
    return _IndexRecord(marker, files)


def _save_index_record(vault: Path, record: _IndexRecord) -> None:
    path = vault / "indexed.json"
    temp = path.with_name(f".indexed.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("x", encoding="utf-8") as stream:
            json.dump({
                "version": _RECORD_VERSION, "marker": record.marker, "files": record.files,
            }, stream, sort_keys=True)
        os.replace(temp, path)
    finally:
        with contextlib.suppress(OSError):
            temp.unlink(missing_ok=True)


def _index_needs_repair(vault: Path, read_marker: Callable[[Path], str | None] | None) -> bool:
    record = _read_index_record(vault)
    if record is None or (vault / "index.pending").exists():
        return True
    folder = vault / "index"
    if record.files and not folder.is_dir():
        return True
    return read_marker is not None and read_marker(folder) != record.marker


# --- engine -------------------------------------------------------------------------------


class Engine:
    """One engine per process; the single writer of each notes folder (P-48, P-98)."""

    def __init__(
        self,
        components: Components | Callable[[], Components] | None = None,
        *,
        data_dir: str | os.PathLike | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        if data_dir is None:
            data_dir = platformdirs.user_data_dir("archivist")
        self._data_dir = Path(os.fsdecode(os.fspath(data_dir))).absolute()
        if components is None:
            data = self._data_dir
            self._factory: Callable[[], Components] | None = lambda: default_components(data)
            self._components: Components | None = None
        elif isinstance(components, Components):
            self._factory, self._components = None, components
        elif callable(components):
            self._factory, self._components = components, None
        else:
            raise TypeError("components must be a Components, a factory or None")
        self._default_components = components is None
        self._now = now
        self._lock = threading.RLock()
        self._index: tuple[Path, EmbeddingProfile, str | None, IndexStore] | None = None
        self._closed = False

    # paths ----------------------------------------------------------------------------

    def vault_dir(self, root: str | os.PathLike) -> Path:
        """Per-notes-folder app-data directory (D22, P-32 digest)."""
        resolved = _root(root).resolve()
        digest = hashlib.sha256(str(resolved).encode("utf-8", "surrogateescape")).hexdigest()
        return self._data_dir / "vaults" / digest

    def state_path(self, root: str | os.PathLike) -> Path:
        return self.vault_dir(root) / "state.json"

    def has_synced(self, root: str | os.PathLike) -> bool:
        """True once a sync has recorded source state for this folder."""
        return self.state_path(root).is_file()

    # lifecycle --------------------------------------------------------------------------

    def _get_components(self) -> Components:
        if self._closed:
            raise ArchivistError("engine is closed")
        if self._components is None:
            assert self._factory is not None
            built = self._factory()
            if not isinstance(built, Components):
                raise TypeError("components factory must return a Components object")
            self._components = built
        return self._components

    def _drop_index(self) -> None:
        if self._index is not None:
            index, self._index = self._index[-1], None
            index.close()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._drop_index()
            finally:
                if self._components is not None:
                    self._components.models.close()

    def __enter__(self) -> Engine:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # status -----------------------------------------------------------------------------

    def _marker_reader(self) -> Callable[[Path], str | None] | None:
        if self._components is not None:
            return self._components.index_marker
        return _txtai_marker if self._default_components else None

    def status(self, root: str | os.PathLike) -> VaultStatus:
        """Read-only: scan, underscore warnings and pending aliases (no models)."""
        root_path = _root(root)
        hidden = read_settings(root_path)
        vault = self.vault_dir(root_path)
        result = scan(root_path, state_path=vault / "state.json", include_hidden=hidden)
        if not result.stale and _index_needs_repair(vault, self._marker_reader()):
            result = result.model_copy(update={"stale": True})
        manifest = Manifest.load(root_path)
        snap = writers.snapshot(root_path, manifest, include_hidden=hidden)
        underscore = tuple(s for s in snap.sources if s.rsplit("/", 1)[-1].startswith("_"))
        facts_path = self.vault_dir(root_path) / "facts.json"
        pending: tuple[str, ...] = ()
        if facts_path.is_file() or snap.user_aliases:
            store = FactStore.load(facts_path)
            plan = writers.plan(snap, store.results(), model="", state=store.writer_state)
            pending = tuple(
                sorted({f"{p.file}: {p.entity}: {p.alias}" for p in plan.pending_aliases})
            )
        return VaultStatus(scan=result, underscore_names=underscore, pending_aliases=pending)

    # sync -------------------------------------------------------------------------------

    @contextlib.contextmanager
    def _vault_lock(self, vault: Path) -> Iterator[None]:
        vault.mkdir(parents=True, exist_ok=True)
        try:
            import fcntl
        except ImportError:  # pragma: no cover - non-POSIX: in-process lock only
            yield
            return
        with open(vault / "sync.lock", "a+b") as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ArchivistError("another sync of this notes folder is running") from exc
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    @contextlib.contextmanager
    def _vault_read_lock(self, vault: Path) -> Iterator[None]:
        try:
            import fcntl
        except ImportError:  # pragma: no cover - non-POSIX: in-process lock only
            yield
            return
        try:
            handle = (vault / "sync.lock").open("rb")
        except FileNotFoundError:
            yield  # no sync has published an index for this vault yet
            return
        with handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
            yield

    def sync(self, root: str | os.PathLike, *, include_hidden: bool | None = None) -> SyncReport:
        """Convert, extract, summarize, write, index, then commit processed hashes (P-98)."""
        if include_hidden is not None and not isinstance(include_hidden, bool):
            raise TypeError("include_hidden must be a bool or None")
        root_path = _root(root)
        root_identity = _root_identity(root_path)
        with self._lock:
            if self._closed:
                raise ArchivistError("engine is closed")
            self._drop_index()  # no ask may read the index while it changes
            vault = self.vault_dir(root_path)
            with self._vault_lock(vault):
                _check_root_identity(root_path, root_identity)
                if include_hidden is not None:
                    write_settings(root_path, include_hidden)
                    hidden = include_hidden
                else:
                    hidden = read_settings(root_path)
                return _Sync(self, root_path, root_identity, vault, hidden).run()

    # ask ----------------------------------------------------------------------------------

    def ask(self, root: str | os.PathLike, question: str) -> Answer:
        """In root and question. Search once and return checked excerpts or verify injected drafts."""
        if not isinstance(question, str):
            raise TypeError("question must be a str")
        root_path = _root(root)
        not_found = Answer(summary="", claims=(), status="not_found")
        vault = self.vault_dir(root_path)
        with self._lock, self._vault_read_lock(vault):
            if self._closed:
                raise ArchivistError("engine is closed")
            index_dir = vault / "index"
            if not question.strip() or not index_dir.is_dir():
                return not_found
            components = self._get_components()
            with components.models.ask() as group:
                index = self._ask_index(index_dir, components, group.embedding)
                found = search(question, index, group.ranker)
                if not found.passages:
                    return Answer(
                        summary="", claims=(), status="not_found", closest_note=found.closest_note
                    )
                if group.select is not None:
                    texts = tuple(p.text for p in found.passages)
                    selected = [group.select(line, texts) for line in question.splitlines() if line.strip()]
                    held = []
                    for number in dict.fromkeys(selected):
                        if not number:
                            continue
                        if not 1 <= number <= len(texts):
                            raise ArchivistError("invalid evidence ID")
                        p = found.passages[number - 1]
                        held.append(Claim(text=p.text, quote=p.text, source=Citation(file=p.file, location=p.location)))
                    if not held:
                        return Answer(summary="", claims=(), status="not_found", closest_note=found.closest_note)
                    return Answer(summary=held[0].text, claims=tuple(held),
                                  status="verified" if all(selected) else "partial")
                if group.answer is None:
                    raise ArchivistError("missing answer model or evidence selector")
                check = group.support_check if group.support_check is not None else extractive_check
                extractive = group.support_check is None
                attempt = draft_attempt(question, found.passages, group.answer, extractive=extractive)
                held, failed = _check_attempt(attempt, check)
                if failed or not attempt.draft.claims:
                    attempt = draft_attempt(
                        question, found.passages, group.answer,
                        failed_claims=failed, retry_no_claims=not attempt.draft.claims,
                        extractive=extractive,
                    )
                    held, failed = _check_attempt(attempt, check)
            if not held:
                return Answer(summary="", claims=(), status="not_found", closest_note=found.closest_note)
            status = "partial" if failed else "verified"
            return Answer(summary=held[0].text, claims=tuple(held), status=status)

    def _ask_index(self, index_dir: Path, components: Components, profile: EmbeddingProfile) -> IndexStore:
        marker = components.index_marker(index_dir) if components.index_marker else None
        if self._index is not None:
            cached_dir, cached_profile, cached_marker, index = self._index
            if cached_dir == index_dir and cached_profile is profile and cached_marker == marker:
                return index
            self._drop_index()
        index = components.open_index(index_dir, profile)
        self._index = (index_dir, profile, marker, index)
        return index


def _check_attempt(
    attempt: DraftAttempt, check: Callable[[Claim, str], bool]
) -> tuple[list[Claim], list[Claim]]:
    """Check claim i only against evidence[i] (P-121); keep per-claim outcomes."""
    held: list[Claim] = []
    failed: list[Claim] = []
    claims = attempt.draft.claims
    evidence = attempt.evidence
    for i, claim in enumerate(claims):
        ok = i < len(evidence) and check_claim(claim, [evidence[i]], support_check=check)
        (held if ok else failed).append(claim)
    return held, failed


# --- one sync run ---------------------------------------------------------------------------


class _Sync:
    def __init__(
        self, engine: Engine, root: Path, root_identity: tuple[int, int], vault: Path, hidden: bool,
    ) -> None:
        self.engine = engine
        self.root = root
        self.root_identity = root_identity
        self.vault = vault
        self.hidden = hidden
        self.issues: list[SyncIssue] = []
        self.processed: dict[str, str] = {}  # source -> hash of the content processed
        self.failed: set[str] = set()  # sources not to commit
        self.extracted: dict[str, str] = {}  # extracted file (note or companion) -> source
        self.texts: dict[str, str] = {}  # exact raw text used for extraction/indexing
        self.media_mtimes: dict[str, datetime] = {}
        self.physical: dict[str, str] = {}
        self.deleting: set[str] = set()
        self.repaired: list[str] = []
        self.now = engine._now() if engine._now is not None else datetime.now(UTC)
        self._summary_batch: contextlib.ExitStack | None = None
        self._summary_model: SummaryModel | None = None
        self.corrections: writers.CorrectionRead | None = None  # D58, read once per sync
        self.deferred: dict[str, writers.CompanionInfo] = {}  # companion path -> new conversion
        self.deferred_texts: dict[str, str] = {}  # companion path -> rendered text to extract

    # helpers -----------------------------------------------------------------------------

    def issue(self, path: str, step: str, exc: BaseException | str) -> None:
        message = exc if isinstance(exc, str) else (str(exc) or type(exc).__name__)
        self.issues.append(SyncIssue(path=path, step=step, message=message[:500]))
        self.failed.add(path)

    def guard(self, exc: BaseException) -> None:
        """Per-item failures are reported; runtime failures abort the sync."""
        if _is_runtime_failure(exc) or not isinstance(exc, (ArchivistError, OSError, ValueError)):
            raise exc

    @property
    def components(self) -> Components:
        return self.engine._get_components()

    def summary_model(self) -> SummaryModel:
        if self._summary_model is None:
            assert self._summary_batch is not None
            self._summary_model = self._summary_batch.enter_context(
                self.components.models.summarizer()
            )
        return self._summary_model

    def check_root(self) -> None:
        _check_root_identity(self.root, self.root_identity)

    def open_file(self, path: str) -> AbstractContextManager[BinaryIO]:
        return _open_regular(self.root, _physical_path(path, self.physical), self.root_identity)

    def read_text(self, path: str) -> str:
        with self.open_file(path) as source:
            return source.read().decode("utf-8")

    def fail_subtree(self, folder: str) -> None:
        self.failed.update(
            path for path in set(self.processed) | self.deleting if _within(path, folder)
        )

    # run -----------------------------------------------------------------------------------

    def run(self) -> SyncReport:
        state_path = self.vault / "state.json"
        result = scan(self.root, state_path=state_path, include_hidden=self.hidden)
        for error in result.errors:
            self.issue(error.path, "scan", error.message)
        if self.issues:
            # A scan error can hide a whole subtree. Don't treat its absence
            # from the writer snapshot as a deletion in downstream stores.
            return self.report(result, committed=set(), deleted=set())
        if not result.stale and not _index_needs_repair(self.vault, self.engine._marker_reader()):
            return self.report(result, committed=set(), deleted=set())

        self.check_root()
        manifest = Manifest.load(self.root)
        initial = writers.snapshot(self.root, manifest, include_hidden=self.hidden)
        prior_hashes = _source_hashes(state_path)
        self.deleting = set(result.deleted)
        expected = (set(prior_hashes) | set(result.new) | set(result.changed)) - self.deleting
        for path in sorted(expected.difference(initial.sources)):
            self.issue(path, "read", "source unavailable after scanning")
        if self.issues:
            return self.report(result, committed=set(), deleted=set())

        self.physical = dict(initial.physical_paths)
        store = FactStore.load(self.vault / "facts.json")
        old_results = store.results()
        old_state = store.writer_state
        # D58: read user corrections once, before conversion or extraction can change outputs.
        self.corrections = writers.read_corrections(
            self.root, manifest, results=old_results, state=old_state,
        )
        for problem in self.corrections.issues:
            self.issues.append(SyncIssue(path=problem.path, step="write", message=problem.message[:500]))
        # Journal before conversion/writers: repairs may clear scan staleness
        # even if the subsequent index update fails or the process stops.
        try:
            (self.vault / "index.pending").touch(exist_ok=False)
        except FileExistsError:
            pass
        if not result.stale:
            plan = writers.plan(initial, old_results, model="", state=old_state)
            self.update_index(initial, manifest, plan, old_state)
            return self.report(result, committed=set(), deleted=set())

        original_sources = {result.file: self._fact_source(result.file, manifest) for result in old_results}
        # Restore deleted sources to the comparison snapshot only. Their facts
        # must be visible to the before side of the summarizer diff.
        prior_snapshot = initial.model_copy(update={
            "sources": tuple(sorted(set(initial.sources) | self.deleting)),
        })
        before = {
            entity.identity: entity
            for entity in writers.resolve_entities(
                prior_snapshot, old_results, state=old_state, corrections=self.corrections,
            )
        }
        deletions_ok = False
        try:
            for path in result.deleted:  # D102: their facts go now, pages rebuild below
                store.drop(path)
                for entry in manifest.entries():
                    if entry.kind == "companion" and entry.sources[:1] == (path,):
                        store.drop(entry.path)

            todo = set(result.new) | set(result.changed)
            for path in result.missing:  # D59: a lost converter companion is reconverted
                entry = manifest.get(path)
                if (
                    entry is not None and entry.kind == "companion" and entry.sources
                    and _ext(entry.sources[0]) not in _TEXT
                    and entry.sources[0] in initial.sources
                ):
                    todo.add(entry.sources[0])
            todo_sorted = sorted(todo)

            texts = [p for p in todo_sorted if _ext(p) in _TEXT]
            convert = [p for p in todo_sorted if _ext(p) not in _TEXT]
            if convert:
                with tempfile.TemporaryDirectory(dir=self.vault, prefix="media-") as scratch:
                    companions = self.convert(convert, manifest, set(result.missing), Path(scratch))
            else:
                companions = {}
            self.extract(texts, companions, store)

            self.check_root()
            snap = writers.snapshot(self.root, manifest, include_hidden=self.hidden)
            disappeared = set(initial.sources).difference(snap.sources)
            for path in sorted(disappeared):
                self.issue(path, "read", "source became unavailable during sync")
            if disappeared:
                store = FactStore.load(store.path)
                return self.report(result, committed=set(), deleted=set())
            self.physical = dict(snap.physical_paths)
            with contextlib.ExitStack() as batch:  # one summarizer batch for both (D41)
                self._summary_batch = batch
                statuses = self.entity_statuses(snap, before, old_state, store, manifest)
                summaries = self.folder_summaries(
                    snap, old_state, set(todo) | set(result.deleted)
                )
            model = self.components.models.model_id("summarizer")
            plan = writers.plan(
                snap, store.results(), model=model, state=old_state,
                statuses=statuses, summaries=summaries,
                corrections=self.corrections, converted=tuple(self.deferred.values()),
            )
            self.check_root()
            report = writers.write(
                self.root, manifest, plan, store=store, now=self.now, corrections=self.corrections,
            )
            self.write_problems(plan, report)
            self.repaired.extend(p for p in report.written if p in set(result.missing))
            self.repaired.extend(repair.path for repair in report.repairs)  # S-8
            self.check_root()
            manifest.save()
            store.save()
            index_ok = self.update_index(snap, manifest, plan, report.state)
            if not index_ok:
                self.failed.update(self.processed)
            deletions_ok = index_ok
        finally:
            pending_deletions = self.deleting & self.failed if deletions_ok else self.deleting
            for old in old_results:
                if original_sources[old.file] in pending_deletions:
                    store.put(old)
            self.check_root()
            manifest.save()
            store.save()

        commit: dict[str, str] = {
            path: digest for path, digest in self.processed.items() if path not in self.failed
        }
        deleting = self.deleting - self.failed if deletions_ok else set()
        self.check_root()
        commit_state(
            self.root, commit | dict.fromkeys(deleting, "sha256:" + "0" * 64),
            state_path=state_path, include_hidden=self.hidden,
        )
        recorded = _source_hashes(state_path)
        committed = {path for path, digest in commit.items() if recorded.get(path) == digest}
        deleted = deleting - recorded.keys()
        for path in sorted((commit.keys() - committed) | (deleting - deleted)):
            self.issue(path, "read", "source changed during sync; sync again to process it")
        return self.report(result, committed=committed, deleted=deleted)

    def report(self, result: ScanResult, *, committed: set[str], deleted: set[str]) -> SyncReport:
        return SyncReport(
            created=tuple(p for p in result.new if p in committed),
            updated=tuple(p for p in result.changed if p in committed),
            deleted=tuple(p for p in result.deleted if p in deleted),
            repaired=tuple(sorted(set(self.repaired))),
            errors=tuple(self.issues),
        )

    # conversion (D41 batches: audio, then images and scans) ------------------------------------

    def convert(
        self, paths: list[str], manifest: Manifest, missing: set[str], scratch: Path,
    ) -> dict[str, str]:
        """Convert private snapshots; both passes of a scanned PDF use the same bytes."""
        from archivist.convert.pdf import convert_pdf

        converted: dict[str, Any] = {}
        staged: dict[str, Path] = {}
        for i, path in enumerate(paths):
            try:
                snapshot = scratch / f"{i}{_ext(path)}"
                with self.open_file(path) as source, snapshot.open("xb") as output:
                    self.media_mtimes[path] = _mtime(source)
                    shutil.copyfileobj(source, output)
                self.processed[path] = hash_file(snapshot)
                staged[path] = snapshot
            except (ArchivistError, OSError) as exc:
                self.issue(path, "read", exc)

        def ready(kind: frozenset[str]) -> list[str]:
            return [p for p in paths if _ext(p) in kind and p in self.processed and p not in self.failed]

        audio = ready(_AUDIO)
        if audio:
            from archivist.convert.audio import convert_audio

            with self.components.models.speech() as speech:
                for path in audio:
                    try:
                        converted[path] = convert_audio(staged[path], speech)
                    except Exception as exc:  # noqa: BLE001 - filtered by guard
                        self.guard(exc)
                        self.issue(path, "convert", exc)

        pdfs = ready(_PDF)
        for path in pdfs:  # text pass first: it routes pages to the vision model (P-98)
            try:
                converted[path] = convert_pdf(staged[path])
            except Exception as exc:  # noqa: BLE001
                self.guard(exc)
                self.issue(path, "convert", exc)

        images = ready(_IMAGE)
        scanned = [p for p in pdfs if p in converted and converted[p].pages_without_text]
        if images or scanned:
            from archivist.convert.image import convert_image, fill_scanned_pages

            with self.components.models.vision() as vision:
                for path in images:
                    try:
                        converted[path] = convert_image(staged[path], vision)
                    except Exception as exc:  # noqa: BLE001
                        self.guard(exc)
                        self.issue(path, "convert", exc)
                for path in scanned:
                    try:
                        converted[path] = fill_scanned_pages(
                            staged[path], converted[path], vision, dpi=self.components.scan_dpi
                        )
                    except Exception as exc:  # noqa: BLE001
                        del converted[path]
                        self.guard(exc)
                        self.issue(path, "convert", exc)

        written: dict[str, str] = {}
        for path in paths:
            if path not in converted:
                continue
            text = converted[path]
            extra: dict[str, str | tuple[str, ...]] = {}
            language = getattr(text, "language", None)
            if isinstance(language, str):
                extra["language"] = language
            requested = next(
                (
                    e.path for e in manifest.entries()
                    if e.kind == "companion" and e.sources[:1] == (path,)
                ),
                f"{path}.md",
            )
            if self.defer_corrected(path, requested, text, extra):
                written[path] = requested
                continue
            self.check_root()
            try:
                actual = write_generated(
                    self.root, manifest, path=requested, kind="companion",
                    title=path.rsplit("/", 1)[-1], body=text.body, model=text.model,
                    sources=(path,), source_hash=self.processed[path], extra=extra,
                    generated=self.now,
                    existing_parent=self.physical.get(_parent(path), _parent(path)),
                )
            except EditedFileError:
                if any(issue.path == requested for issue in self.issues):
                    self.failed.add(path)  # the correction problem is already reported once
                else:
                    self.issue(path, "convert", f"companion {requested} has your corrections; kept as is")
                continue
            except (ArchivistError, OSError) as exc:
                self.issue(path, "write", exc)
                continue
            written[path] = actual
            if requested in missing:
                self.repaired.append(actual)
        return written

    def defer_corrected(
        self, source: str, companion: str, text: Any, extra: Mapping[str, str | tuple[str, ...]],
    ) -> bool:
        """Hand a new conversion of a user-corrected companion to Writers instead of writing it.

        In: the media source, its companion path, the converter output and header extras.
        Out: True when deferred (Writers publishes it at the accepted edit's exact hash).
        Why: D58 — only Writers may replace a corrected file, and only with its observation.
        """
        corrections = self.corrections
        if corrections is None or corrections.authorization(companion) is None:
            return False
        if not any(item.path == companion and item.companion is not None for item in corrections.edits):
            return False  # no trusted companion baseline: the normal edited-file path reports it
        title = source.rsplit("/", 1)[-1]
        info = writers.CompanionInfo(
            path=companion, source=source, source_hash=self.processed[source], model=text.model,
            title=title, body=text.body, extra=tuple(extra.items()),
        )
        self.deferred[companion] = info
        self.deferred_texts[companion] = render_generated(
            kind="companion", title=title, body=text.body, model=text.model, generated=self.now,
            source=title, source_hash=info.source_hash, extra=extra,
        )
        return True

    # extraction ---------------------------------------------------------------------------------

    def extract(self, texts: list[str], companions: dict[str, str], store: FactStore) -> None:
        jobs: list[tuple[str, str, ExtractionSource]] = []  # (source, file, input)
        for path in texts:
            try:
                with self.open_file(path) as file:
                    data = file.read()
                    mtime = _mtime(file)
                self.processed[path] = _sha(data)
                text = data.decode("utf-8")
                self.texts[path] = text
                date = choose_date(_frontmatter(text), path, mtime=mtime)
                jobs.append((path, path, _extraction_source(path, text, "markdown", date)))
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                self.issue(path, "read", exc)
        for source, companion in sorted(companions.items()):
            try:
                text = self.deferred_texts.get(companion) or self.read_text(companion)
                self.texts[companion] = text
                date = choose_date({}, source, mtime=self.media_mtimes[source])
                jobs.append(
                    (source, companion, _extraction_source(companion, text, _marker_kind(source), date))
                )
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                self.issue(source, "read", exc)
        if not jobs:
            return
        with self.components.models.extraction() as model:
            for source, file, job in jobs:
                try:
                    if job.spans:
                        exclude = self.corrections.exclusions(file) if self.corrections else ()
                        result = extract_entities(job, model, exclude=exclude)
                    else:
                        result = ExtractionResult(file=file, entities=(), facts=())
                except Exception as exc:  # noqa: BLE001
                    self.guard(exc)
                    self.issue(source, "extract", exc)
                    continue  # the last successful extraction is kept (P-126)
                store.put(result)
                self.extracted[file] = source

    # summaries ------------------------------------------------------------------------------------

    def _fact_source(self, file: str, manifest: Manifest) -> str:
        entry = manifest.get(file)
        if entry is not None and entry.kind == "companion" and entry.sources:
            return entry.sources[0]
        return file

    def entity_statuses(
        self, snap: writers.VaultSnapshot, before: Mapping[str, writers.ResolvedEntity],
        old_state: WriterState, store: FactStore, manifest: Manifest,
    ) -> dict[str, str]:
        after = writers.resolve_entities(
            snap, store.results(), state=old_state, corrections=self.corrections,
        )
        changed = [
            e for e in after
            if e.identity not in before
            or before[e.identity].facts != e.facts
            or any(f.source.file in self.extracted for f in e.facts)
        ]
        statuses: dict[str, str] = {}
        if not changed:
            return statuses
        model = self.summary_model()
        for entity in changed:
            try:
                statuses[entity.identity] = summarize_entity(
                    Entity(name=entity.name, type=entity.type, aliases=entity.aliases),
                    entity.facts, model,
                )
            except Exception as exc:  # noqa: BLE001
                self.guard(exc)
                previous = before[entity.identity].facts if entity.identity in before else ()
                sources = {
                    self._fact_source(f.source.file, manifest) for f in (*entity.facts, *previous)
                }
                self.issue(entity.name, "summarize", exc)
                self.failed.update(sources & (self.processed.keys() | self.deleting))
        return statuses

    def folder_summaries(
        self, snap: writers.VaultSnapshot, old_state: WriterState, touched: set[str]
    ) -> list[writers.FolderSummary]:
        saved = {f.folder: f for f in old_state.folders}
        folders = set(snap.folders)
        changed: set[str] = set()
        for path in touched:
            for folder in _ancestors(_parent(path)):
                changed.add(folder)
        for folder in folders:
            if folder not in saved:
                changed.update(_ancestors(folder))
        changed &= folders
        if not changed:
            return []
        companion_bodies = {c.source: c.body for c in snap.companions}
        companion_bodies.update({c.source: c.body for c in self.deferred.values()})
        by_folder: dict[str, list[str]] = {}
        for source in snap.sources:
            by_folder.setdefault(_parent(source), []).append(source)
        children: dict[str, list[str]] = {}
        for folder in folders:
            if folder:
                children.setdefault(_parent(folder), []).append(folder)

        model_id = self.components.models.model_id("summarizer")
        done: dict[str, writers.FolderSummary] = {}
        results: list[writers.FolderSummary] = []
        order = sorted(changed, key=lambda f: (-_depth(f), f))
        for folder in order:
            items: list[SummaryItem] = []
            read_failed = False
            for source in sorted(by_folder.get(folder, ())):
                if _ext(source) in _TEXT:
                    try:
                        text = self.texts[source] if source in self.texts else self.read_text(source)
                    except (OSError, UnicodeDecodeError) as exc:
                        if source not in self.failed:
                            self.issue(source, "read", exc)
                        self.fail_subtree(folder)
                        read_failed = True
                        break
                else:
                    text = companion_bodies.get(source, "")
                if text.strip():
                    items.append(SummaryItem(path=source, text=text))
            if read_failed:
                continue  # keep the previous summary instead of summarizing missing evidence
            for child in sorted(children.get(folder, ())):
                summary = done[child].text if child in done else (
                    saved[child].summary if child in saved else ""
                )
                if summary.strip():
                    items.append(SummaryItem(path=child, text=summary))
            if not items:
                summary = writers.FolderSummary(folder=folder, text="", model=model_id)
            else:
                model = self.summary_model()
                try:
                    text = summarize_folder(folder, items, model)
                except Exception as exc:  # noqa: BLE001
                    self.guard(exc)
                    self.issue(folder, "summarize", exc)
                    self.fail_subtree(folder)
                    continue  # the saved summary stays
                summary = writers.FolderSummary(folder=folder, text=_one_line(text), model=model_id)
            done[folder] = summary
            results.append(summary)
        return results

    # writers ----------------------------------------------------------------------------------------

    def write_problems(self, plan: writers.WriterPlan, report: writers.WriteReport) -> None:
        """A failed folder output affects its descendants, including deleted sources."""
        if not report.published:
            self.fail_subtree("")  # nothing was written, so no source reached every store
        by_path = {f.requested_path: f for f in plan.files}
        reported = {issue.path for issue in self.issues if issue.step == "write"}  # D58 read issues
        for problem in report.errors:
            if problem.path not in reported:
                self.issues.append(SyncIssue(path=problem.path, step="write", message=problem.message))
            planned = by_path.get(problem.path)
            if planned is not None and planned.kind == "companion" and planned.sources:
                self.failed.add(planned.sources[0])
            elif planned is not None and planned.kind == "folder_summary" and planned.sources:
                self.fail_subtree(planned.sources[0])
            else:
                self.fail_subtree("")

    # index ----------------------------------------------------------------------------------------------

    def documents(
        self, snap: writers.VaultSnapshot, manifest: Manifest,
        plan: writers.WriterPlan, state: WriterState,
    ) -> tuple[dict[str, IndexDocument], set[str]]:
        """Every indexable file (S-11) as an IndexDocument, plus files to retain."""
        folder_lines = {f.folder: _one_line(f.summary) for f in state.folders}
        entity_paths = {e.identity: e.path for e in state.entities}
        links = {f.identity: f.links for f in plan.files}
        sources = set(snap.sources)
        docs: dict[str, IndexDocument] = {}
        unreadable: set[str] = set()

        def targets(source: str) -> tuple[str, ...]:
            return tuple(
                entity_paths[i] for i in links.get(f"companion:{source}", ()) if i in entity_paths
            )

        def add(file: str, **fields: Any) -> None:
            source = fields.get("source_file") or file
            if source in self.failed and fields["kind"] in {"note", "companion"}:
                unreadable.add(file)
                return
            try:
                text = self.texts[file] if file in self.texts else self.read_text(file)
            except (OSError, UnicodeDecodeError) as exc:
                unreadable.add(file)
                self.issue(source, "index", exc)
                return
            docs[file] = IndexDocument(
                file=file, text=text, folder_summary=folder_lines.get(_parent(file), ""), **fields
            )

        for source in sorted(sources):
            if _ext(source) in _TEXT:
                add(source, kind="note", targets=targets(source))
        for entry in manifest.entries():
            if entry.kind == "companion":
                source = entry.sources[0] if entry.sources else ""
                if source in sources and _ext(source) not in _TEXT:
                    add(
                        entry.path, kind="companion", source_file=source,
                        marker_kind=_marker_kind(source), targets=targets(source),
                    )
            elif entry.kind in ("entity", "folder_summary"):
                add(entry.path, kind=entry.kind)
        return docs, unreadable

    def update_index(
        self, snap: writers.VaultSnapshot, manifest: Manifest,
        plan: writers.WriterPlan, state: WriterState,
    ) -> bool:
        index_dir = self.vault / "index"
        try:
            reader = self.engine._marker_reader()
            marker = reader(index_dir) if reader else None
        except (ArchivistError, OSError, ValueError) as exc:
            self.guard(exc)
            self.issue("", "index", exc)
            return False
        record = _read_index_record(self.vault)
        index_exists = index_dir.is_dir()
        trusted = record is not None and record.marker == marker and (index_exists or not record.files)
        previous = record.files if trusted else {}
        rebuild = index_exists and not trusted
        docs, unreadable = self.documents(snap, manifest, plan, state)
        digests = {f: _sha(d.model_dump_json().encode("utf-8")) for f, d in docs.items()}
        for file in unreadable & previous.keys():  # retain unprocessed documents
            digests[file] = previous[file]
        changed = [docs[f] for f in sorted(docs) if previous.get(f) != digests[f]]
        deleted = sorted(previous.keys() - digests.keys())
        if rebuild or changed or deleted:
            components = self.components
            if (components.index_marker is None and not index_dir.exists()
                    and not index_dir.is_symlink()):
                # An injected store may create its directory before the first
                # publication succeeds. Record every possible file before
                # opening it so a retry can safely upsert or delete each one.
                # An empty digest means its content is not yet confirmed.
                try:
                    _save_index_record(self.vault, _IndexRecord(None, dict.fromkeys(docs, "")))
                except OSError as exc:
                    self.issue("", "index", exc)
                    return False
            with components.models.embedding() as profile:
                try:
                    index = None
                    if not rebuild:
                        try:
                            index = components.open_index(index_dir, profile)
                        except IndexCompatibilityError:
                            rebuild = True
                    if rebuild:
                        if unreadable:
                            raise ArchivistError("cannot rebuild the index without all its sources")
                        if components.rebuild_index is None:
                            raise ArchivistError("index needs an atomic rebuild but none is available")
                        components.rebuild_index(
                            index_dir, profile, [docs[file] for file in sorted(docs)],
                            expected_marker=marker,
                        )
                    else:
                        assert index is not None
                        try:
                            index.update(changed, deleted)
                        finally:
                            index.close()
                    if components.index_marker is not None:
                        marker = components.index_marker(index_dir)
                except (ArchivistError, OSError, ValueError) as exc:
                    self.guard(exc)
                    self.issue("", "index", exc)
                    return False
        try:
            _save_index_record(self.vault, _IndexRecord(marker, digests))
            if not unreadable:
                (self.vault / "index.pending").unlink(missing_ok=True)
        except OSError as exc:
            self.issue("", "index", exc)
            return False
        return True

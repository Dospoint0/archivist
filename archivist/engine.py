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
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import platformdirs
from pydantic import BaseModel, ConfigDict

from archivist import writers
from archivist.answer import AnswerModel, DraftAttempt, draft_attempt
from archivist.errors import ArchivistError, EditedFileError, IndexCompatibilityError
from archivist.extraction import ExtractionModel, ExtractionSource, SourceSpan, choose_date, extract_entities
from archivist.facts import FactStore
from archivist.generated import write_generated
from archivist.index import EmbeddingProfile, IndexDocument, IndexHit, _spans
from archivist.scan import Manifest, ScanResult, commit_state, hash_file, scan
from archivist.search import Ranker, search
from archivist.summarizer import SummaryItem, SummaryModel, summarize_entity, summarize_folder
from archivist.types import Answer, Claim, Entity, ExtractionResult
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
_RECORD_VERSION = 1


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
    answer: AnswerModel
    support_check: Callable[[Claim, str], bool] | None = None  # D77-qualified group only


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


@dataclass(frozen=True, kw_only=True)
class Components:
    """Every heavy dependency of the engine, in one injectable object."""

    models: ModelSet
    scan_dpi: int
    open_index: Callable[[Path, EmbeddingProfile], IndexStore] = field(
        default=_open_txtai_index
    )

    def __post_init__(self) -> None:
        if isinstance(self.scan_dpi, bool) or not isinstance(self.scan_dpi, int) or self.scan_dpi < 1:
            raise ValueError(f"scan_dpi must be a positive int, got {self.scan_dpi!r}")


def _runtime_error(message: str) -> ArchivistError:
    try:
        from archivist.runtime import ModelRuntimeError
    except ImportError:  # runtime module not available yet
        return ArchivistError(message)
    return ModelRuntimeError(message)


def default_components(data_dir: Path | None = None) -> Components:
    """Real wiring from the catalog selection; fails closed when nothing is proven."""
    from archivist.catalog import load_catalog, probe_hardware, select_models

    result = select_models(load_catalog(), probe_hardware())
    if result.selection is None:
        details = "; ".join(f"{i.code}: {i.detail}" for i in result.issues) or "no selection"
        raise _runtime_error(
            f"No proven model selection for this machine ({details}). "
            'Run "archivist probe" for details.'
        )
    raise _runtime_error(
        "Model selection found, but adapters from llama.cpp runtime handles to the "
        "speech/vision/extraction/summarizer/embedding/reranker/answer interfaces are "
        "not available yet."
    )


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
    if not path.is_dir():
        raise ArchivistError(f"notes folder does not exist or is not a folder: {path}")
    return path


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


def _mtime(path: Path) -> datetime:
    return datetime.fromtimestamp(path.stat().st_mtime, UTC)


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
        self._now = now
        self._lock = threading.RLock()
        self._index: tuple[Path, int, IndexStore] | None = None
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
            index, self._index = self._index[2], None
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

    def status(self, root: str | os.PathLike) -> VaultStatus:
        """Read-only: scan, underscore warnings and pending aliases (no models)."""
        root_path = _root(root)
        hidden = read_settings(root_path)
        result = scan(root_path, state_path=self.state_path(root_path), include_hidden=hidden)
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

    def sync(self, root: str | os.PathLike, *, include_hidden: bool | None = None) -> SyncReport:
        """Convert, extract, summarize, write, index, then commit processed hashes (P-98)."""
        if include_hidden is not None and not isinstance(include_hidden, bool):
            raise TypeError("include_hidden must be a bool or None")
        root_path = _root(root)
        with self._lock:
            if self._closed:
                raise ArchivistError("engine is closed")
            self._drop_index()  # no ask may read the index while it changes
            vault = self.vault_dir(root_path)
            with self._vault_lock(vault):
                if include_hidden is not None:
                    write_settings(root_path, include_hidden)
                    hidden = include_hidden
                else:
                    hidden = read_settings(root_path)
                return _Sync(self, root_path, vault, hidden).run()

    # ask ----------------------------------------------------------------------------------

    def ask(self, root: str | os.PathLike, question: str) -> Answer:
        """Search the last published index once, draft, verify, retry once (P-99)."""
        if not isinstance(question, str):
            raise TypeError("question must be a str")
        root_path = _root(root)
        not_found = Answer(summary="", claims=(), status="not_found")
        with self._lock:
            if self._closed:
                raise ArchivistError("engine is closed")
            index_dir = self.vault_dir(root_path) / "index"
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
                check = group.support_check if group.support_check is not None else extractive_check
                extractive = group.support_check is None
                attempt = draft_attempt(question, found.passages, group.answer, extractive=extractive)
                held, failed = _check_attempt(attempt, check)
                if failed or not attempt.draft.claims:
                    attempt = draft_attempt(
                        question, found.passages, group.answer,
                        failed_claims=failed, extractive=extractive,
                    )
                    held, failed = _check_attempt(attempt, check)
            if not held:
                return Answer(summary="", claims=(), status="not_found", closest_note=found.closest_note)
            status = "partial" if failed else "verified"
            return Answer(summary=held[0].text, claims=tuple(held), status=status)

    def _ask_index(self, index_dir: Path, components: Components, profile: EmbeddingProfile) -> IndexStore:
        if self._index is not None:
            cached_dir, cached_profile, index = self._index
            if cached_dir == index_dir and cached_profile == id(profile):
                return index
            self._drop_index()
        index = components.open_index(index_dir, profile)
        self._index = (index_dir, id(profile), index)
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
    def __init__(self, engine: Engine, root: Path, vault: Path, hidden: bool) -> None:
        self.engine = engine
        self.root = root
        self.vault = vault
        self.hidden = hidden
        self.issues: list[SyncIssue] = []
        self.processed: dict[str, str] = {}  # source -> hash of the content processed
        self.failed: set[str] = set()  # sources not to commit
        self.extracted: dict[str, str] = {}  # extracted file (note or companion) -> source
        self.repaired: list[str] = []
        self.now = engine._now() if engine._now is not None else datetime.now(UTC)
        self._summary_batch: contextlib.ExitStack | None = None
        self._summary_model: SummaryModel | None = None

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

    # run -----------------------------------------------------------------------------------

    def run(self) -> SyncReport:
        state_path = self.vault / "state.json"
        result = scan(self.root, state_path=state_path, include_hidden=self.hidden)
        for error in result.errors:
            self.issues.append(SyncIssue(path=error.path, step="scan", message=error.message))
        if not result.stale:
            commit_state(self.root, {}, state_path=state_path, include_hidden=self.hidden)
            return self.report(result, committed=set(), deletions=False)

        manifest = Manifest.load(self.root)
        store = FactStore.load(self.vault / "facts.json")
        old_results = store.results()
        old_state = store.writer_state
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
                    and entry.sources[0] not in result.deleted
                    and (self.root / entry.sources[0]).is_file()
                ):
                    todo.add(entry.sources[0])
            todo_sorted = sorted(todo)

            texts = [p for p in todo_sorted if _ext(p) in _TEXT]
            convert = [p for p in todo_sorted if _ext(p) not in _TEXT]
            companions = self.convert(convert, manifest, set(result.missing))
            self.extract(texts, companions, store)

            snap = writers.snapshot(self.root, manifest, include_hidden=self.hidden)
            with contextlib.ExitStack() as batch:  # one summarizer batch for both (D41)
                self._summary_batch = batch
                statuses = self.entity_statuses(snap, old_results, old_state, store, manifest)
                summaries = self.folder_summaries(
                    snap, old_state, set(todo) | set(result.deleted)
                )
            model = self.components.models.model_id("summarizer")
            plan = writers.plan(
                snap, store.results(), model=model, state=old_state,
                statuses=statuses, summaries=summaries,
            )
            report = writers.write(self.root, manifest, plan, store=store, now=self.now)
            write_ok = self.write_problems(plan, report, snap, store)
            self.repaired.extend(p for p in report.written if p in set(result.missing))
            manifest.save()
            store.save()
            index_ok = self.update_index(snap, manifest, plan, report)
            if not index_ok:
                self.failed.update(self.processed)
            deletions_ok = index_ok and write_ok
        finally:
            manifest.save()
            store.save()

        commit: dict[str, str] = {
            path: digest for path, digest in self.processed.items() if path not in self.failed
        }
        if deletions_ok:
            for path in result.deleted:
                commit.setdefault(path, "sha256:" + "0" * 64)  # gone: record is dropped
        commit_state(self.root, commit, state_path=state_path, include_hidden=self.hidden)
        return self.report(result, committed=set(commit), deletions=deletions_ok)

    def report(self, result: ScanResult, *, committed: set[str], deletions: bool) -> SyncReport:
        return SyncReport(
            created=tuple(p for p in result.new if p in committed),
            updated=tuple(p for p in result.changed if p in committed),
            deleted=tuple(result.deleted) if deletions else (),
            repaired=tuple(sorted(set(self.repaired))),
            errors=tuple(self.issues),
        )

    # conversion (D41 batches: audio, then images and scans) ------------------------------------

    def convert(self, paths: list[str], manifest: Manifest, missing: set[str]) -> dict[str, str]:
        """Convert sources and write their companions; returns {source: companion path}."""
        if not paths:
            return {}
        from archivist.convert.pdf import convert_pdf

        converted: dict[str, Any] = {}
        for path in paths:
            try:
                self.processed[path] = hash_file(self.root / path)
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
                        converted[path] = convert_audio(self.root / path, speech)
                    except Exception as exc:  # noqa: BLE001 - filtered by guard
                        self.guard(exc)
                        self.issue(path, "convert", exc)

        pdfs = ready(_PDF)
        for path in pdfs:  # text pass first: it routes pages to the vision model (P-98)
            try:
                converted[path] = convert_pdf(self.root / path)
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
                        converted[path] = convert_image(self.root / path, vision)
                    except Exception as exc:  # noqa: BLE001
                        self.guard(exc)
                        self.issue(path, "convert", exc)
                for path in scanned:
                    try:
                        converted[path] = fill_scanned_pages(
                            self.root / path, converted[path], vision, dpi=self.components.scan_dpi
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
            try:
                actual = write_generated(
                    self.root, manifest, path=requested, kind="companion",
                    title=path.rsplit("/", 1)[-1], body=text.body, model=text.model,
                    sources=(path,), source_hash=self.processed[path], extra=extra,
                    generated=self.now,
                )
            except EditedFileError:
                self.issue(path, "convert", f"companion {requested} has your corrections; kept as is")
                continue
            except (ArchivistError, OSError) as exc:
                self.issue(path, "write", exc)
                continue
            written[path] = actual
            if requested in missing:
                self.repaired.append(actual)
        return written

    # extraction ---------------------------------------------------------------------------------

    def extract(self, texts: list[str], companions: dict[str, str], store: FactStore) -> None:
        jobs: list[tuple[str, str, ExtractionSource]] = []  # (source, file, input)
        for path in texts:
            file = self.root / path
            try:
                data = file.read_bytes()
                self.processed[path] = _sha(data)
                text = data.decode("utf-8")
                date = choose_date(_frontmatter(text), path, mtime=_mtime(file))
                jobs.append((path, path, _extraction_source(path, text, "markdown", date)))
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                self.issue(path, "read", exc)
        for source, companion in sorted(companions.items()):
            try:
                text = (self.root / companion).read_text(encoding="utf-8")
                date = choose_date({}, source, mtime=_mtime(self.root / source))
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
                        result = extract_entities(job, model)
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
        self, snap: writers.VaultSnapshot, old_results: tuple[ExtractionResult, ...],
        old_state: Any, store: FactStore, manifest: Manifest,
    ) -> dict[str, str]:
        before = {e.identity: e for e in writers.resolve_entities(snap, old_results, state=old_state)}
        after = writers.resolve_entities(snap, store.results(), state=old_state)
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
                sources = {
                    self._fact_source(f.source.file, manifest) for f in entity.facts
                } & set(self.processed)
                self.issue(entity.name, "summarize", exc)
                self.failed.update(sources)
        return statuses

    def folder_summaries(
        self, snap: writers.VaultSnapshot, old_state: Any, touched: set[str]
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
            for source in sorted(by_folder.get(folder, ())):
                if _ext(source) in _TEXT:
                    try:
                        text = (self.root / source).read_text(encoding="utf-8")
                    except (OSError, UnicodeDecodeError):
                        continue
                else:
                    text = companion_bodies.get(source, "")
                if text.strip():
                    items.append(SummaryItem(path=source, text=text))
            for child in sorted(children.get(folder, ())):
                summary = done[child].text if child in done else (
                    saved[child].summary if child in saved else ""
                )
                if summary.strip():
                    items.append(SummaryItem(path=child, text=summary))
            if not items:
                summary = writers.FolderSummary(folder=folder, text="", model=model_id)
            else:
                try:
                    text = summarize_folder(folder, items, self.summary_model())
                except Exception as exc:  # noqa: BLE001
                    self.guard(exc)
                    self.issue(folder, "summarize", exc)
                    self.failed.update(
                        s for s in by_folder.get(folder, ()) if s in self.processed
                    )
                    continue  # the saved summary stays
                summary = writers.FolderSummary(folder=folder, text=_one_line(text), model=model_id)
            done[folder] = summary
            results.append(summary)
        return results

    # writers ----------------------------------------------------------------------------------------

    def write_problems(
        self, plan: writers.WriterPlan, report: writers.WriteReport,
        snap: writers.VaultSnapshot, store: FactStore,
    ) -> bool:
        """Report write errors; returns False when one can't be tied to a single source."""
        by_path = {f.requested_path: f for f in plan.files}
        ok = True
        for problem in report.errors:
            self.issues.append(SyncIssue(path=problem.path, step="write", message=problem.message))
            planned = by_path.get(problem.path)
            if planned is not None and planned.kind == "companion" and planned.sources:
                self.failed.add(planned.sources[0])
            elif planned is not None and planned.kind == "folder_summary" and planned.sources:
                folder = planned.sources[0]
                self.failed.update(p for p in self.processed if _parent(p) == folder)
            else:
                ok = False
                self.failed.update(self.processed)
        return ok

    # index ----------------------------------------------------------------------------------------------

    def documents(
        self, snap: writers.VaultSnapshot, manifest: Manifest,
        plan: writers.WriterPlan, report: writers.WriteReport,
    ) -> tuple[dict[str, IndexDocument], set[str]]:
        """Every indexable file (S-11) as an IndexDocument, plus files that couldn't be read."""
        folder_lines = {f.folder: _one_line(f.summary) for f in report.state.folders}
        entity_paths = {e.identity: e.path for e in report.state.entities}
        links = {f.identity: f.links for f in plan.files}
        sources = set(snap.sources)
        docs: dict[str, IndexDocument] = {}
        unreadable: set[str] = set()

        def targets(source: str) -> tuple[str, ...]:
            return tuple(
                entity_paths[i] for i in links.get(f"companion:{source}", ()) if i in entity_paths
            )

        def add(file: str, **fields: Any) -> None:
            path = self.root / file
            try:
                if path.is_symlink() or not path.is_file():
                    return
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                unreadable.add(file)
                self.issue(fields.get("source_file") or file, "index", exc)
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
        plan: writers.WriterPlan, report: writers.WriteReport,
    ) -> bool:
        index_dir = self.vault / "index"
        record_path = self.vault / "indexed.json"
        record: dict[str, str] = {}
        if index_dir.is_dir() and record_path.is_file():
            try:
                data = json.loads(record_path.read_text(encoding="utf-8"))
                if data.get("version") == _RECORD_VERSION and isinstance(data.get("files"), dict):
                    record = {str(k): str(v) for k, v in data["files"].items()}
            except (OSError, ValueError):
                record = {}
        docs, unreadable = self.documents(snap, manifest, plan, report)
        digests = {f: _sha(d.model_dump_json().encode("utf-8")) for f, d in docs.items()}
        for file in unreadable:  # keep what the index holds for it
            if file in record:
                digests[file] = record[file]
        changed = [docs[f] for f in sorted(docs) if record.get(f) != digests[f]]
        deleted = sorted(f for f in record if f not in digests)
        if changed or deleted:
            components = self.components
            try:
                with components.models.embedding() as profile:
                    try:
                        index = components.open_index(index_dir, profile)
                    except IndexCompatibilityError:
                        self._wipe(index_dir)
                        changed, deleted = [docs[f] for f in sorted(docs)], []
                        index = components.open_index(index_dir, profile)
                    try:
                        index.update(changed, deleted)
                    finally:
                        index.close()
            except Exception as exc:  # noqa: BLE001
                self.guard(exc)
                self.issues.append(SyncIssue(path="", step="index", message=str(exc)[:500]))
                return False
        self.vault.mkdir(parents=True, exist_ok=True)
        temp = record_path.with_name(f".indexed.{uuid.uuid4().hex}.tmp")
        temp.write_text(
            json.dumps({"version": _RECORD_VERSION, "files": digests}, sort_keys=True), encoding="utf-8"
        )
        os.replace(temp, record_path)
        return True

    def _wipe(self, index_dir: Path) -> None:
        resolved = index_dir.resolve()
        if resolved.parent != self.vault.resolve() or resolved.name != "index":
            raise ArchivistError(f"refusing to remove unexpected index path {index_dir}")
        shutil.rmtree(resolved, ignore_errors=True)

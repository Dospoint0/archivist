"""Index (docs/contracts/index.md, P-91 to P-94).

Keyword (BM25), vector and explicit-link graph storage for the vault, built on
the full txtai package (D29, D49). The embedding model is injected as an
`EmbeddingProfile` (S-12); this module never loads or downloads a model.

txtai adapter (the smallest that fits, P-94):

* Vectors use txtai's own ``method: "external"`` vectors with a ``transform``
  closure that calls ``profile.embed``. The closure cannot be serialised, so it
  is dropped from the saved ``config.json`` and passed again as a config
  override on load (``Embeddings.load(path, config={"transform": ...})``).
* Keyword search is txtai's BM25 scoring with a terms database; dense search is
  txtai's exact ``numpy`` ANN backend; ``Embeddings.search`` fuses both
  (convex combination of normalised scores). Content storage is disabled;
  chunk records live in the graph below.
* The graph is a standalone txtai ``networkx`` Graph with one node per indexed
  file. Node attributes hold the typed document and its chunks as JSON; edges
  are the explicit wikilinks only (no similarity edges, IDX-6).
* txtai writes ``.npy`` spool files with ``tempfile`` and SQLite may spill
  private temporary databases; both are pointed at ``<data_dir>/tmp`` while a
  txtai call runs, so nothing is written outside ``data_dir``.
* ``onnxruntime`` (pulled in by txtai's ONNX model support) is hidden while
  txtai imports: its import writes telemetry files under the user cache and a
  ``.ses`` file in the temp dir, and the index never runs an ONNX model.
* ``import txtai`` imports ``llama_cpp`` unconditionally. The CUDA 12 runtime
  it needs is preloaded from pip wheels (`archivist._cuda`, P-127). If the
  native library still cannot load, llama-cpp-python raises ``RuntimeError``,
  which txtai does not catch (it only tolerates ``ImportError``); txtai is then
  imported with ``llama_cpp`` masked so txtai takes its own "not installed"
  path. The mask is removed right after, so later importers see the real error.
  txtai is imported lazily, inside the data_dir scratch scope, because torch
  creates a ``torchinductor_<user>`` folder under the temp dir on import.

Persistence (P-93): each successful `update` writes a complete new generation
directory ``<data_dir>/gen-<hex>/`` (txtai embeddings + graph) and then
atomically replaces ``<data_dir>/index.json``, which records the index format
version, the embedding profile ID and the live generation. A failed update
leaves the published state and the open index untouched.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import threading
import unicodedata
import uuid
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, field_validator

from archivist._cuda import preload_cuda12
from archivist.errors import IndexCompatibilityError
from archivist.generated import WARNING
from archivist.types import Location

# CUDA 12 runtime from pip wheels, before txtai (lazily) imports llama_cpp (P-127).
preload_cuda12()

__all__ = [
    "FORMAT_VERSION",
    "EmbeddingProfile",
    "IndexDocument",
    "IndexHit",
    "IndexedChunk",
    "VaultIndex",
    "chunk_document",
    "open_index",
]

FORMAT = "archivist-index"
FORMAT_VERSION = 1

_MODEL_CONFIG = ConfigDict(strict=True, frozen=True, extra="forbid")
_POINTER = "index.json"
_GEN_PREFIX = "gen-"
_GEN_RE = re.compile(r"gen-[0-9a-f]{32}")


# --- typed objects ------------------------------------------------------------


def _check_path(path: str) -> str:
    """Vault-relative `/` path per common.md P-3 (NFC, no `.`/`..`/empty parts)."""
    path = unicodedata.normalize("NFC", path)
    if path == "" or "\0" in path or path.startswith("/"):
        raise ValueError(f"not a normalised vault-relative file path: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise ValueError(f"not a normalised vault-relative file path: {path!r}")
    return path


class IndexDocument(BaseModel):
    """One indexable file as text (S-11); the engine reads and filters files."""

    model_config = _MODEL_CONFIG

    file: str
    kind: Literal["note", "companion", "entity", "folder_summary"]
    text: str
    folder_summary: str = ""
    source_file: str | None = None
    marker_kind: Literal["markdown", "page", "timestamp"] = "markdown"
    targets: tuple[str, ...] = ()

    @field_validator("file")
    @classmethod
    def _valid_file(cls, value: str) -> str:
        return _check_path(value)

    @field_validator("source_file")
    @classmethod
    def _valid_source(cls, value: str | None) -> str | None:
        return None if value is None else _check_path(value)

    @field_validator("folder_summary")
    @classmethod
    def _one_line(cls, value: str) -> str:
        if "\n" in value or "\r" in value:
            raise ValueError("folder_summary must be a single line")
        return value

    @field_validator("targets")
    @classmethod
    def _valid_targets(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        # Path lists are sorted without duplicates (common.md P-3).
        return tuple(sorted({_check_path(target) for target in value}))


class IndexedChunk(BaseModel):
    """A contiguous passage of one file; `text` is raw, `prepared` is what is indexed."""

    model_config = _MODEL_CONFIG

    id: str
    file: str
    location: Location
    text: str
    prepared: str

    @field_validator("file")
    @classmethod
    def _valid_file(cls, value: str) -> str:
        return _check_path(value)


class IndexHit(BaseModel):
    model_config = _MODEL_CONFIG

    chunk: IndexedChunk
    score: float
    document: IndexDocument


@runtime_checkable
class EmbeddingProfile(Protocol):
    """Resident embedding model (llama.cpp GGUF in production, fakes in tests)."""

    profile_id: str
    input_limit: int
    prefix_headroom: int

    def count_tokens(self, prepared: str) -> int: ...

    def embed(self, text: Sequence[str]) -> Sequence[Sequence[float]]: ...


def _check_profile(profile: EmbeddingProfile) -> None:
    profile_id = getattr(profile, "profile_id", None)
    limit = getattr(profile, "input_limit", None)
    headroom = getattr(profile, "prefix_headroom", None)
    if not isinstance(profile_id, str) or not profile_id:
        raise ValueError("embedding profile needs a non-empty string profile_id")
    if type(limit) is not int or type(headroom) is not int:
        raise ValueError("embedding profile input_limit and prefix_headroom must be int")
    if headroom < 0 or limit - headroom < 1:
        raise ValueError(
            f"embedding profile leaves no room for a chunk body: input_limit={limit}, "
            f"prefix_headroom={headroom}"
        )


# --- chunking (P-91, P-92) -------------------------------------------------------

_HEADING_RE = re.compile(r" {0,3}(#{1,6})[ \t]+(.*?)[ \t]*")
_CLOSING_HASHES_RE = re.compile(r"(?:^|[ \t]+)#+$")
_FENCE_RE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")
_PAGE_RE = re.compile(r"## Page ([1-9][0-9]*)[ \t]*")
_TIME_RE = re.compile(r"\[([0-9]{2}):([0-5][0-9]):([0-5][0-9])\](?=[ \t]|$)")
_EMPTY = Location()


def _lines(text: str, start: int) -> Iterator[tuple[int, int, str]]:
    """Yield (line start, next line start, line without EOL) from offset `start`."""
    pos = start
    while pos < len(text):
        newline = text.find("\n", pos)
        end = len(text) if newline < 0 else newline + 1
        yield pos, end, text[pos:end].rstrip("\r\n")
        pos = end


def _body_start(text: str) -> int:
    """Offset after a closed leading YAML frontmatter and the D58 warning below it."""
    start = 1 if text.startswith("\ufeff") else 0
    lines = _lines(text, start)
    first = next(lines, None)
    if first is None or first[2].rstrip() != "---":
        return start
    for _, end, line in lines:
        if line.rstrip() == "---":
            warning = next(lines, None)
            if warning is not None and warning[2].rstrip() == WARNING:
                return warning[1]
            return end
    return start  # not closed: not frontmatter


def _spans(doc: IndexDocument) -> list[tuple[Location, int, int]]:
    """Split the body into (location, start, end) spans that never cross markers."""
    text = doc.text
    spans: list[tuple[Location, int, int]] = []
    location, span_start = _EMPTY, _body_start(text)
    fence: tuple[str, int] | None = None
    for start, end, line in _lines(text, span_start):
        new: tuple[Location, int] | None = None
        if doc.marker_kind == "markdown":
            if fence is not None:
                closing = _FENCE_RE.fullmatch(line)
                if (
                    closing
                    and closing.group(1)[0] == fence[0]
                    and len(closing.group(1)) >= fence[1]
                    and not closing.group(2).strip()
                ):
                    fence = None
                continue
            opening = _FENCE_RE.fullmatch(line)
            if opening and not (opening.group(1)[0] == "`" and "`" in opening.group(2)):
                fence = (opening.group(1)[0], len(opening.group(1)))
                continue
            heading = _HEADING_RE.fullmatch(line)
            if heading:
                title = _CLOSING_HASHES_RE.sub("", heading.group(2)).strip()
                new = (Location(heading=title) if title else _EMPTY, start)
        elif doc.marker_kind == "page":
            page = _PAGE_RE.fullmatch(line)
            if page:  # the delimiter line is not part of the passage
                new = (Location(page=int(page.group(1))), end)
        else:
            stamp = _TIME_RE.match(line)
            if stamp:  # keep the speech that follows the timestamp
                new = (Location(timestamp=stamp.group(0)[1:-1]), start + stamp.end())
        if new is not None:
            spans.append((location, span_start, start))
            location, span_start = new
    spans.append((location, span_start, len(text)))
    return spans


def _prefix(doc: IndexDocument, profile: EmbeddingProfile) -> str:
    """Contextual prefix `"{file} | {folder} | {folder_summary}\\n"` within headroom."""
    folder = doc.file.rpartition("/")[0]
    head = f"{doc.file} | {folder} | {doc.folder_summary}"
    budget = profile.prefix_headroom
    if profile.count_tokens(head + "\n") <= budget:
        return head + "\n"
    if profile.count_tokens("\n") > budget:
        return ""
    low, high = 0, len(head)  # head[:low] fits, head[:high] does not
    while high - low > 1:
        mid = (low + high) // 2
        if profile.count_tokens(head[:mid] + "\n") <= budget:
            low = mid
        else:
            high = mid
    return head[:low] + "\n" if low else ""


def _split(span: str, prefix: str, profile: EmbeddingProfile) -> list[str]:
    """Contiguous, non-overlapping pieces of `span` that each fit the profile."""
    body_limit = profile.input_limit - profile.prefix_headroom

    def fits(body: str) -> bool:
        return (
            profile.count_tokens(body) <= body_limit
            and profile.count_tokens(prefix + body) <= profile.input_limit
        )

    pieces: list[str] = []
    pos, n = 0, len(span)
    while True:
        while pos < n and span[pos].isspace():
            pos += 1
        if pos >= n:
            return pieces
        # Exponential then binary search for the longest fitting end.
        good, step, bad = pos, 64, None
        while True:
            end = min(pos + step, n)
            if fits(span[pos:end]):
                good = end
                if end == n:
                    break
                step *= 2
            else:
                bad = end
                break
        if bad is not None:
            while bad - good > 1:
                mid = (good + bad) // 2
                if fits(span[pos:mid]):
                    good = mid
                else:
                    bad = mid
        if good == pos:
            raise ValueError(
                f"embedding profile {profile.profile_id!r} cannot fit even one "
                f"character of {span[pos]!r} in a chunk"
            )
        end = good
        if end < n and not span[end].isspace() and not span[end - 1].isspace():
            # Mid-word: prefer the last whitespace inside the fitting window.
            cut = max(
                (i for i in range(end - 1, pos, -1) if span[i].isspace()), default=None
            )
            if cut is not None and fits(span[pos:cut].rstrip()):
                end = cut
        body = span[pos:end].rstrip()
        if not fits(body):  # non-monotonic tokenizer: fall back to the verified window
            body, end = span[pos:good], good
        pieces.append(body)
        pos = end


def _chunk_id(file: str, ordinal: int) -> str:
    # A file path never contains NUL, so the separator is unambiguous.
    return hashlib.sha256(f"{file}\0{ordinal}".encode("utf-8")).hexdigest()


def chunk_document(doc: IndexDocument, profile: EmbeddingProfile) -> tuple[IndexedChunk, ...]:
    """Location-aware, contiguous chunks of `doc` sized for `profile` (P-91, P-92)."""
    if not isinstance(doc, IndexDocument):
        raise TypeError(f"expected IndexDocument, got {type(doc).__name__}")
    _check_profile(profile)
    prefix = _prefix(doc, profile)
    chunks: list[IndexedChunk] = []
    for location, start, end in _spans(doc):
        for body in _split(doc.text[start:end], prefix, profile):
            chunks.append(
                IndexedChunk(
                    id=_chunk_id(doc.file, len(chunks)),
                    file=doc.file,
                    location=location,
                    text=body,
                    prepared=prefix + body,
                )
            )
    return tuple(chunks)


def _query_text(question: str, profile: EmbeddingProfile) -> str:
    """The question, without a note prefix, cut to the profile's input limit."""
    question = question.strip()
    if profile.count_tokens(question) <= profile.input_limit:
        return question
    low, high = 0, len(question)
    while high - low > 1:
        mid = (low + high) // 2
        if profile.count_tokens(question[:mid]) <= profile.input_limit:
            low = mid
        else:
            high = mid
    return question[:low].rstrip()


# --- txtai adapter ------------------------------------------------------------

_TEMP_LOCK = threading.RLock()
_TXTAI: Any = None


@contextlib.contextmanager
def _scratch(data_dir: Path) -> Iterator[None]:
    """Point Python tempfile and SQLite temp files at `<data_dir>/tmp` for a txtai call."""
    tmp = data_dir / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    with _TEMP_LOCK:
        old_tempdir = tempfile.tempdir
        pragma = sqlite3.connect(":memory:")
        try:
            row = pragma.execute("PRAGMA temp_store_directory").fetchone()
            old_sqlite = row[0] if row else ""
            pragma.execute(f"PRAGMA temp_store_directory = '{_sql_quote(str(tmp))}'")
            tempfile.tempdir = str(tmp)
            yield
        finally:
            tempfile.tempdir = old_tempdir
            pragma.execute(f"PRAGMA temp_store_directory = '{_sql_quote(old_sqlite)}'")
            pragma.close()


def _sql_quote(value: str) -> str:
    return value.replace("'", "''")


def _txtai() -> Any:
    """Import txtai with unneeded optional native packages masked (see module docstring).

    * ``onnxruntime``: txtai's ONNX model support imports it at package import.
      Importing onnxruntime writes a telemetry device ID and SQLite database
      under ``$XDG_CACHE_HOME/Microsoft/DeveloperTools`` and a ``.ses`` file in
      the temp dir, i.e. outside ``data_dir``. The index never runs an ONNX
      model, so it is hidden while txtai imports (txtai treats it as absent).
    * ``llama_cpp``: masked only if it is installed but its native library
      cannot load (txtai only tolerates ``ImportError``).

    Masks are removed afterwards, so other modules still import these normally.
    """
    global _TXTAI
    if _TXTAI is None:
        masked: list[str] = []
        if "txtai" not in sys.modules:
            if "onnxruntime" not in sys.modules:
                masked.append("onnxruntime")
            if "llama_cpp" not in sys.modules:
                try:
                    import llama_cpp  # noqa: F401  (txtai imports it unconditionally)
                except ImportError:
                    pass
                except Exception:  # native library missing
                    if sys.modules.get("llama_cpp") is None:
                        masked.append("llama_cpp")
            for name in masked:
                sys.modules[name] = None  # type: ignore[assignment]
        try:
            import txtai.embeddings
            import txtai.graph
        finally:
            for name in masked:
                if name in sys.modules and sys.modules[name] is None:
                    del sys.modules[name]
        _TXTAI = txtai
    return _TXTAI


def _transform(profile: EmbeddingProfile):  # noqa: ANN202 - txtai wants a plain function
    import numpy as np

    def transform(texts: Sequence[str]) -> Any:
        texts = list(texts)
        vectors = np.asarray(profile.embed(texts), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts) or vectors.shape[1] < 1:
            raise ValueError(
                f"embedding profile returned shape {vectors.shape} for {len(texts)} texts"
            )
        if not np.all(np.isfinite(vectors)) or np.any(~vectors.any(axis=1)):
            raise ValueError("embedding profile returned a zero or non-finite vector")
        return vectors

    return transform


def _embeddings_config(profile: EmbeddingProfile) -> dict[str, Any]:
    return {
        "method": "external",
        "transform": _transform(profile),
        "backend": "numpy",
        "content": False,
        "scoring": {"method": "bm25", "terms": True, "normalize": True},
    }


def _save_embeddings(embeddings: Any, path: Path) -> None:
    transform = embeddings.config.pop("transform", None)
    try:
        embeddings.save(str(path))
    finally:
        embeddings.config["transform"] = transform


def _new_graph() -> Any:
    graph = _txtai().graph.GraphFactory.create({"backend": "networkx"})
    graph.initialize()
    return graph


# --- persistence --------------------------------------------------------------


def _fsync_dir(path: Path) -> None:
    with contextlib.suppress(OSError):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _write_pointer(data_dir: Path, record: dict[str, Any]) -> None:
    temp = data_dir / f".{_POINTER}.{uuid.uuid4().hex}.tmp"
    try:
        with open(temp, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(record, handle, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, data_dir / _POINTER)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    _fsync_dir(data_dir)


def _read_pointer(data_dir: Path, profile: EmbeddingProfile) -> dict[str, Any] | None:
    path = data_dir / _POINTER
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise IndexCompatibilityError(f"cannot read {path}: {exc}") from exc
    try:
        record = json.loads(raw)
    except ValueError as exc:
        raise IndexCompatibilityError(f"index state {path} is not valid JSON") from exc
    if not isinstance(record, dict) or record.get("format") != FORMAT:
        raise IndexCompatibilityError(f"{path} is not an Archivist index")
    if record.get("version") != FORMAT_VERSION:
        raise IndexCompatibilityError(
            f"index format version {record.get('version')!r} is not supported "
            f"(expected {FORMAT_VERSION}); rebuild the index"
        )
    if record.get("embedding_profile") != profile.profile_id:
        raise IndexCompatibilityError(
            f"index was built with embedding profile {record.get('embedding_profile')!r}, "
            f"not {profile.profile_id!r}; rebuild the index"
        )
    generation = record.get("generation")
    if not isinstance(generation, str) or not _GEN_RE.fullmatch(generation):
        raise IndexCompatibilityError(f"{path} names no valid generation")
    return record


class _Entry:
    __slots__ = ("chunks", "document")

    def __init__(self, document: IndexDocument, chunks: tuple[IndexedChunk, ...]) -> None:
        self.document = document
        self.chunks = chunks


def _graph_entries(graph: Any) -> dict[str, _Entry]:
    entries: dict[str, _Entry] = {}
    for node, attrs in graph.scan(data=True):
        document = IndexDocument.model_validate_json(attrs["document"])
        chunks = tuple(IndexedChunk.model_validate_json(c) for c in json.loads(attrs["chunks"]))
        if document.file != node or any(c.file != node for c in chunks):
            raise ValueError(f"graph node {node!r} does not match its records")
        entries[node] = _Entry(document, chunks)
    return entries


def _build_graph(entries: dict[str, _Entry]) -> Any:
    graph = _new_graph()
    for file in sorted(entries):
        entry = entries[file]
        graph.addnode(
            file,
            document=entry.document.model_dump_json(),
            chunks=json.dumps([c.model_dump_json() for c in entry.chunks]),
        )
    for file in sorted(entries):
        for target in entries[file].document.targets:
            if target != file and target in entries:
                graph.addedge(file, target)
    return graph


# --- the index ----------------------------------------------------------------


class VaultIndex:
    """Open index under one app-data directory; create it with `open_index`."""

    def __init__(
        self,
        data_dir: Path,
        profile: EmbeddingProfile,
        record: dict[str, Any] | None,
    ) -> None:
        self._data_dir = data_dir
        self._profile = profile
        self._lock = threading.RLock()
        self._closed = False
        self._generation: str | None = None
        self._embeddings: Any = None
        self._graph: Any = None
        self._entries: dict[str, _Entry] = {}
        self._by_id: dict[str, IndexedChunk] = {}
        if record is not None:
            self._load(record)

    # internal ---------------------------------------------------------------

    def _load(self, record: dict[str, Any]) -> None:
        folder = self._data_dir / record["generation"]
        embeddings = graph = None
        try:
            with _scratch(self._data_dir):
                txtai = _txtai()
                graph = txtai.graph.GraphFactory.create({"backend": "networkx"})
                graph.load(str(folder / "graph"))
                entries = _graph_entries(graph)
                if any(entry.chunks for entry in entries.values()):
                    embeddings = txtai.embeddings.Embeddings()
                    embeddings.load(
                        str(folder / "embeddings"),
                        config={"transform": _transform(self._profile)},
                    )
        except Exception as exc:  # any unreadable persisted state means "rebuild"
            if embeddings is not None:
                embeddings.close()
            raise IndexCompatibilityError(
                f"index generation {folder} is unreadable ({type(exc).__name__}: {exc}); "
                "rebuild the index"
            ) from exc
        self._install(record["generation"], embeddings, graph, entries)

    def _install(
        self, generation: str | None, embeddings: Any, graph: Any, entries: dict[str, _Entry]
    ) -> None:
        self._generation, self._embeddings, self._graph = generation, embeddings, graph
        self._entries = entries
        self._by_id = {c.id: c for entry in entries.values() for c in entry.chunks}

    def _check_open(self) -> None:
        if self._closed:
            raise ValueError("operation on a closed VaultIndex")

    def _stage_embeddings(
        self,
        stage: Path,
        staged: dict[str, _Entry],
        removed: list[str],
        added: list[tuple[str, str, None]],
        live: int,
    ) -> Any:
        """New txtai embeddings for the staged generation, or None when empty."""
        txtai = _txtai()
        if live == 0:
            return None
        old = self._embeddings
        offset = old.config.get("offset", 0) if old is not None else 0
        survivors = live - len(added)
        # Rebuild from scratch when there is nothing to keep or deleted rows
        # (txtai keeps them as zero vectors) would outnumber live ones.
        if old is None or survivors == 0 or offset + len(added) - live > live:
            rows = [
                (c.id, c.prepared, None)
                for file in sorted(staged)
                for c in staged[file].chunks
            ]
            embeddings = txtai.embeddings.Embeddings(_embeddings_config(self._profile))
            embeddings.index(rows)
        else:
            assert self._generation is not None
            shutil.copytree(
                self._data_dir / self._generation / "embeddings", stage / "embeddings"
            )
            embeddings = txtai.embeddings.Embeddings()
            embeddings.load(
                str(stage / "embeddings"), config={"transform": _transform(self._profile)}
            )
            if removed:
                embeddings.delete(removed)
            if added:
                embeddings.upsert(added)
        _save_embeddings(embeddings, stage / "embeddings")
        return embeddings

    def _cleanup(self) -> None:
        """Remove superseded generations and stray temp files (single writer)."""
        with contextlib.suppress(OSError):
            for child in self._data_dir.iterdir():
                if child.name.startswith(_GEN_PREFIX) and child.name != self._generation:
                    shutil.rmtree(child, ignore_errors=True)
                elif child.name.startswith(f".{_POINTER}.") and child.name.endswith(".tmp"):
                    child.unlink(missing_ok=True)

    # public -------------------------------------------------------------------

    def update(self, changed: Sequence[IndexDocument], deleted: Sequence[str]) -> None:
        """Replace the data of `changed` files, drop `deleted` ones, then persist."""
        changed = tuple(changed)
        deleted = tuple(deleted)
        for doc in changed:
            if not isinstance(doc, IndexDocument):
                raise TypeError(f"changed holds {type(doc).__name__}, not IndexDocument")
        for file in deleted:
            if not isinstance(file, str):
                raise TypeError(f"deleted holds {type(file).__name__}, not str")
        changed_files = [doc.file for doc in changed]
        if len(set(changed_files)) != len(changed_files):
            raise ValueError("changed documents name the same file more than once")
        deleted_files = sorted({_check_path(file) for file in deleted})
        overlap = set(changed_files) & set(deleted_files)
        if overlap:
            raise ValueError(f"files both changed and deleted: {sorted(overlap)}")
        with self._lock:
            self._check_open()
            current = self._entries
            # Unchanged documents (same profile => same chunks) need no work.
            todo = sorted(
                (doc for doc in changed if doc.file not in current or current[doc.file].document != doc),
                key=lambda doc: doc.file,
            )
            gone = [file for file in deleted_files if file in current]
            if not todo and not gone:
                return
            fresh = {doc.file: _Entry(doc, chunk_document(doc, self._profile)) for doc in todo}
            staged = {f: e for f, e in current.items() if f not in fresh and f not in gone}
            staged.update(fresh)
            removed = sorted(
                c.id for f in [*fresh, *gone] if f in current for c in current[f].chunks
            )
            added = [(c.id, c.prepared, None) for f in sorted(fresh) for c in fresh[f].chunks]
            live = sum(len(entry.chunks) for entry in staged.values())

            self._data_dir.mkdir(parents=True, exist_ok=True)
            generation = f"{_GEN_PREFIX}{uuid.uuid4().hex}"
            stage = self._data_dir / generation
            embeddings = graph = None
            try:
                stage.mkdir()
                with _scratch(self._data_dir):
                    embeddings = self._stage_embeddings(stage, staged, removed, added, live)
                    graph = _build_graph(staged)
                    graph.save(str(stage / "graph"))
                _fsync_dir(stage)
                _write_pointer(
                    self._data_dir,
                    {
                        "format": FORMAT,
                        "version": FORMAT_VERSION,
                        "embedding_profile": self._profile.profile_id,
                        "generation": generation,
                        "txtai": getattr(_txtai(), "__version__", "unknown"),
                        "files": len(staged),
                        "chunks": live,
                    },
                )
            except BaseException:
                if embeddings is not None:
                    embeddings.close()
                shutil.rmtree(stage, ignore_errors=True)
                raise
            old_embeddings, old_graph = self._embeddings, self._graph
            self._install(generation, embeddings, graph, staged)
            if old_embeddings is not None:
                old_embeddings.close()
            if old_graph is not None:
                old_graph.close()
            self._cleanup()

    def hybrid(self, question: str, *, limit: int) -> tuple[IndexHit, ...]:
        """Keyword + vector hits from txtai, best first, ties by chunk ID."""
        if not isinstance(question, str):
            raise TypeError("question must be a str")
        if type(limit) is not int or limit < 0:
            raise ValueError(f"limit must be a non-negative int, got {limit!r}")
        with self._lock:
            self._check_open()
            query = _query_text(question, self._profile)
            if limit == 0 or not query or self._embeddings is None or not self._by_id:
                return ()
            with _scratch(self._data_dir):
                # Ask for every candidate so ties at the cut are ordered by ID.
                results = self._embeddings.search(query, limit=len(self._by_id))
            scored = sorted(
                ((float(score), uid) for uid, score in results if uid in self._by_id),
                key=lambda item: (-item[0], item[1]),
            )
            hits = []
            for score, uid in scored[:limit]:
                chunk = self._by_id[uid]
                hits.append(
                    IndexHit(chunk=chunk, score=score, document=self._entries[chunk.file].document)
                )
            return tuple(hits)

    def neighbors(self, files: Sequence[str]) -> tuple[str, ...]:
        """Indexed files linked to any of `files` (explicit links, either direction)."""
        if isinstance(files, str):
            raise TypeError("files must be a sequence of paths, not a str")
        with self._lock:
            self._check_open()
            found: set[str] = set()
            if self._graph is None:
                return ()
            for file in set(files):
                if self._graph.hasnode(file):
                    found.update(self._graph.edges(file) or ())
            return tuple(sorted(found))

    def chunks_for(self, files: Sequence[str]) -> tuple[IndexHit, ...]:
        """All chunks of `files` with score 0, by file then ordinal."""
        if isinstance(files, str):
            raise TypeError("files must be a sequence of paths, not a str")
        with self._lock:
            self._check_open()
            hits = []
            for file in sorted(set(files)):
                entry = self._entries.get(file)
                if entry is None:
                    continue
                hits.extend(
                    IndexHit(chunk=chunk, score=0.0, document=entry.document)
                    for chunk in entry.chunks
                )
            return tuple(hits)

    def close(self) -> None:
        """Release txtai resources; further calls except `close` raise ValueError."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._embeddings is not None:
                self._embeddings.close()
            if self._graph is not None:
                self._graph.close()
            self._install(None, None, None, {})

    def __enter__(self) -> VaultIndex:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def open_index(data_dir: Path, profile: EmbeddingProfile) -> VaultIndex:
    """Open (or start empty) the index stored under the app-data `data_dir` (D22).

    Raises IndexCompatibilityError when stored state has another format version
    or embedding profile ID, or cannot be read; the engine then rebuilds.
    Nothing is written until the first `update`.
    """
    _check_profile(profile)
    data_dir = Path(data_dir).absolute()
    if data_dir.exists() and not data_dir.is_dir():
        raise NotADirectoryError(f"index data_dir is not a directory: {data_dir}")
    record = _read_pointer(data_dir, profile)
    return VaultIndex(data_dir, profile, record)

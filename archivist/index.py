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
* txtai's vector spool and unpublished SQLite databases use a private
  directory in the staged generation. SQLite temp stores are in memory per
  connection; neither adapter changes process-wide tempfile or SQLite state.
* txtai's eager imports require one-time runtime setup: disable ONNX Runtime
  telemetry, give TorchInductor a stable application-owned cache path, and
  preload the CUDA 12 runtime from pip wheels (`archivist._cuda`, P-127).
  No dependency is masked and this configuration is never swapped per call.

Persistence (P-93): each successful `update` writes a complete new generation
directory ``<data_dir>/gen-<hex>/`` (txtai embeddings + graph) and then
atomically replaces ``<data_dir>/index.json``, which records the index format
version, the embedding profile ID and the live generation. A failed update
before publication leaves the published state and the open index untouched.
After an atomic replacement, a directory fsync error leaves both generations
on disk and the open index follows the visible pointer.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import re
import shutil
import sqlite3
import stat
import tempfile
import threading
import unicodedata
import uuid
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from pathlib import Path
from types import FunctionType, SimpleNamespace
from typing import Any, BinaryIO, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, field_validator

from archivist._cuda import preload_cuda12
from archivist._dependencies import disable_onnx_telemetry
from archivist.errors import ArchivistError, IndexCompatibilityError
from archivist.generated import WARNING
from archivist.types import Location

__all__ = [
    "FORMAT_VERSION",
    "EmbeddingProfile",
    "IndexDocument",
    "IndexHit",
    "IndexedChunk",
    "VaultIndex",
    "chunk_document",
    "initialize_index_runtime",
    "open_index",
    "published_index_marker",
    "rebuild_index",
]

FORMAT = "archivist-index"
FORMAT_VERSION = 2

_MODEL_CONFIG = ConfigDict(strict=True, frozen=True, extra="forbid")
_POINTER = "index.json"
_LOCK_FILE = "index.lock"
_GEN_PREFIX = "gen-"
_GEN_RE = re.compile(r"gen-[0-9a-f]{32}")
_EMBEDDING_FILES = ("config.json", "embeddings", "ids", "scoring", "scoring.terms")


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
    """Resident embedding model (llama.cpp GGUF in production, fakes in tests).

    Profiles may additionally implement ``count_query_tokens(str) -> int``
    and ``embed_query(str) -> Sequence[float]`` for query-specific instructions.
    Both receive a question without any Index prefix.
    """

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
    count = getattr(profile, "count_query_tokens", profile.count_tokens)
    if count(question) <= profile.input_limit:
        return question
    low, high = 0, len(question)
    fitted = ""
    while high - low > 1:
        mid = (low + high) // 2
        candidate = question[:mid].rstrip()
        if count(candidate) <= profile.input_limit:
            low, fitted = mid, candidate
        else:
            high = mid
    return fitted


# --- txtai adapter ------------------------------------------------------------

_IMPORT_LOCK = threading.Lock()
_TXTAI: Any = None
_RUNTIME_CACHE: Path | None = None


def initialize_index_runtime(cache_dir: Path) -> None:
    """Initialize txtai before engine workers use it.

    Pass a stable, absolute application-owned directory, outside any vault
    that may be rebuilt. This is process startup configuration, not a
    per-index override. Standalone callers can also let their first actual
    index operation bootstrap the runtime inside its data directory.
    """
    with _IMPORT_LOCK:
        _import_txtai(Path(cache_dir))


def _import_txtai(cache_dir: Path) -> Any:
    """Called with _IMPORT_LOCK held; leave dependency settings in place."""
    global _TXTAI, _RUNTIME_CACHE
    if _RUNTIME_CACHE is not None and cache_dir != _RUNTIME_CACHE:
        raise ArchivistError(f"Index runtime cache is already configured at {_RUNTIME_CACHE}")
    if _TXTAI is not None:
        return _TXTAI

    # Reject redirecting the implicit cache outside its nominated physical path.
    if not cache_dir.is_absolute() or cache_dir.resolve() != cache_dir:
        raise ArchivistError(f"Index runtime cache must be an absolute, non-symlink path: {cache_dir}")
    variable = "TORCHINDUCTOR_CACHE_DIR"
    configured = os.environ.get(variable)
    if configured is not None and configured != str(cache_dir):
        raise ArchivistError(f"{variable} must point to the Index runtime cache {cache_dir}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not os.access(cache_dir, os.W_OK | os.X_OK):
        raise ArchivistError(f"Index runtime cache must be writable: {cache_dir}")
    os.environ.setdefault(variable, str(cache_dir))
    disable_onnx_telemetry()
    _RUNTIME_CACHE = cache_dir
    preload_cuda12()

    import txtai.embeddings
    import txtai.graph

    _TXTAI = txtai
    return txtai


def _txtai(data_dir: Path) -> Any:
    with _IMPORT_LOCK:
        if _TXTAI is None:
            return _import_txtai(_RUNTIME_CACHE or data_dir / "tmp" / "torchinductor")
        return _TXTAI


def _rebind(method: Callable[..., Any], **overrides: Any) -> Callable[..., Any]:
    """Keep a txtai implementation but bind its extension points locally."""
    return FunctionType(
        method.__code__, {**method.__globals__, **overrides}, method.__name__,
        method.__defaults__, method.__closure__,
    )


def _new_embeddings(
    txtai: Any,
    profile: EmbeddingProfile,
    config: dict[str, Any] | None = None,
    *,
    scratch: Path | None = None,
) -> Any:
    base = txtai.embeddings.Embeddings
    embed_query = getattr(profile, "embed_query", None)
    query_transform = (
        _validated_transform(lambda texts: [embed_query(text) for text in texts])
        if embed_query is not None else None
    )

    class Embeddings(base):
        def createscoring(self) -> Any:
            scoring = super().createscoring()
            if scoring is not None and scoring.terms is not None:
                scoring.terms.connect = connect_terms
            return scoring

        def load_generation(self, folder: Path, trusted: dict[str, Any]) -> None:
            # This format only stores NumPy, BM25 and ids. Don't call the
            # generic loader, which deserializes config and resolves plugins.
            self.config = trusted
            self.ann = self.createann()
            self.ann.load(str(folder / "embeddings"))
            serializer = txtai.serialize.SerializeFactory.create()
            self.ids = self.createids(serializer.load(str(folder / "ids")))
            self.scoring = self.createscoring()

            # BM25.load (TFIDF.load) reconstructs Terms and ordinarily loses
            # the instance connector. Keep its algorithm, provide a local
            # Terms constructor, and allow MessagePack only (no pickle fallback).
            omitted = {"config", "terms", "tokenizer", "normalizer"}
            fields = self.scoring.__dict__.keys() - omitted

            def load_scoring(path: str) -> dict[str, Any]:
                state = serializer.load(path)
                if not isinstance(state, dict) or state.keys() != fields:
                    raise ValueError("incompatible txtai BM25 state")
                return state

            def terms(*args: Any) -> Any:
                index = txtai.scoring.Terms(*args)
                index.connect = connect_terms
                return index

            load = _rebind(
                type(self.scoring).load,
                Serializer=SimpleNamespace(load=load_scoring),
                Terms=terms,
            )
            load(self.scoring, str(folder / "scoring"))
            self.model = self.loadvectors()

        def loadvectors(self) -> Any:
            model = super().loadvectors()
            if model is not None and scratch is not None:
                model.spool = lambda checkpoint, vectorsid: tempfile.NamedTemporaryFile(
                    dir=scratch, mode="wb", suffix=".npy", delete=False
                )
            if model is not None and query_transform is not None:
                encode = model.encode

                def encode_category(data: Sequence[str], category: str | None = None) -> Any:
                    # txtai's external encoder doesn't pass its category to
                    # the transform; keep BM25 input independent of embedding prefixes.
                    return query_transform(data) if category == "query" else encode(data, category)

                model.encode = encode_category
            return model

    def connect_terms(path: str = "") -> sqlite3.Connection:
        read_only = scratch is None
        if read_only:
            # Published generations are immutable. A reader can retain its
            # already-open snapshot after a writer unlinks the old generation.
            path = Path(path).as_uri() + "?mode=ro&immutable=1"
        elif not path:
            path = str(scratch / "terms.sqlite")
        connection = sqlite3.connect(path, uri=read_only, check_same_thread=False)
        try:
            connection.execute("PRAGMA temp_store = MEMORY")
        except BaseException:
            connection.close()
            raise
        return connection

    if scratch is not None:
        # txtai 9's two update methods hard-code their mmap temp file. Bind
        # them to a private globals dictionary with only tempfile redirected,
        # keeping upstream algorithms and not patching any imported module.
        local_tempfile = SimpleNamespace(
            NamedTemporaryFile=partial(tempfile.NamedTemporaryFile, dir=scratch)
        )
        for name in ("index", "upsert"):
            setattr(Embeddings, name, _rebind(getattr(base, name), tempfile=local_tempfile))
    return Embeddings(config)


def _validated_transform(
    embed: Callable[[Sequence[str]], Sequence[Sequence[float]]],
) -> Callable[[Sequence[str]], Any]:
    import numpy as np

    def transform(texts: Sequence[str]) -> Any:
        texts = list(texts)
        vectors = np.asarray(embed(texts), dtype=np.float32)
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
        "transform": _validated_transform(profile.embed),
        "backend": "numpy",
        "content": False,
        "scoring": {"method": "bm25", "terms": True, "normalize": True},
    }


def _require_kind(path: Path, check: Callable[[int], bool]) -> None:
    if not check(path.lstat().st_mode):
        raise ValueError(f"invalid Index artifact: {path.name}")


def _check_embedding_files(folder: Path) -> None:
    _require_kind(folder, stat.S_ISDIR)
    for name in _EMBEDDING_FILES:
        _require_kind(folder / name, stat.S_ISREG)


def _load_embeddings_config(folder: Path, profile: EmbeddingProfile) -> dict[str, Any]:
    _check_embedding_files(folder)
    with (folder / "config.json").open(encoding="utf-8") as handle:
        saved = json.load(handle)
    trusted = _embeddings_config(profile)
    fixed = {key: value for key, value in trusted.items() if key != "transform"}
    metadata = {"dimensions", "offset", "format", "autoid", "build", "update"}
    if not isinstance(saved, dict) or saved.keys() - fixed.keys() - metadata:
        raise ValueError("unsupported txtai embedding config fields")

    def matches(actual: Any, expected: Any) -> bool:
        if type(actual) is not type(expected):
            return False
        if isinstance(expected, dict):
            return actual.keys() == expected.keys() and all(
                matches(actual[key], value) for key, value in expected.items()
            )
        return actual == expected

    if not all(matches(saved.get(key), value) for key, value in fixed.items()):
        raise ValueError("unexpected txtai embedding config")
    if saved.get("format", "json") != "json":
        raise ValueError("unsupported txtai embedding format")
    for key in ("dimensions", "offset", "autoid"):
        if key == "autoid" and key not in saved:
            continue
        value = saved.get(key)
        if type(value) is not int or value < (0 if key == "autoid" else 1):
            raise ValueError(f"invalid txtai embedding {key}")
    return {**trusted, **{key: saved[key] for key in metadata if key in saved}, "format": "json"}


def _save_embeddings(embeddings: Any, path: Path) -> None:
    transform = embeddings.config.pop("transform", None)
    try:
        embeddings.save(str(path))
    finally:
        embeddings.config["transform"] = transform


def _new_graph(txtai: Any) -> Any:
    graph = txtai.graph.GraphFactory.create({"backend": "networkx"})
    graph.initialize()
    return graph


def _load_graph(txtai: Any, path: Path) -> Any:
    # Read only the format saved by NetworkX.save. Its generic load otherwise
    # tries legacy TAR extraction into an implicit temporary directory.
    _require_kind(path, stat.S_ISREG)
    data = txtai.serialize.SerializeFactory.create().load(str(path))
    graph = _new_graph(txtai)
    graph.addnodes(data["nodes"])
    graph.addedges(data["edges"])
    return graph


# --- persistence --------------------------------------------------------------


def _open_index_lock(path: Path, *, write: bool) -> BinaryIO:
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    flags = (os.O_RDWR if write else os.O_RDONLY) | nofollow
    flags |= getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    try:
        try:
            fd = os.open(path, flags)
        except FileNotFoundError:
            if not write:
                # On a platform without O_NOFOLLOW even a dangling symlink
                # can look absent to open. Don't allow it as an empty index.
                if path.is_symlink():
                    raise ArchivistError(f"index lock is a symlink: {path}") from None
                raise
            try:
                # If a symlink appeared, exclusive creation cannot follow it.
                fd = os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP or path.is_symlink():
            raise ArchivistError(f"index lock is a symlink: {path}") from exc
        raise
    try:
        opened, named = os.fstat(fd), path.lstat()
        if (
            not stat.S_ISREG(named.st_mode)
            or not stat.S_ISREG(opened.st_mode)
            or opened.st_nlink != 1
            or not os.path.samestat(opened, named)
        ):
            raise ArchivistError(f"index lock is not a unique regular file: {path}")
        return os.fdopen(fd, "r+b" if write else "rb")
    except BaseException:
        os.close(fd)
        raise


@contextlib.contextmanager
def _lock_file(handle: BinaryIO, *, write: bool) -> Iterator[None]:
    if os.name == "nt":  # pragma: no cover - exercised on POSIX in development
        import msvcrt

        # Windows locks byte ranges. All Index handles lock the first byte,
        # including an empty lock file (locking beyond EOF is allowed).
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK if write else msvcrt.LK_RLCK, 1)
        try:
            yield
        finally:
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX if write else fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _fsync_dir(path: Path) -> None:
    if os.name == "nt":  # Python cannot open a Windows directory for fsync.
        return
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            os.fsync(fd)
        except OSError as exc:
            if exc.errno not in {errno.EINVAL, errno.ENOTSUP}:
                raise
    finally:
        os.close(fd)


def _ensure_data_dir(path: Path) -> None:
    if not path.is_dir():
        _ensure_data_dir(path.parent)
        path.mkdir(exist_ok=True)
        _fsync_dir(path.parent)


@contextlib.contextmanager
def _writer_lock(data_dir: Path) -> Iterator[None]:
    _ensure_data_dir(data_dir)
    with _open_index_lock(data_dir / _LOCK_FILE, write=True) as handle, _lock_file(handle, write=True):
        yield


def _fsync_generation(folder: Path) -> None:
    for child in folder.iterdir():
        if child.is_dir():
            _fsync_generation(child)
        else:
            with child.open("rb") as handle:
                os.fsync(handle.fileno())
    _fsync_dir(folder)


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
        with contextlib.suppress(OSError):
            temp.unlink(missing_ok=True)
        raise


def _profile_fields(profile: EmbeddingProfile) -> dict[str, str | int]:
    return {
        "embedding_profile": profile.profile_id,
        "input_limit": profile.input_limit,
        "prefix_headroom": profile.prefix_headroom,
    }


def _pointer_bytes(data_dir: Path) -> bytes | None:
    try:
        return (data_dir / _POINTER).read_bytes()
    except FileNotFoundError:
        return None


def _read_pointer(data_dir: Path, profile: EmbeddingProfile) -> dict[str, Any] | None:
    path = data_dir / _POINTER
    try:
        raw = _pointer_bytes(data_dir)
    except OSError as exc:
        raise IndexCompatibilityError(f"cannot read {path}: {exc}") from exc
    if raw is None:
        return None
    try:
        record = json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise IndexCompatibilityError(f"index state {path} is not valid JSON") from exc
    if not isinstance(record, dict) or record.get("format") != FORMAT:
        raise IndexCompatibilityError(f"{path} is not an Archivist index")
    if type(record.get("version")) is not int or record["version"] != FORMAT_VERSION:
        raise IndexCompatibilityError(
            f"index format version {record.get('version')!r} is not supported "
            f"(expected {FORMAT_VERSION}); rebuild the index"
        )
    for key, expected in _profile_fields(profile).items():
        actual = record.get(key)
        if type(actual) is not type(expected) or actual != expected:
            raise IndexCompatibilityError(
                f"index was built with {key}={actual!r}, not {expected!r}; rebuild the index"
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


def _chunk_lookup(entries: dict[str, _Entry]) -> dict[str, IndexedChunk]:
    return {chunk.id: chunk for entry in entries.values() for chunk in entry.chunks}


def _graph_entries(graph: Any) -> dict[str, _Entry]:
    entries: dict[str, _Entry] = {}
    for node, attrs in graph.scan(data=True):
        document = IndexDocument.model_validate_json(attrs["document"])
        chunks = tuple(IndexedChunk.model_validate_json(c) for c in json.loads(attrs["chunks"]))
        if document.file != node or any(c.file != node for c in chunks):
            raise ValueError(f"graph node {node!r} does not match its records")
        entries[node] = _Entry(document, chunks)
    return entries


def _build_graph(txtai: Any, entries: dict[str, _Entry]) -> Any:
    graph = _new_graph(txtai)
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


def _release(*resources: Any) -> None:
    """Close all resources without hiding an update error or undoing publication."""
    for resource in resources:
        if resource is not None:
            with contextlib.suppress(Exception):
                resource.close()


def _prepare_update(
    changed: Sequence[IndexDocument], deleted: Sequence[str]
) -> tuple[tuple[IndexDocument, ...], list[str]]:
    changed = tuple(changed)
    deleted = tuple(deleted)
    for doc in changed:
        if not isinstance(doc, IndexDocument):
            raise TypeError(f"changed holds {type(doc).__name__}, not IndexDocument")
    for file in deleted:
        if not isinstance(file, str):
            raise TypeError(f"deleted holds {type(file).__name__}, not str")
    changed_files = {doc.file for doc in changed}
    if len(changed_files) != len(changed):
        raise ValueError("changed documents name the same file more than once")
    deleted_files = sorted({_check_path(file) for file in deleted})
    overlap = changed_files.intersection(deleted_files)
    if overlap:
        raise ValueError(f"files both changed and deleted: {sorted(overlap)}")
    return changed, deleted_files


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
        self._profile_record = _profile_fields(profile)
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
        txtai = _txtai(self._data_dir)
        embeddings = graph = None
        try:
            _require_kind(folder, stat.S_ISDIR)
            graph = _load_graph(txtai, folder / "graph")
            entries = _graph_entries(graph)
            if any(entry.chunks for entry in entries.values()):
                embeddings = self._load_embeddings(txtai, folder / "embeddings")
        except Exception as exc:  # any unreadable persisted state means "rebuild"
            _release(embeddings, graph)
            raise IndexCompatibilityError(
                f"index generation {folder} is unreadable ({type(exc).__name__}: {exc}); "
                "rebuild the index"
            ) from exc
        self._install(record["generation"], embeddings, graph, entries, _chunk_lookup(entries))

    def _install(
        self,
        generation: str | None,
        embeddings: Any,
        graph: Any,
        entries: dict[str, _Entry],
        by_id: dict[str, IndexedChunk],
    ) -> None:
        self._generation, self._embeddings, self._graph = generation, embeddings, graph
        self._entries, self._by_id = entries, by_id

    def _adopt(
        self,
        generation: str,
        embeddings: Any,
        graph: Any,
        entries: dict[str, _Entry],
        by_id: dict[str, IndexedChunk],
    ) -> None:
        old_embeddings, old_graph = self._embeddings, self._graph
        self._install(generation, embeddings, graph, entries, by_id)
        _release(old_embeddings, old_graph)

    def _check_open(self) -> None:
        if self._closed:
            raise ValueError("operation on a closed VaultIndex")

    def _check_profile_unchanged(self) -> None:
        _check_profile(self._profile)
        if self._profile_record != _profile_fields(self._profile):
            raise ArchivistError("embedding profile changed while the index was open; reopen it")

    def _load_embeddings(self, txtai: Any, folder: Path, scratch: Path | None = None) -> Any:
        config = _load_embeddings_config(folder, self._profile)
        embeddings = _new_embeddings(txtai, self._profile, scratch=scratch)
        try:
            embeddings.load_generation(folder, config)
        except BaseException:
            _release(embeddings)
            raise
        return embeddings

    def _stage_embeddings(
        self,
        txtai: Any,
        stage: Path,
        staged: dict[str, _Entry],
        removed: list[str],
        added: list[tuple[str, str, None]],
        live: int,
    ) -> Any:
        """Write txtai's stage with private scratch, then reopen it read-only."""
        if live == 0:
            return None
        folder = stage / "embeddings"
        old = self._embeddings
        offset = old.config.get("offset", 0) if old is not None else 0
        survivors = live - len(added)
        with tempfile.TemporaryDirectory(dir=stage, prefix="scratch-") as temp:
            scratch = Path(temp)
            embeddings = None
            try:
                # Compact when no old chunks survive, or deleted rows would
                # outnumber live ones (txtai leaves zero vectors in their slots).
                if old is None or survivors == 0 or offset + len(added) - live > live:
                    rows = [
                        (c.id, c.prepared, None)
                        for file in sorted(staged)
                        for c in staged[file].chunks
                    ]
                    embeddings = _new_embeddings(
                        txtai, self._profile, _embeddings_config(self._profile), scratch=scratch
                    )
                    embeddings.index(rows)
                else:
                    assert self._generation is not None
                    source = self._data_dir / self._generation
                    _require_kind(source, stat.S_ISDIR)
                    _check_embedding_files(source / "embeddings")
                    folder.mkdir()
                    for name in _EMBEDDING_FILES:
                        shutil.copyfile(source / "embeddings" / name, folder / name)
                    embeddings = self._load_embeddings(txtai, folder, scratch)
                    if removed:
                        embeddings.delete(removed)
                    if added:
                        embeddings.upsert(added)
                _save_embeddings(embeddings, folder)
            finally:
                _release(embeddings)
        return self._load_embeddings(txtai, folder)

    def _cleanup(self) -> None:
        """Remove superseded generations and stray temp files (single writer)."""
        with contextlib.suppress(OSError):
            for child in self._data_dir.iterdir():
                if _GEN_RE.fullmatch(child.name) and child.name != self._generation:
                    shutil.rmtree(child, ignore_errors=True)
                elif child.name.startswith(f".{_POINTER}.") and child.name.endswith(".tmp"):
                    child.unlink(missing_ok=True)
            legacy_tmp = self._data_dir / "tmp"
            if not legacy_tmp.is_symlink():
                for spool in legacy_tmp.glob("tmp*.npy"):
                    spool.unlink(missing_ok=True)

    # public -------------------------------------------------------------------

    def update(self, changed: Sequence[IndexDocument], deleted: Sequence[str]) -> None:
        """Replace the data of `changed` files, drop `deleted` ones, then persist."""
        changed, deleted_files = _prepare_update(changed, deleted)
        with self._lock:
            self._check_open()
            if not changed and not deleted_files:
                return
            self._check_profile_unchanged()
            if not changed and self._generation is None and not self._data_dir.exists():
                return  # deleting from a never-created empty index writes nothing
            with _writer_lock(self._data_dir):
                record = _read_pointer(self._data_dir, self._profile)
                if (record["generation"] if record else None) != self._generation:
                    raise ArchivistError("index changed since it was opened; reopen before updating")
                self._update_locked(changed, deleted_files)

    def _update_locked(
        self,
        changed: Sequence[IndexDocument],
        deleted: Sequence[str],
        *,
        force: bool = False,
    ) -> None:
        current = self._entries
        # Unchanged documents (same profile => same chunks) need no work.
        todo = sorted(
            (doc for doc in changed if doc.file not in current or current[doc.file].document != doc),
            key=lambda doc: doc.file,
        )
        gone = [file for file in deleted if file in current]
        if not force and not todo and not gone:
            if self._generation is not None:
                # A previous attempt may have published but failed to sync
                # the directory; make an identical retry durable too.
                _fsync_dir(self._data_dir)
                self._cleanup()
            return
        fresh = {doc.file: _Entry(doc, chunk_document(doc, self._profile)) for doc in todo}
        staged = {f: e for f, e in current.items() if f not in fresh and f not in gone}
        staged.update(fresh)
        removed = sorted(c.id for f in [*fresh, *gone] if f in current for c in current[f].chunks)
        added = [(c.id, c.prepared, None) for f in sorted(fresh) for c in fresh[f].chunks]
        by_id = _chunk_lookup(staged)
        live = len(by_id)

        txtai = _txtai(self._data_dir)
        generation = f"{_GEN_PREFIX}{uuid.uuid4().hex}"
        stage = self._data_dir / generation
        stage.mkdir()
        embeddings = graph = None
        publishing = False
        try:
            embeddings = self._stage_embeddings(txtai, stage, staged, removed, added, live)
            graph = _build_graph(txtai, staged)
            graph.save(str(stage / "graph"))
            self._check_profile_unchanged()
            _fsync_generation(stage)
            # Persist the generation's name before the pointer can reference it.
            _fsync_dir(self._data_dir)
            publishing = True
            _write_pointer(
                self._data_dir,
                {
                    "format": FORMAT,
                    "version": FORMAT_VERSION,
                    **self._profile_record,
                    "generation": generation,
                    "txtai": getattr(txtai, "__version__", "unknown"),
                    "files": len(staged),
                    "chunks": live,
                },
            )
        except BaseException:
            # An interrupt can arrive just after replace completes. Do not
            # remove a generation the pointer may already reference.
            removable = True
            if publishing:
                try:
                    record = _read_pointer(self._data_dir, self._profile)
                except IndexCompatibilityError:
                    removable = False
                else:
                    if record is not None and record["generation"] == generation:
                        self._adopt(generation, embeddings, graph, staged, by_id)
                        raise
            _release(embeddings, graph)
            if removable:
                shutil.rmtree(stage, ignore_errors=True)
            raise

        self._adopt(generation, embeddings, graph, staged, by_id)
        # The pointer already names the new generation. On a directory fsync
        # failure report the error, but leave both generations intact: either
        # one may be needed after a crash.
        _fsync_dir(self._data_dir)
        self._cleanup()

    def hybrid(self, question: str, *, limit: int) -> tuple[IndexHit, ...]:
        """Keyword + vector hits from txtai, best first, ties by chunk ID."""
        if not isinstance(question, str):
            raise TypeError("question must be a str")
        if type(limit) is not int or limit < 0:
            raise ValueError(f"limit must be a non-negative int, got {limit!r}")
        with self._lock:
            self._check_open()
            self._check_profile_unchanged()
            query = _query_text(question, self._profile)
            if limit == 0 or not query or self._embeddings is None or not self._by_id:
                return ()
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
            self._install(None, None, None, {}, {})

    def __enter__(self) -> VaultIndex:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def open_index(data_dir: Path, profile: EmbeddingProfile) -> VaultIndex:
    """Open (or start empty) the index stored under the app-data `data_dir` (D22).

    Raises IndexCompatibilityError when stored state has different format or
    profile metadata or cannot be read; the engine then rebuilds. Opening an
    absent index does not create anything.
    """
    _check_profile(profile)
    data_dir = Path(data_dir).resolve()
    if data_dir.exists() and not data_dir.is_dir():
        raise NotADirectoryError(f"index data_dir is not a directory: {data_dir}")
    lock_path = data_dir / _LOCK_FILE
    try:
        handle = _open_index_lock(lock_path, write=False)
    except FileNotFoundError:
        # No lock file is normal on first open. Read old metadata too so a
        # legacy format gets a rebuild message. If a writer just published a
        # modern pointer, it must have created the lock and we load under it.
        record = _read_pointer(data_dir, profile)
        if record is None:
            return VaultIndex(data_dir, profile, None)
        try:
            handle = _open_index_lock(lock_path, write=False)
        except FileNotFoundError as exc:
            raise IndexCompatibilityError(f"missing index lock file under {data_dir}") from exc
    with handle, _lock_file(handle, write=False):
        record = _read_pointer(data_dir, profile)
        return VaultIndex(data_dir, profile, record)


def published_index_marker(data_dir: Path) -> str | None:
    """Hash the current pointer, readable even if its contents are incompatible.

    An absent pointer has marker None. This does not load txtai, write to disk,
    or wait for an update to stage: replacement is atomic.
    """
    raw = _pointer_bytes(Path(data_dir))
    return hashlib.sha256(raw).hexdigest() if raw is not None else None


def rebuild_index(
    data_dir: Path,
    profile: EmbeddingProfile,
    documents: Sequence[IndexDocument],
    *,
    expected_marker: str | None,
) -> None:
    """Replace an index with a full snapshot if the observed pointer is current.

    Stage from the supplied documents without loading or removing the old
    state. This can rebuild an incompatible pointer or publish an empty index.
    """
    _check_profile(profile)
    documents, _ = _prepare_update(documents, ())
    data_dir = Path(data_dir).resolve()
    with _writer_lock(data_dir):
        if published_index_marker(data_dir) != expected_marker:
            raise ArchivistError("index changed since it was inspected; retry the rebuild")
        with VaultIndex(data_dir, profile, None) as index:
            index._update_locked(documents, (), force=True)

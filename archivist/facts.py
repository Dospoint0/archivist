"""App-data fact store for Writers (docs/contracts/writers.md, P-126).

Keeps the last successful extraction result per source file plus the
writers' own state (entity page identities and paths, saved status lines and
folder summaries, and the `_aliases.md` baselines) in one JSON file in the
per-vault app-data folder (D22, D102). Entity pages are rebuilt from it.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import secrets
import threading
import unicodedata
from collections.abc import Iterable

import platformdirs
from pydantic import BaseModel, ConfigDict, ValidationError

from archivist.errors import ArchivistError, StateError
from archivist.types import ExtractionResult

__all__ = [
    "AliasRow",
    "FactStore",
    "SavedAliases",
    "SavedEntity",
    "SavedFolder",
    "WriterState",
]

_MODEL_CONFIG = ConfigDict(strict=True, frozen=True, extra="forbid")
_VERSION = 1
_LOCK = threading.Lock()


class AliasRow(BaseModel):
    """One `- Name: alias, alias` line of an `_aliases.md` file (D100)."""

    model_config = _MODEL_CONFIG

    name: str
    aliases: tuple[str, ...]


class SavedEntity(BaseModel):
    """An entity page the writers produced: stable identity and actual path (P-122)."""

    model_config = _MODEL_CONFIG

    identity: str
    name: str
    path: str
    status: str = ""


class SavedFolder(BaseModel):
    """The last folder summary text written for a folder (S-6)."""

    model_config = _MODEL_CONFIG

    folder: str
    summary: str
    model: str


class SavedAliases(BaseModel):
    """The rows the app last wrote to an `_aliases.md` file (baseline for D100/D101)."""

    model_config = _MODEL_CONFIG

    path: str
    rows: tuple[AliasRow, ...]


class WriterState(BaseModel):
    """Everything Writers remember between syncs besides the facts."""

    model_config = _MODEL_CONFIG

    entities: tuple[SavedEntity, ...] = ()
    folders: tuple[SavedFolder, ...] = ()
    aliases: tuple[SavedAliases, ...] = ()


def _file_key(file: object) -> str:
    if not isinstance(file, str):
        raise TypeError(f"file must be a str, got {type(file).__name__}")
    return unicodedata.normalize("NFC", file)


class FactStore:
    """Per-vault store of extraction results and writer state (P-126)."""

    def __init__(self, path: str | os.PathLike) -> None:
        self._path = pathlib.Path(os.fsdecode(os.fspath(path))).absolute()
        self._results: dict[str, ExtractionResult] = {}
        self.writer_state = WriterState()

    @staticmethod
    def default_path(root: str | os.PathLike) -> pathlib.Path:
        """`<user data dir>/vaults/<sha256 of resolved root>/facts.json` (D22, D53, P-32)."""
        root_path = pathlib.Path(os.fsdecode(os.fspath(root)))
        if not root_path.is_dir():
            raise ArchivistError(f"notes folder does not exist or is not a folder: {root_path}")
        resolved = root_path.absolute().resolve()
        digest = hashlib.sha256(str(resolved).encode("utf-8", "surrogateescape")).hexdigest()
        base = pathlib.Path(platformdirs.user_data_dir("archivist"))
        return base / "vaults" / digest / "facts.json"

    @property
    def path(self) -> pathlib.Path:
        return self._path

    @property
    def writer_state(self) -> WriterState:
        return self._state

    @writer_state.setter
    def writer_state(self, state: WriterState) -> None:
        if not isinstance(state, WriterState):
            raise TypeError(f"expected WriterState, got {type(state).__name__}")
        self._state = state

    @classmethod
    def load(cls, path: str | os.PathLike) -> FactStore:
        """Read the store; a missing file is an empty store. Corrupt → StateError."""
        store = cls(path)
        try:
            raw = store._path.read_bytes()
        except FileNotFoundError:
            return store
        except OSError as exc:
            raise StateError(f"cannot read fact store {store._path}: {exc}") from None
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise StateError(f"fact store {store._path} is not valid JSON: {exc}") from None
        if not isinstance(data, dict) or set(data) != {"version", "results", "writer"}:
            raise StateError(f"fact store {store._path} has an unexpected layout")
        version = data["version"]
        if type(version) is not int or version != _VERSION:
            raise StateError(f"fact store {store._path} has unknown version {version!r}")
        if not isinstance(data["results"], list):
            raise StateError(f"fact store {store._path} has an unexpected layout")
        try:
            for item in data["results"]:
                result = ExtractionResult.model_validate_json(json.dumps(item))
                store._results[result.file] = result
            store._state = WriterState.model_validate_json(json.dumps(data["writer"]))
        except ValidationError as exc:
            raise StateError(f"fact store {store._path} has invalid content: {exc}") from None
        return store

    def put(self, result: ExtractionResult) -> None:
        """Replace everything stored for `result.file` with this successful extraction."""
        if not isinstance(result, ExtractionResult):
            raise TypeError(f"expected ExtractionResult, got {type(result).__name__}")
        self._results[result.file] = result

    def get(self, file: str) -> ExtractionResult | None:
        return self._results.get(_file_key(file))

    def drop(self, file: str) -> None:
        """Forget a deleted source's facts (D102); no error if absent."""
        self._results.pop(_file_key(file), None)

    def retain(self, files: Iterable[str]) -> None:
        """Drop every stored file not among `files`."""
        if isinstance(files, (str, bytes)):
            raise TypeError("files must be an iterable of paths, not a string")
        keep = {_file_key(f) for f in files}
        for file in [f for f in self._results if f not in keep]:
            del self._results[file]

    def results(self) -> tuple[ExtractionResult, ...]:
        """All stored results, sorted by file."""
        return tuple(self._results[f] for f in sorted(self._results))

    def save(self) -> None:
        """Atomically write the store (temp file in the same folder, then rename)."""
        data = {
            "version": _VERSION,
            "results": [r.model_dump(mode="json") for r in self.results()],
            "writer": self._state.model_dump(mode="json"),
        }
        payload = json.dumps(data, ensure_ascii=False, sort_keys=True, indent=1).encode("utf-8")
        with _LOCK:
            folder = self._path.parent
            folder.mkdir(parents=True, exist_ok=True)
            tmp = folder / f".{self._path.name}.{secrets.token_hex(6)}.tmp"
            try:
                with open(tmp, "xb") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, self._path)
            finally:
                try:
                    os.unlink(tmp)
                except FileNotFoundError:
                    pass

    def __repr__(self) -> str:
        return f"FactStore(path={str(self._path)!r}, results={len(self._results)})"

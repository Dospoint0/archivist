"""Model runtime, model stores and explicit downloads (CAT-4 and CAT-5).

Nothing here imports an inference library, touches the GPU or opens a network
connection at import time. ``LlamaCppBackend`` imports ``llama_cpp`` only when it
loads a profile; ``download_models`` opens connections only for a consented plan.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import http.client
import importlib
import os
import re
import stat
import struct
import threading
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol
from urllib.parse import quote, urljoin, urlsplit

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

from archivist.catalog import (
    Artifact,
    Catalog,
    Profile,
    Role,
    Selection,
    _artifact_path,
    _nvml_text,
    _path_key,
)
from archivist.errors import ArchivistError

__all__ = [
    "DEV_DOWNLOAD_CAP_BYTES",
    "DownloadConsent",
    "DownloadPlan",
    "LlamaCppBackend",
    "LlamaCppHandle",
    "LlamaProfileSettings",
    "ModelHandle",
    "ModelRuntimeError",
    "ModelSetupError",
    "ModelStore",
    "RuntimeBackend",
    "RuntimeManager",
    "RuntimeView",
    "Transport",
    "VerifiedArtifact",
    "download_models",
    "plan_downloads",
    "resolve_model_store",
    "verify_model_files",
]

DEV_DOWNLOAD_CAP_BYTES = 30_000_000_000
"""Developer hard stop (P-72): decimal bytes across the repo ``models/``, inclusive."""

_ASK_ROLES: tuple[Role, Role, Role] = ("embedding", "reranker", "answer")
_LEDGER = "DOWNLOADS.md"
_LOCK_FILE = ".download.lock"
_STAGING = ".staging"
_UNCOUNTED = frozenset({_LEDGER, _LOCK_FILE, ".gpu.lock"})
_RESERVED = frozenset(map(_path_key, (*_UNCOUNTED, _STAGING)))
_DIR_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
_READ_FLAGS = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
_LEDGER_HEADER = "| File | Source | Size (bytes) | Purpose |"
_LEDGER_RULE = "| --- | --- | --- | --- |"
_CHUNK = 1 << 20
_HTTPS_RETRIES = 3
_DOWNLOAD_HEADERS = {"User-Agent": "archivist-model-setup", "Accept-Encoding": "identity"}


class ModelSetupError(ArchivistError):
    """Model files could not be located, verified, accounted for or downloaded."""


class ModelRuntimeError(ArchivistError):
    """A model could not be loaded, borrowed or released."""


class _FatalCleanupError(ModelRuntimeError):
    """A failed load may still own native resources; do not attempt another."""


class _Record(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")


def _absolute(path: Path) -> Path:
    if not path.is_absolute():
        raise ValueError(f"expected an absolute path, got {str(path)!r}")
    return path


class VerifiedArtifact(_Record):
    artifact: Artifact
    local_path: Path

    _validate_path = field_validator("local_path")(_absolute)


class ModelStore(_Record):
    root: Path
    mode: Literal["developer_repo", "app_data", "predownloaded"]

    _validate_root = field_validator("root")(_absolute)
    _dev_binding: tuple[Path, int, int] | None = PrivateAttr(default=None)

    def __eq__(self, other: object) -> bool:
        # Download authority is local provenance, not part of the public value.
        if not isinstance(other, ModelStore):
            return NotImplemented
        return (self.root, self.mode) == (other.root, other.mode)


def _model_path(path: str) -> str:
    _artifact_path(path)
    if _path_key(path.split("/", 1)[0]) in _RESERVED:
        raise ValueError(f"reserved model-store path: {path!r}")
    if any(char in path for char in "\x85\u2028\u2029"):
        raise ValueError(f"model path must be on one line: {path!r}")
    return path


def _check_purpose(purpose: str) -> str:
    if not isinstance(purpose, str) or not purpose.strip() or purpose != purpose.strip() or any(
        char in "\r\n\x85\u2028\u2029" or ord(char) < 32 for char in purpose
    ):
        raise ValueError(f"download purpose must be one nonempty line, got {purpose!r}")
    return purpose


class DownloadPlan(_Record):
    store: ModelStore
    files: tuple[Artifact, ...]
    total_bytes: Annotated[int, Field(ge=0)]
    purpose: str

    _validate_purpose = field_validator("purpose")(_check_purpose)

    @model_validator(mode="after")
    def _validate_files(self) -> DownloadPlan:
        paths = [_model_path(file.path) for file in self.files]
        if paths != sorted(paths) or len({_path_key(path) for path in paths}) != len(paths):
            raise ValueError("plan files must be unique and sorted by path")
        if self.total_bytes != sum(file.size_bytes for file in self.files):
            raise ValueError("plan total_bytes must equal the sum of its file sizes")
        return self


class DownloadConsent(_Record):
    plan: DownloadPlan
    approved: bool


Transport = Callable[[str], Iterable[bytes]]
"""Return the body of ``url`` as byte chunks; ``close()`` is called if present."""


# --------------------------------------------------------------------------- CAT-4


class ModelHandle(Protocol):
    @property
    def profile_id(self) -> str: ...

    @property
    def roles(self) -> tuple[Role, ...]: ...

    def close(self) -> None: ...


class RuntimeBackend(Protocol):
    def load(
        self, profile: Profile, files: tuple[VerifiedArtifact, ...], gpu_uuid: str,
    ) -> ModelHandle: ...


class RuntimeView(Protocol):
    @property
    def roles(self) -> tuple[Role, ...]: ...

    def handle(self, role: Role) -> ModelHandle: ...


class _View:
    """Borrowed handles for one ``with`` block; unusable after it exits."""

    def __init__(self, handles: dict[Role, ModelHandle]) -> None:
        self._handles: dict[Role, ModelHandle] | None = handles
        self._roles = tuple(handles)

    @property
    def roles(self) -> tuple[Role, ...]:
        return self._roles

    def handle(self, role: Role) -> ModelHandle:
        if self._handles is None:
            raise ModelRuntimeError("this runtime view has expired; borrow the models again")
        found = self._handles.get(role)
        if found is None:
            raise ModelRuntimeError(
                f"role {role!r} is not served by this borrow (serves {self._roles!r})"
            )
        return found

    def _expire(self) -> None:
        self._handles = None


_Group = tuple[tuple[Profile, tuple[Role, ...]], ...]


def _close_all(handles: Iterable[ModelHandle]) -> list[BaseException]:
    failures: list[BaseException] = []
    for handle in handles:
        try:
            handle.close()
        except BaseException as exc:  # Attempt every close; report afterwards.
            failures.append(exc)
    return failures


class RuntimeManager:
    """Own model loads and closes; lend handles for exclusive, serialized borrows."""

    def __init__(
        self,
        catalog: Catalog,
        selection: Selection,
        backend: RuntimeBackend,
        files: tuple[VerifiedArtifact, ...],
    ) -> None:
        profiles = {profile.id: profile for profile in catalog.profiles}

        def profile_for(role: Role, profile_id: str) -> Profile:
            profile = profiles.get(profile_id)
            if profile is None:
                raise ValueError(f"selected {role} profile {profile_id!r} is not in the catalog")
            if all(item.role != role for item in profile.roles):
                raise ValueError(f"selected profile {profile_id!r} does not support {role}")
            return profile

        self._ingest = {
            choice.role: profile_for(choice.role, choice.profile_id) for choice in selection.ingest
        }
        ask = selection.ask
        self._ask = tuple(
            (role, profile_for(role, profile_id))
            for role, profile_id in zip(
                _ASK_ROLES,
                (ask.embedding_profile_id, ask.reranker_profile_id, ask.answer_profile_id),
                strict=True,
            )
        )

        known = {file.path: file for model in catalog.models for file in model.artifacts}
        by_path: dict[str, VerifiedArtifact] = {}
        for item in files:
            if not isinstance(item, VerifiedArtifact):
                raise ModelRuntimeError(f"expected a VerifiedArtifact, got {type(item).__name__}")
            path = item.artifact.path
            if path in by_path:
                raise ModelRuntimeError(f"two verified-file records for {path!r}")
            if known.get(path) != item.artifact:
                raise ModelRuntimeError(f"verified file {path!r} differs from the catalog record")
            by_path[path] = item
        selected = [*self._ingest.values(), *(profile for _, profile in self._ask)]
        missing = sorted({
            path for profile in selected for path in profile.artifact_paths if path not in by_path
        })
        if missing:
            raise ModelRuntimeError(
                f"verified files are missing for the selected profiles: {', '.join(missing)}; "
                "run model setup"
            )
        self._files = {
            profile.id: tuple(by_path[path] for path in profile.artifact_paths)
            for profile in selected
        }
        self._backend = backend
        self._gpu_uuid = selection.gpu_uuid
        self._lock = threading.Lock()
        self._owner: int | None = None
        self._resident: list[ModelHandle] = []
        self._resident_key: tuple[str, ...] | None = None
        self._resident_roles: dict[Role, ModelHandle] = {}
        self._closed = False
        self._broken: str | None = None

    def __enter__(self) -> RuntimeManager:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @contextlib.contextmanager
    def ingest(self, role: Role) -> Iterator[RuntimeView]:
        """Borrow the single ingest profile selected for ``role``."""
        profile = self._ingest.get(role)
        if profile is None:
            raise ModelRuntimeError(f"no ingest profile is selected for role {role!r}")
        served = tuple(r for r, p in self._ingest.items() if p.id == profile.id)
        with self._borrow(("ingest", profile.id), ((profile, served),), (role,)) as view:
            yield view

    @contextlib.contextmanager
    def ask(self) -> Iterator[RuntimeView]:
        """Borrow the embedding, reranker and answer handles, all resident together."""
        group: dict[str, tuple[Profile, tuple[Role, ...]]] = {}
        for role, profile in self._ask:
            _, roles = group.get(profile.id, (profile, ()))
            group[profile.id] = (profile, (*roles, role))
        key = ("ask", *(profile.id for _, profile in self._ask))
        with self._borrow(key, tuple(group.values()), _ASK_ROLES) as view:
            yield view

    def close(self) -> None:
        """Release every resident model; idempotent. Later borrows fail."""
        if self._closed:
            return
        if self._owner == threading.get_ident():
            raise ModelRuntimeError("cannot close the runtime while borrowing its models")
        with self._lock:
            if self._closed:
                return
            self._closed = True
            handles, self._resident = self._resident, []
            self._resident_key, self._resident_roles = None, {}
            self._owner = threading.get_ident()
            try:
                failures = _close_all(reversed(handles))
            finally:
                self._owner = None
        if failures:
            raise ModelRuntimeError(
                f"{len(failures)} model handle(s) failed to close: {failures[0]!r}"
            ) from failures[0]

    @contextlib.contextmanager
    def _borrow(
        self, key: tuple[str, ...], group: _Group, roles: tuple[Role, ...],
    ) -> Iterator[RuntimeView]:
        me = threading.get_ident()
        if self._owner == me:
            raise ModelRuntimeError("nested model borrow; finish the current borrow first")
        with self._lock:
            self._owner = me
            try:
                if self._closed:
                    raise ModelRuntimeError("the model runtime is closed")
                if self._broken is not None:
                    raise ModelRuntimeError(f"the model runtime is unusable: {self._broken}")
                if self._resident_key != key:
                    self._teardown()
                    self._load(key, group)
                view = _View({role: self._resident_roles[role] for role in roles})
                try:
                    yield view
                finally:
                    view._expire()
            finally:
                self._owner = None

    def _teardown(self) -> None:
        handles, self._resident = self._resident, []
        self._resident_key, self._resident_roles = None, {}
        failures = _close_all(reversed(handles))
        if failures:
            self._broken = f"releasing resident models failed: {failures[0]!r}"
            raise ModelRuntimeError(self._broken) from failures[0]

    def _load(self, key: tuple[str, ...], group: _Group) -> None:
        loaded: list[ModelHandle] = []
        by_role: dict[Role, ModelHandle] = {}
        profile_id = ""
        try:
            for profile, served in group:
                profile_id = profile.id
                handle = self._backend.load(profile, self._files[profile.id], self._gpu_uuid)
                loaded.append(handle)
                _check_handle(handle, profile, served)
                by_role.update(dict.fromkeys(served, handle))
        except BaseException as exc:
            failures = _close_all(reversed(loaded))
            if failures:
                self._broken = f"cleanup after a failed load failed: {failures[0]!r}"
                if not isinstance(exc, Exception):
                    exc.add_note(self._broken)
                    raise
                raise ModelRuntimeError(f"loading profile {profile_id!r} failed: {exc}; {self._broken}") from exc
            if isinstance(exc, _FatalCleanupError):
                self._broken = str(exc)
            if isinstance(exc, ModelRuntimeError) or not isinstance(exc, Exception):
                raise
            raise ModelRuntimeError(f"loading profile {profile_id!r} failed: {exc}") from exc
        self._resident, self._resident_key, self._resident_roles = loaded, key, by_role


def _check_handle(handle: ModelHandle, profile: Profile, served: tuple[Role, ...]) -> None:
    try:
        profile_id = handle.profile_id
        roles = set(handle.roles)
    except Exception as exc:
        raise ModelRuntimeError(f"the loaded handle for {profile.id!r} is malformed") from exc
    allowed = {item.role for item in profile.roles}
    if profile_id != profile.id:
        raise ModelRuntimeError(f"backend loaded {profile_id!r} instead of {profile.id!r}")
    if not set(served) <= roles or not roles <= allowed:
        raise ModelRuntimeError(
            f"handle roles {sorted(roles)!r} for {profile.id!r} must cover {list(served)!r} "
            f"and stay within the profile roles {sorted(allowed)!r}"
        )


# ------------------------------------------------------------------ file checks

_FINGERPRINTS: dict[str, tuple[tuple[int, ...], str]] = {}
_FINGERPRINT_LOCK = threading.Lock()


def _fingerprint(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _remember(real: Path, info: os.stat_result, sha256: str) -> None:
    with _FINGERPRINT_LOCK:
        _FINGERPRINTS[str(real)] = (_fingerprint(info), sha256)


@contextlib.contextmanager
def _open_dir(path: Path, *, create: bool = False) -> Iterator[int]:
    """Walk absolute paths without following links, retaining the final directory."""
    if not getattr(os, "O_NOFOLLOW", 0) or os.open not in os.supports_dir_fd:
        raise OSError("this platform lacks safe descriptor-relative model store access")
    fd = os.open(path.anchor, _DIR_FLAGS)
    try:
        for part in path.parts[1:]:
            if part == "..":
                raise OSError(f"unsafe directory path {str(path)!r}")
            child = _open_child(fd, part, create=create)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _open_child(fd: int, name: str, *, create: bool = False) -> int:
    if create:
        try:
            os.mkdir(name, dir_fd=fd)
        except FileExistsError:
            pass
        else:
            os.fsync(fd)  # Persist each new directory entry before relying on it.
    return os.open(name, _DIR_FLAGS, dir_fd=fd)


@contextlib.contextmanager
def _descend(fd: int, parts: tuple[str, ...], *, create: bool = False) -> Iterator[int]:
    with contextlib.ExitStack() as stack:
        for part in parts:
            fd = _open_child(fd, part, create=create)
            stack.callback(os.close, fd)
        yield fd


def _check_entry(parent: int, name: str, info: os.stat_result) -> None:
    current = os.stat(name, dir_fd=parent, follow_symlinks=False)
    if _fingerprint(current) != _fingerprint(info):
        raise OSError(f"{name!r} changed during model setup")


def _check_directory(path: Path, fd: int) -> None:
    with _open_dir(path) as current:
        if not os.path.samestat(os.fstat(fd), os.fstat(current)):
            raise OSError(f"directory {str(path)!r} changed during model setup")


def _read_verified(fd: int, path: Path, artifact: Artifact, *, cached: bool) -> os.stat_result:
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("not a regular file")
    if info.st_size != artifact.size_bytes:
        raise ValueError(f"size {info.st_size} bytes, expected {artifact.size_bytes}")
    with _FINGERPRINT_LOCK:
        match = _FINGERPRINTS.get(str(path)) == (_fingerprint(info), artifact.sha256)
    if not (cached and match):
        with os.fdopen(os.dup(fd), "rb") as source:
            source.seek(0)
            # Read only as much as the trusted manifest permits, even if a writer
            # grows the opened file while it is being measured.
            digest = hashlib.sha256()
            remaining = artifact.size_bytes
            while remaining and (chunk := source.read(min(_CHUNK, remaining))):
                digest.update(chunk)
                remaining -= len(chunk)
        found = "sha256:" + digest.hexdigest()
        if remaining or found != artifact.sha256:
            raise ValueError(f"SHA-256 mismatch (found {found}, expected {artifact.sha256})")
    if _fingerprint(os.fstat(fd)) != _fingerprint(info):
        raise OSError("changed while it was being verified")
    return info


@contextlib.contextmanager
def _open_artifact(root: Path, path: Path) -> Iterator[tuple[Path, int]]:
    real_root = root.resolve(strict=True)
    real = path.resolve(strict=True)
    if not real.is_relative_to(real_root):
        raise ValueError("symlink escapes the model store")
    relative = real.relative_to(real_root)
    if not relative.parts:
        raise ValueError("not a regular file")
    _model_path(relative.as_posix())
    with _open_dir(real_root) as root_fd, _descend(root_fd, relative.parts[:-1]) as parent:
        fd = os.open(real.name, _READ_FLAGS, dir_fd=parent)
        try:
            info = os.fstat(fd)
            yield real, fd
            _check_entry(parent, real.name, info)
            _check_directory(real.parent, parent)
            if (root.resolve(strict=True) != real_root or path.resolve(strict=True) != real
                    or _fingerprint(os.fstat(fd)) != _fingerprint(info)):
                raise OSError("symlink changed while the model was being verified")
        finally:
            os.close(fd)


def _inspect(root: Path, artifact: Artifact, *, cached: bool = False) -> tuple[Path, str | None]:
    """Verify the opened inode, then check the store path still maps to it."""
    candidate = root.joinpath(*artifact.path.split("/"))
    try:
        with _open_artifact(root, candidate) as (real, fd):
            info = _read_verified(fd, real, artifact, cached=cached)
    except FileNotFoundError:
        return candidate, "missing"
    except ValueError as exc:
        return candidate, str(exc)
    except (OSError, RuntimeError) as exc:
        return candidate, f"unreadable: {exc}"
    _remember(real, info, artifact.sha256)
    return candidate, None


def _unique_artifacts(files: Iterable[Artifact]) -> tuple[Artifact, ...]:
    seen: dict[str, Artifact] = {}
    for file in files:
        if not isinstance(file, Artifact):
            raise ValueError(f"expected an Artifact, got {type(file).__name__}")
        _model_path(file.path)
        previous = seen.setdefault(_path_key(file.path), file)
        if previous != file:
            raise ValueError(
                f"conflicting artifact records for one path: {previous.path!r} and {file.path!r}"
            )
    return tuple(seen.values())


def _report(store: ModelStore, problems: list[tuple[Artifact, str]]) -> str:
    lines = "; ".join(f"{artifact.path}: {problem}" for artifact, problem in problems)
    return f"model files in {store.root} ({store.mode}) are missing or invalid: {lines}"


def resolve_model_store(
    app_data_dir: Path, *, override: Path | None = None, dev_repo_root: Path | None = None,
) -> ModelStore:
    """Pick the model store; an invalid location fails rather than falling back."""

    def absolute(path: Path, what: str) -> Path:
        path = Path(path)
        if not path.is_absolute():
            raise ModelSetupError(f"{what} must be an absolute path, got {str(path)!r}")
        return path

    def existing_dir(path: Path, what: str) -> Path:
        try:
            real = path.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ModelSetupError(f"{what} {str(path)!r} does not exist: {exc}") from exc
        if not real.is_dir():
            raise ModelSetupError(f"{what} {str(path)!r} is not a directory")
        return real

    if dev_repo_root is not None:
        models = absolute(dev_repo_root, "the developer repository root") / "models"
        try:
            with _open_dir(models) as fd:
                info = os.fstat(fd)
        except OSError as exc:
            raise ModelSetupError(
                f"{str(models)!r} must be an existing real directory (the repo models/ folder): {exc}"
            ) from exc
        if override is None:
            store = ModelStore(root=models, mode="developer_repo")
            store._dev_binding = (models, info.st_dev, info.st_ino)
            return store
        real = existing_dir(absolute(override, "the model folder override"), "model override")
        real_models = models.resolve()
        if real != real_models and real_models not in real.parents:
            raise ModelSetupError(
                f"a development model override must be inside {str(models)!r}, "
                f"got {str(override)!r}"
            )
        return ModelStore(root=real, mode="predownloaded")
    if override is not None:
        real = existing_dir(absolute(override, "the model folder override"), "model override")
        return ModelStore(root=real, mode="predownloaded")
    app_data = absolute(app_data_dir, "the app-data folder")
    return ModelStore(root=app_data / "models", mode="app_data")


def verify_model_files(
    store: ModelStore, files: tuple[Artifact, ...],
) -> tuple[VerifiedArtifact, ...]:
    """Check every file's size and SHA-256; raise one error that lists all problems."""
    verified: list[VerifiedArtifact] = []
    problems: list[tuple[Artifact, str]] = []
    for artifact in _unique_artifacts(files):
        path, problem = _inspect(store.root, artifact)
        if problem is None:
            verified.append(VerifiedArtifact(artifact=artifact, local_path=path))
        else:
            problems.append((artifact, problem))
    if problems:
        raise ModelSetupError(_report(store, problems))
    return tuple(verified)


def plan_downloads(
    store: ModelStore, files: tuple[Artifact, ...], *, purpose: str,
) -> DownloadPlan:
    """List the missing or invalid artifacts, read-only and sorted by path."""
    _check_purpose(purpose)
    problems = [
        (artifact, problem) for artifact in _unique_artifacts(files)
        if (problem := _inspect(store.root, artifact)[1]) is not None
    ]
    if problems and store.mode == "predownloaded":
        raise ModelSetupError(
            _report(store, problems)
            + ". The predownloaded folder is read-only; fix its files or unset the override."
        )
    planned = tuple(sorted((artifact for artifact, _ in problems), key=lambda a: a.path))
    return DownloadPlan(
        store=store, files=planned, total_bytes=sum(a.size_bytes for a in planned),
        purpose=purpose,
    )


# -------------------------------------------------------------------- downloads


@contextlib.contextmanager
def _store_lock(root: Path, root_fd: int) -> Iterator[Callable[[], None]]:
    import fcntl

    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(_LOCK_FILE, flags, 0o644, dir_fd=root_fd)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ModelSetupError(f"{str(root / _LOCK_FILE)!r} must be a regular file")
        try:
            # Also lock the directory, so replacing the named lock cannot permit
            # a second Archivist downloader to enter the same store.
            fcntl.flock(root_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ModelSetupError(
                f"another model download holds {str(root / _LOCK_FILE)!r}; wait for it to finish"
            ) from exc

        def check_lock() -> None:
            _check_directory(root, root_fd)
            _check_entry(root_fd, _LOCK_FILE, os.fstat(fd))

        check_lock()
        yield check_lock
    finally:
        os.close(fd)  # The directory is also closed by the caller.


def _ledger_cells(line: str) -> list[str] | None:
    if not (line.startswith("| ") and line.endswith(" |")) or len(line) < 4:
        return None
    cells = [[]]
    chars = iter(line[2:-2])
    for char in chars:
        if char == "\\":
            following = next(chars, "")
            if following not in ("\\", "|"):
                cells[-1].append(char)
            cells[-1].append(following)
        elif char == "|":
            cells.append([])
        else:
            cells[-1].append(char)
    fields = ["".join(cell) for cell in cells]
    for index in range(len(fields)):
        field = fields[index]
        if index:
            if not field.startswith(" "):
                return None
            field = field[1:]
        if index != len(fields) - 1:
            if not field.endswith(" "):
                return None
            field = field[:-1]
        fields[index] = field
    return fields


def _ledger_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("|", "\\|")


def _web_url(url: str) -> tuple[str, str, int | None]:
    """Parse a credential-free HTTP(S) URL without silently stripping controls."""
    if any(char.isspace() or ord(char) < 32 or char == "\x7f" for char in url) or "\\" in url:
        raise ValueError("URL contains whitespace, controls or a backslash")
    parsed = urlsplit(url)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname
            or parsed.username is not None or parsed.password is not None):
        raise ValueError("expected an HTTP(S) URL with a host and no user information")
    return parsed.scheme, parsed.hostname, parsed.port


def _ledger_rows(text: str) -> tuple[list[tuple[str, str, int]], int]:
    """Parse the ledger; return its rows and the line index after the last row."""
    lines = text.splitlines()
    start = next((index for index, line in enumerate(lines) if line.lstrip().startswith("|")), None)
    if start is None or lines[start] != _LEDGER_HEADER or (
        start + 1 >= len(lines) or lines[start + 1] != _LEDGER_RULE
    ):
        raise ModelSetupError(
            f"the ledger table must start with {_LEDGER_HEADER!r} and {_LEDGER_RULE!r}"
        )
    rows: list[tuple[str, str, int]] = []
    end = start + 2
    while end < len(lines) and lines[end].startswith("|"):
        cells = _ledger_cells(lines[end])
        if cells is None or len(cells) != 4:
            raise ModelSetupError(f"malformed ledger row on line {end + 1}: {lines[end]!r}")
        file, url, size, purpose = cells
        try:
            _model_path(file)
            _web_url(url)
            _check_purpose(purpose)
            if re.fullmatch(r"[0-9]+", size) is None:
                raise ValueError("size must contain decimal digits")
            count = int(size)
        except ValueError as exc:
            raise ModelSetupError(
                f"invalid ledger row on line {end + 1}: {lines[end]!r}: {exc}"
            ) from exc
        rows.append((file, url, count))
        end += 1
    if any(line.strip() for line in lines[end:]):
        raise ModelSetupError("only blank lines may follow the ledger table")
    return rows, end


def _untracked_bytes(root_fd: int, tracked: set[tuple[str, int]]) -> int:
    def walk(fd: int, prefix: str) -> int:
        total = 0
        for name in os.listdir(fd):
            relative = prefix + name
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if relative in _UNCOUNTED:
                if not stat.S_ISREG(info.st_mode):
                    raise OSError(f"reserved entry {relative!r} must be a regular file")
                continue
            if stat.S_ISDIR(info.st_mode):
                child = _open_child(fd, name)
                try:
                    if not os.path.samestat(info, os.fstat(child)):
                        raise OSError(f"directory {relative!r} changed during accounting")
                    total += walk(child, relative + "/")
                    _check_entry(fd, name, info)
                finally:
                    os.close(child)
            elif stat.S_ISREG(info.st_mode) and (relative, info.st_size) not in tracked:
                total += info.st_size
        return total

    before = os.fstat(root_fd)
    total = walk(root_fd, "")
    if _fingerprint(before) != _fingerprint(os.fstat(root_fd)):
        raise OSError("store changed during accounting")
    return total


def _new_temp(parent: int, prefix: str, suffix: str) -> tuple[int, str]:
    # O_EXCL keeps staging isolated; relative opens are tied to the directory
    # already checked, not to paths a caller can replace with a symlink.
    name = f"{prefix}{uuid.uuid4().hex}{suffix}"
    fd = os.open(name, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
    return fd, name


def _discard_temp(parent: int, name: str, fd: int) -> None:
    with contextlib.suppress(FileNotFoundError):
        if os.path.samestat(os.fstat(fd), os.stat(name, dir_fd=parent, follow_symlinks=False)):
            os.unlink(name, dir_fd=parent)


def _reserve(root: Path, root_fd: int, plan: DownloadPlan, check_lock: Callable[[], None]) -> None:
    """Reconcile, record and durably publish ledger reservations before transfer."""
    try:
        fd = os.open(_LEDGER, _READ_FLAGS, dir_fd=root_fd)
        with os.fdopen(fd, "r", encoding="utf-8") as ledger:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise ModelSetupError("the ledger must be a regular file")
            text = ledger.read()
            _check_entry(root_fd, _LEDGER, info)
            rows, end = _ledger_rows(text)
            reservations = set(rows)
            untracked = _untracked_bytes(root_fd, {(file, size) for file, _url, size in rows})
            new = [a for a in plan.files if (a.path, a.url, a.size_bytes) not in reservations]
            reserved = sum(size for _file, _url, size in reservations)
            total = reserved + sum(a.size_bytes for a in new) + untracked
            if total > DEV_DOWNLOAD_CAP_BYTES:
                raise ModelSetupError(
                    f"{total} bytes ({reserved} reserved, {untracked} untracked, "
                    f"{total - reserved - untracked} new) would exceed the developer cap of "
                    f"{DEV_DOWNLOAD_CAP_BYTES} bytes; nothing was downloaded"
                )
            if not new:
                check_lock()
                _check_entry(root_fd, _LEDGER, info)
                os.fsync(fd)
                os.fsync(root_fd)
                return
            purpose = _ledger_escape(plan.purpose)
            added = [
                f"| {_ledger_escape(a.path)} | {_ledger_escape(a.url)} | {a.size_bytes} | {purpose} |"
                for a in new
            ]
            lines = text.splitlines()
            updated = "\n".join([*lines[:end], *added, *lines[end:]]) + "\n"
            temp_fd, temp = _new_temp(root_fd, ".DOWNLOADS.md.", ".tmp")
            try:
                with os.fdopen(os.dup(temp_fd), "w", encoding="utf-8", newline="\n") as out:
                    out.write(updated)
                    out.flush()
                    os.fchmod(temp_fd, stat.S_IMODE(info.st_mode) & 0o777)
                    os.fsync(temp_fd)
                check_lock()
                _check_entry(root_fd, _LEDGER, info)
                _check_entry(root_fd, temp, os.fstat(temp_fd))
                os.replace(temp, _LEDGER, src_dir_fd=root_fd, dst_dir_fd=root_fd)
                os.fsync(root_fd)
            finally:
                try:
                    _discard_temp(root_fd, temp, temp_fd)
                finally:
                    os.close(temp_fd)
    except (OSError, UnicodeError, ModelSetupError) as exc:
        raise ModelSetupError(f"hard stop: cannot reserve {root / _LEDGER}: {exc}; tell the lead") from exc


def _check_download_url(url: str) -> None:
    try:
        scheme, host, port = _web_url(url)
        if scheme != "https":
            raise ValueError("non-HTTPS model URL")
        if port not in (None, 443) or "#" in url or not (
            host == "huggingface.co" or host == "cdn-lfs.huggingface.co"
            or re.fullmatch(r"[a-z0-9-]+(?:\.[a-z0-9-]+)*\.hf\.co", host)
        ):
            raise ValueError("outside the public Hugging Face download scope")
    except ValueError as exc:
        raise ModelSetupError(f"refusing model URL: {exc}") from exc


class _HttpsRedirects(urllib.request.HTTPRedirectHandler):
    def http_error_302(self, req, fp, code, msg, headers):  # type: ignore[no-untyped-def]
        # urllib's implementation drains the redirect body with an unbounded
        # read. A redirect has no artifact bytes for us; close it unread.
        try:
            location = headers.get("Location") or headers.get("URI")
            if not location:
                raise ModelSetupError("model download redirect has no destination")
            if any(char.isspace() or ord(char) < 32 for char in location):
                raise ModelSetupError("model download redirect contains whitespace or controls")
            newurl = urljoin(req.full_url, quote(location, safe="!#$%&'()*+,/:;=?@[]|~\\"))
            redirected = self.redirect_request(req, fp, code, msg, headers, newurl)
            visited = getattr(req, "redirect_dict", {})
            if visited.get(newurl, 0) >= self.max_repeats or len(visited) >= self.max_redirections:
                raise ModelSetupError("model download exceeded the redirect limit")
            visited[newurl] = visited.get(newurl, 0) + 1
            redirected.redirect_dict = visited
        finally:
            fp.close()
        return self.parent.open(redirected, timeout=req.timeout)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        _check_download_url(newurl)
        # A fresh request carries only our fixed headers and the byte range
        # generated for this retry, never cookies, auth, or other headers.
        download_headers = dict(_DOWNLOAD_HEADERS)
        if byte_range := req.get_header("Range"):
            if re.fullmatch(r"bytes=[1-9][0-9]*-", byte_range) is None:
                raise ModelSetupError("invalid model download range request")
            download_headers["Range"] = byte_range
        return urllib.request.Request(newurl, headers=download_headers)


def _check_response_range(response: Any, offset: int, size: int | None) -> None:
    def values(header: str) -> list[str]:
        return [value.strip(" \t") for value in response.headers.get_all(header, [])]

    if offset:
        if response.status != 206:
            raise ModelSetupError(f"server did not honor the model download range at byte {offset}")
        assert size is not None
        expected_range = f"bytes {offset}-{size - 1}/{size}"
        if values("Content-Range") != [expected_range]:
            raise ModelSetupError(f"invalid Content-Range for model download at byte {offset}")
    elif response.status != 200 or values("Content-Range"):
        raise ModelSetupError(f"expected a full model response (HTTP {response.status})")
    content_length = values("Content-Length")
    if size is not None and content_length and content_length != [str(size - offset)]:
        raise ModelSetupError(f"unexpected Content-Length for model download at byte {offset}")
    encoding = values("Content-Encoding")
    if encoding and [value.lower() for value in encoding] != ["identity"]:
        raise ModelSetupError("the model server did not honor identity encoding")


def _https_transport(url: str, *, size: int | None = None) -> Iterator[bytes]:
    """Stream a pinned URL, resuming only explicit, exact byte ranges."""
    _check_download_url(url)
    import ssl

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_default_certs()
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=context),
        _HttpsRedirects(),
    )
    offset = 0
    transient = (TimeoutError, ConnectionError, http.client.IncompleteRead, ssl.SSLEOFError)
    for attempt in range(_HTTPS_RETRIES + 1):
        headers = dict(_DOWNLOAD_HEADERS)
        if offset:
            headers["Range"] = f"bytes={offset}-"
        # Always start from the immutable source URL, not a possibly expired
        # signed CDN URL. The scope checks apply on every attempt and redirect.
        request = urllib.request.Request(url, headers=headers)
        try:
            with opener.open(request, timeout=60) as response:
                _check_download_url(response.geturl())
                _check_response_range(response, offset, size)
                while True:
                    limit = _CHUNK if size is None else min(_CHUNK, size - offset + 1)
                    chunk = response.read(limit)
                    if not chunk:
                        if size is None or offset == size:
                            break
                        raise http.client.IncompleteRead(b"", size - offset)
                    if size is not None and len(chunk) > size - offset:
                        raise ModelSetupError(f"model response exceeds the expected {size} bytes")
                    offset += len(chunk)
                    yield chunk
            return
        except urllib.error.HTTPError as exc:
            exc.close()
            # The original urllib exception may include a signed Location.
            raise ModelSetupError(f"model download failed with HTTP status {exc.code}") from None
        except (OSError, http.client.HTTPException, ValueError) as exc:
            reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
            if (size is not None and offset < size and attempt < _HTTPS_RETRIES
                    and isinstance(reason, transient)):
                continue
            raise ModelSetupError(
                f"HTTPS model download failed at byte {offset} ({type(reason).__name__})"
            ) from None


def _transfer_one(
    root: Path, root_fd: int, staging_fd: int, artifact: Artifact, transport: Transport | None,
    check_lock: Callable[[], None],
) -> VerifiedArtifact:
    parts = tuple(artifact.path.split("/"))
    target = root.joinpath(*parts)
    try:
        with _descend(root_fd, parts[:-1], create=True) as parent_fd:
            def check_paths() -> None:
                check_lock()
                _check_directory(target.parent, parent_fd)
                _check_directory(root / _STAGING, staging_fd)

            check_paths()
            fd, temp = _new_temp(staging_fd, "download-", ".part")
            try:
                received = 0
                chunks = (_https_transport(artifact.url, size=artifact.size_bytes)
                          if transport is None else transport(artifact.url))
                with os.fdopen(os.dup(fd), "wb") as out:
                    try:
                        for chunk in chunks:
                            if not isinstance(chunk, (bytes, bytearray, memoryview)):
                                raise ModelSetupError(f"transport returned {type(chunk).__name__}")
                            view = memoryview(chunk)
                            received += view.nbytes
                            if received > artifact.size_bytes:
                                raise ModelSetupError(
                                    f"{artifact.path}: more than the expected {artifact.size_bytes} bytes"
                                )
                            check_paths()
                            out.write(view if view.c_contiguous else view.tobytes())
                    finally:
                        close = getattr(chunks, "close", None)
                        if callable(close):
                            close()
                    out.flush()
                if received != artifact.size_bytes:
                    raise ModelSetupError(
                        f"{artifact.path}: received {received} bytes, expected {artifact.size_bytes}"
                    )
                os.fchmod(fd, 0o644)
                info = _read_verified(fd, root / _STAGING / temp, artifact, cached=False)
                os.fsync(fd)
                check_paths()
                if _inspect(root, artifact)[1] is not None:
                    check_paths()
                    _check_entry(staging_fd, temp, info)
                    os.replace(temp, parts[-1], src_dir_fd=staging_fd, dst_dir_fd=parent_fd)
                    try:
                        os.fsync(parent_fd)
                        os.fsync(staging_fd)
                        # Rename can update ctime. Verify that the published inode
                        # is still ours before remembering the new fingerprint.
                        published = os.fstat(fd)
                        if (published.st_size, published.st_mtime_ns) != (info.st_size, info.st_mtime_ns):
                            raise OSError("staged model changed during publication")
                        _check_entry(parent_fd, parts[-1], published)
                        check_paths()
                    except BaseException as exc:
                        try:
                            _discard_temp(parent_fd, parts[-1], fd)
                            os.fsync(parent_fd)
                        except OSError as cleanup:
                            exc.add_note(f"could not undo model publication: {cleanup}")
                        raise
                    _remember(target, published, artifact.sha256)
                else:
                    check_paths()
                return VerifiedArtifact(artifact=artifact, local_path=target)
            finally:
                try:
                    _discard_temp(staging_fd, temp, fd)
                finally:
                    os.close(fd)
    except Exception as exc:
        if isinstance(exc, ModelSetupError):
            raise
        raise ModelSetupError(
            f"downloading {artifact.path} failed (refusing unsafe paths outside the store): {exc}"
        ) from exc


def download_models(
    plan: DownloadPlan, consent: DownloadConsent, *, transport: Transport | None = None,
) -> tuple[VerifiedArtifact, ...]:
    """Transfer exactly the consented plan into its store; return its verified files."""
    if not plan.files:
        return ()
    if consent.approved is not True:
        raise ModelSetupError("model download was not approved; nothing was downloaded")
    if consent.plan != plan:
        raise ModelSetupError("the consent is for a different download plan; confirm again")
    store = plan.store
    root = store.root
    if store.mode == "predownloaded":
        raise ModelSetupError(f"{str(root)!r} is a read-only predownloaded model folder")
    if store.mode not in ("developer_repo", "app_data"):
        raise ModelSetupError(f"invalid model store mode {store.mode!r}")
    if not isinstance(root, Path) or not root.is_absolute() or ".." in root.parts:
        raise ModelSetupError(f"invalid model store root {str(root)!r}")
    try:
        repo_models = Path(__file__).resolve().parent.parent / "models"
        if store.mode == "app_data" and root.is_relative_to(repo_models):
            raise ModelSetupError("hard stop: repository models require developer accounting")
        if store.mode == "developer_repo" and (
            store._dev_binding is None or store._dev_binding[0] != root
        ):
            raise ModelSetupError("hard stop: resolve the developer repository model store first")
        # Recheck records at the write boundary, including copied Pydantic records.
        for artifact in plan.files:
            if not isinstance(artifact, Artifact):
                raise ModelSetupError("the download plan contains an invalid artifact")
            Artifact.model_validate(artifact.model_dump())
            _model_path(artifact.path)
            _check_download_url(artifact.url)
        with _open_dir(root, create=store.mode == "app_data") as root_fd:
            if store.mode == "developer_repo":
                info = os.fstat(root_fd)
                if store._dev_binding != (root, info.st_dev, info.st_ino):
                    raise ModelSetupError("hard stop: the developer repository model directory changed")
            with _store_lock(root, root_fd) as check_lock:
                current = plan_downloads(store, plan.files, purpose=plan.purpose)
                if current != plan:
                    raise ModelSetupError(
                        "the model files changed since the download was planned; plan and confirm again"
                    )
                check_lock()
                if store.mode == "developer_repo":
                    _reserve(root, root_fd, plan, check_lock)
                staging_fd = _open_child(root_fd, _STAGING, create=True)
                try:
                    results = tuple(
                        _transfer_one(root, root_fd, staging_fd, artifact, transport, check_lock)
                        for artifact in plan.files
                    )
                    check_lock()
                    problems = [
                        (file.artifact, problem) for file in results
                        if (problem := _inspect(root, file.artifact, cached=True)[1]) is not None
                    ]
                    if problems:
                        raise ModelSetupError(_report(store, problems))
                    return results
                finally:
                    os.close(staging_fd)
    except (OSError, ValueError) as exc:
        raise ModelSetupError(f"cannot prepare model downloads in {str(root)!r}: {exc}") from exc


# ------------------------------------------------------------- llama.cpp loader


class LlamaProfileSettings(_Record):
    """Exact llama.cpp settings of one catalog profile (paths are artifact paths)."""

    model_path: Annotated[str, Field(min_length=1)]
    n_ctx: Annotated[int, Field(gt=0)]
    n_batch: Annotated[int, Field(gt=0)]
    n_ubatch: Annotated[int, Field(gt=0)]
    embedding: bool
    pooling_type: int | None
    flash_attn: bool
    chat_format: str | None
    projector_path: str | None
    chat_handler: str | None
    min_free_vram_bytes: Annotated[int, Field(ge=0)]
    cpu_retrieval: bool = False

    @model_validator(mode="after")
    def _validate_projector(self) -> LlamaProfileSettings:
        if (self.projector_path is None) != (self.chat_handler is None):
            raise ValueError("projector_path and chat_handler must be set together")
        if self.projector_path == self.model_path:
            raise ValueError("the projector must be a separate file from the model")
        return self


class LlamaCppHandle:
    """A resident ``llama_cpp.Llama`` (plus optional vision projector)."""

    def __init__(
        self, profile_id: str, roles: tuple[Role, ...], llama: Any, chat_handler: Any = None,
    ) -> None:
        self._profile_id = profile_id
        self._roles = roles
        self._llama: Any = llama
        self._chat_handler: Any = chat_handler

    @property
    def profile_id(self) -> str:
        return self._profile_id

    @property
    def roles(self) -> tuple[Role, ...]:
        return self._roles

    @property
    def llama(self) -> Any:
        if self._llama is None:
            raise ModelRuntimeError(f"the {self._profile_id!r} model handle is closed")
        return self._llama

    def close(self) -> None:
        llama, handler = self._llama, self._chat_handler
        self._llama = self._chat_handler = None
        failures: list[BaseException] = []
        if handler is not None:
            try:
                handler._exit_stack.close()
                # 0.3.19 checks vision support before registering mtmd_free.
                # Clean up a context left behind if that check failed.
                if getattr(handler, "mtmd_ctx", None) is not None:
                    handler._mtmd_cpp.mtmd_free(handler.mtmd_ctx)
                    handler.mtmd_ctx = None
            except BaseException as exc:
                failures.append(exc)
        if llama is not None:
            try:
                llama.close()
            except BaseException as exc:
                failures.append(exc)
        if failures:
            raise ModelRuntimeError(
                f"closing {self._profile_id!r} failed: {failures[0]!r}"
            ) from failures[0]


_LOG_LOCK = threading.Lock()
# A failed restoration leaves a native callback pointer whose Python callable
# must outlive the process-wide hook, even after the failed load exits.
_FAILED_LOG_CALLBACKS: list[Any] = []


def _single_gguf(fd: int, size: int, *names: str) -> bool:
    """Reject native shard discovery, including GGUFs renamed after export."""
    if any(re.search(r"-\d+-of-\d+\.gguf$", name, flags=re.IGNORECASE) for name in names):
        raise ValueError("split GGUFs are not supported")
    if os.pread(fd, 4, 0) != b"GGUF":
        return False
    offset = 4

    def skip(count: int) -> None:
        nonlocal offset
        if count > size - offset:
            raise ValueError("truncated GGUF metadata")
        offset += count

    def read(count: int) -> bytes:
        at = offset
        skip(count)
        data = os.pread(fd, count, at)
        if len(data) != count:
            raise ValueError("truncated GGUF metadata")
        return data

    version = read(4)
    endian = "<"
    if version == b"\x00\x00\x00\x03":
        endian = ">"
    elif version not in (b"\x02\x00\x00\x00", b"\x03\x00\x00\x00"):
        raise ValueError("unsupported GGUF version")

    def integer(fmt: str, length: int) -> int:
        return struct.unpack(endian + fmt, read(length))[0]

    widths = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    skip(8)  # tensor count
    for _ in range(integer("Q", 8)):
        key_length = integer("Q", 8)
        if not 0 < key_length <= 65535:
            raise ValueError("invalid GGUF metadata key length")
        key = read(key_length)
        if b"\0" in key:
            raise ValueError("invalid GGUF metadata key")
        if key in (b"split.count", b"split.no", b"split.tensors.count"):
            raise ValueError("split GGUFs are not supported")
        dtype = integer("I", 4)
        count = 1
        if dtype == 9:
            dtype, count = integer("I", 4), integer("Q", 8)
        if dtype == 8:
            for _ in range(count):
                skip(integer("Q", 8))
        elif dtype in widths:
            skip(count * widths[dtype])
        else:
            raise ValueError(f"unknown GGUF metadata type {dtype}")
    return True


@contextlib.contextmanager
def _revalidate(file: VerifiedArtifact) -> Iterator[tuple[Path, int, bool]]:
    path = file.local_path
    try:
        parts = tuple(_model_path(file.artifact.path).split("/"))
        root = path.parents[len(parts) - 1] if path.parts[-len(parts):] == parts else path.parent
        with _open_artifact(root, path) as (real, fd):
            info = _read_verified(fd, real, file.artifact, cached=True)
            gguf = _single_gguf(fd, info.st_size, path.name, real.name)
            yield real, fd, gguf
    except (OSError, ValueError, RuntimeError) as exc:
        raise ModelRuntimeError(f"model file {str(path)!r} failed verification: {exc}") from exc
    _remember(real, info, file.artifact.sha256)


def _cuda_index(gpu_uuid: str) -> int:
    """Resolve the selected NVML UUID in CUDA's own effective ordinal space."""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")

        def check(operation: str, *args: Any) -> None:
            if (status := getattr(cuda, operation)(*args)) != 0:
                raise OSError(f"{operation} failed with CUDA status {status}")

        check("cuInit", 0)
        count = ctypes.c_int()
        check("cuDeviceGetCount", ctypes.byref(count))
        for index in range(count.value):
            device = ctypes.c_int()
            identity = (ctypes.c_ubyte * 16)()
            check("cuDeviceGet", ctypes.byref(device), index)
            check("cuDeviceGetUuid_v2", ctypes.byref(identity), device)
            if f"GPU-{uuid.UUID(bytes=bytes(identity))}".casefold() == gpu_uuid.casefold():
                return index
    except (AttributeError, OSError) as exc:
        raise ModelRuntimeError(f"cannot establish CUDA identity for {gpu_uuid!r}: {exc}") from exc
    raise ModelRuntimeError(f"NVIDIA device {gpu_uuid!r} is not visible to CUDA")


def _placement_problem(model_log: str, vision_log: str, index: int, *, native: bool) -> str | None:
    requested = f"CUDA{index}"
    layers = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", model_log)
    if not layers or any(done != total or total == "0" for done, total in layers):
        return f"llama.cpp did not report full GPU offload ({layers or 'no report'})"
    # The standard text contains explicit backend names for allocations; an
    # N/N layer summary alone does not prove weights, cache or compute placement.
    cache_reported = False
    for category in ("model", "KV", "RS", "compute"):
        backends = re.findall(
            rf"^.*?:\s*(\S+)\s+{category} buffer size\s*=\s*(\d+(?:\.\d+)?) MiB",
            model_log, flags=re.MULTILINE,
        )
        active = {name for name, size in backends if float(size) > 0}
        allowed = {requested, "CUDA_Host"} if category == "compute" else {requested}
        if active - allowed:
            return f"{category} buffers not on {requested}: {sorted(active - allowed)!r}"
        # RS is present only for recurrent models. KV may likewise be replaced
        # by recurrent state; check whichever cache buffers the model reports.
        if native and category in ("model", "compute") and requested not in active:
            return f"no {requested} {category} buffer placement evidence"
        if category in ("KV", "RS") and requested in active:
            cache_reported = True
    if native and not cache_reported and not re.search(r"causal_attn\s*=\s*0\b", model_log):
        # A non-causal encoder (BERT-style embedder or cross-encoder) allocates no
        # KV/state cache at all, so there is nothing whose placement could be checked.
        return f"no {requested} KV/state buffer placement evidence"
    devices = re.findall(r"using device (CUDA\d+)\b", model_log)
    if any(device != requested for device in devices):
        return f"llama.cpp selected a device other than {requested}: {devices!r}"
    fallbacks = re.findall(
        r"assigned to device (\S+) but .* assigned to device ([\w_]+)", model_log,
    )
    if any(wanted != actual or actual != requested for wanted, actual in fallbacks):
        return "GPU operations were assigned to a different backend"
    if vision_log:
        backends = re.findall(r"CLIP using (\S+) backend", vision_log)
        if not backends or any(name != requested for name in backends):
            return f"the vision projector is not on {requested} ({backends or 'no report'})"
    return None


def _device_index(gpu_uuid: str, profile: Profile, settings: LlamaProfileSettings) -> int:
    """Recheck the target device and host capacity with NVML/psutil; return its index."""
    try:
        import psutil
        import pynvml as nvml

        nvml.nvmlInit()
        try:
            count = nvml.nvmlDeviceGetCount()
            target = None
            for index in range(count):
                handle = nvml.nvmlDeviceGetHandleByIndex(index)
                if _nvml_text(nvml.nvmlDeviceGetUUID(handle)) == gpu_uuid:
                    capability = tuple(nvml.nvmlDeviceGetCudaComputeCapability(handle))
                    target = (index, nvml.nvmlDeviceGetMemoryInfo(handle).free, capability)
        finally:
            nvml.nvmlShutdown()
        total_ram = psutil.virtual_memory().total
    except Exception as exc:
        raise ModelRuntimeError(f"cannot inspect the NVIDIA device {gpu_uuid!r}: {exc}") from exc
    if target is None:
        raise ModelRuntimeError(f"NVIDIA device {gpu_uuid!r} is not visible; probe again")
    index, free, capability = target
    if "CUDA_VISIBLE_DEVICES" in os.environ or (
        count > 1 and os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"
    ):
        raise ModelRuntimeError(
            "several NVIDIA devices are visible: set CUDA_DEVICE_ORDER=PCI_BUS_ID and unset "
            "CUDA_VISIBLE_DEVICES so the device index matches NVML"
        )
    if profile.min_cuda_compute is not None and capability < profile.min_cuda_compute:
        raise ModelRuntimeError(
            f"{profile.id!r} needs CUDA compute {profile.min_cuda_compute}, device has {capability}"
        )
    if free < settings.min_free_vram_bytes:
        raise ModelRuntimeError(
            f"{profile.id!r} needs {settings.min_free_vram_bytes} bytes of free VRAM, "
            f"device has {free}"
        )
    if total_ram < profile.min_system_ram_bytes:
        raise ModelRuntimeError(
            f"{profile.id!r} needs {profile.min_system_ram_bytes} bytes of RAM, "
            f"host has {total_ram}"
        )
    return index


class _TensorBufferOverride(ctypes.Structure):
    _fields_ = [("pattern", ctypes.c_char_p), ("buft", ctypes.c_void_p)]


@contextlib.contextmanager
def _offload_token_embedding(bindings: Any, index: int) -> Iterator[None]:
    """Set one 0.3.19-only C parameter omitted by the high-level constructor.

    Caller holds _LOG_LOCK. Other threads calling the library during this scope
    still get unmodified defaults. The initializer sets the parameters only after
    its usual backend initialization, so querying the registered CUDA device here
    neither forces CUDA initialization early nor selects a host buffer type.
    """
    defaults = bindings.llama_model_default_params
    owner = threading.get_ident()
    installed = False

    def with_override() -> Any:
        nonlocal installed
        params = defaults()
        if installed or threading.get_ident() != owner:
            return params
        lib = bindings._lib
        device_by_name = lib.ggml_backend_dev_by_name
        device_by_name.argtypes, device_by_name.restype = [ctypes.c_char_p], ctypes.c_void_p
        buffer_type = lib.ggml_backend_dev_buffer_type
        buffer_type.argtypes, buffer_type.restype = [ctypes.c_void_p], ctypes.c_void_p
        buffer_name = lib.ggml_backend_buft_name
        buffer_name.argtypes, buffer_name.restype = [ctypes.c_void_p], ctypes.c_char_p
        name = f"CUDA{index}".encode("ascii")
        device = device_by_name(name)
        buft = buffer_type(device) if device else None
        if not buft or buffer_name(buft) != name or params.tensor_buft_overrides:
            raise ModelRuntimeError(f"cannot set exclusive token embedding placement on {name.decode()}")
        overrides = (_TensorBufferOverride * 2)()
        overrides[0] = _TensorBufferOverride(rb"^token_embd\.weight$", buft)
        params.tensor_buft_overrides = ctypes.cast(overrides, ctypes.c_void_p)
        # Keep the sentinel-terminated array alive with the params owner.
        params._archivist_tensor_buffer_overrides = overrides
        installed = True
        return params

    bindings.llama_model_default_params = with_override
    try:
        yield
        if not installed:
            raise ModelRuntimeError("the pinned llama.cpp build did not use the token embedding override")
    finally:
        bindings.llama_model_default_params = defaults


class LlamaCppBackend:
    """Real llama.cpp loader: explicit CPU retrieval or full GPU offload on one device."""

    def __init__(self, runtime_id: str, settings: Mapping[str, LlamaProfileSettings]) -> None:
        if not runtime_id:
            raise ValueError("runtime_id must be nonempty")
        self._runtime_id = runtime_id
        self._settings = dict(settings)
        for profile_id, item in self._settings.items():
            if not isinstance(item, LlamaProfileSettings):
                raise ValueError(f"settings for {profile_id!r} must be LlamaProfileSettings")

    def load(
        self, profile: Profile, files: tuple[VerifiedArtifact, ...], gpu_uuid: str,
    ) -> LlamaCppHandle:
        if profile.runtime_id != self._runtime_id:
            raise ModelRuntimeError(
                f"{profile.id!r} needs runtime {profile.runtime_id!r}, this backend is "
                f"{self._runtime_id!r}"
            )
        settings = self._settings.get(profile.id)
        if settings is None:
            raise ModelRuntimeError(f"no llama.cpp settings for profile {profile.id!r}")
        paths = tuple(file.artifact.path for file in files)
        expected = {settings.model_path, settings.projector_path} - {None}
        if paths != profile.artifact_paths or set(paths) != expected:
            raise ModelRuntimeError(
                f"files {paths!r} do not match profile {profile.id!r} and its settings"
            )
        handle: LlamaCppHandle | None = None
        try:
            with contextlib.ExitStack() as checked:
                opened = {
                    file.artifact.path: checked.enter_context(_revalidate(file)) for file in files
                }
                from archivist._cuda import preload_cuda12

                preload_cuda12()
                import llama_cpp
                import llama_cpp._logger

                if not llama_cpp.llama_supports_gpu_offload():
                    raise ModelRuntimeError("this llama-cpp-python build cannot offload to an NVIDIA GPU")
                index = _device_index(gpu_uuid, profile, settings)
                # Synthetic bindings in unit tests have no C library and accept
                # synthetic files. The native wheel must satisfy all placement
                # checks and open the exact verified descriptors, not aliases.
                bindings = getattr(llama_cpp, "llama_cpp", None)
                native = isinstance(getattr(bindings, "_lib", None), ctypes.CDLL)
                if native:
                    index = _cuda_index(gpu_uuid)
                local = {}
                for name, (real, fd, gguf) in opened.items():
                    if native:
                        if not gguf:
                            raise ModelRuntimeError(f"{name!r} is not a supported single GGUF")
                        pinned = f"/proc/self/fd/{fd}"
                        if not os.path.samestat(os.stat(pinned), os.fstat(fd)):
                            raise ModelRuntimeError(f"cannot pin verified GGUF {name!r}")
                        local[name] = pinned
                    else:
                        local[name] = str(real)
                roles = tuple(item.role for item in profile.roles)
                if settings.cpu_retrieval:
                    if roles not in (("embedding",), ("reranker",)) or not settings.embedding:
                        raise ModelRuntimeError("CPU placement is limited to retrieval profiles")
                    llama = llama_cpp.Llama(
                        model_path=local[settings.model_path], n_gpu_layers=0,
                        offload_kqv=False, op_offload=False, embedding=True,
                        pooling_type=settings.pooling_type, n_ctx=settings.n_ctx,
                        n_batch=settings.n_batch, n_ubatch=settings.n_ubatch,
                        flash_attn=settings.flash_attn, n_threads=4, n_threads_batch=4, verbose=False,
                    )
                    handle = LlamaCppHandle(profile.id, roles, llama)
                else:
                    handle = self._load(llama_cpp, profile.id, roles, settings, local, index, native=native)
            return handle
        except BaseException as exc:
            if handle is not None:  # A verified path changed during the native load.
                _failed_load_cleanup(handle, exc)
            if not isinstance(exc, Exception) or isinstance(exc, ModelRuntimeError):
                raise
            raise ModelRuntimeError(f"the llama.cpp CUDA backend cannot load {profile.id!r}: {exc}") from exc

    @staticmethod
    def _load(
        llama_cpp: Any, profile_id: str, roles: tuple[Role, ...],
        settings: LlamaProfileSettings, local: dict[str, str], index: int, *, native: bool,
    ) -> LlamaCppHandle:
        model_log: list[str] = []
        vision_log: list[str] = []
        llama = handler = None
        primary: BaseException | None = None
        restore_failures: list[BaseException] = []
        active = True
        with _LOG_LOCK:
            hooks: list[tuple[Any, Any]] = []

            def capture(setter: Any, log: list[str]) -> None:
                @llama_cpp.llama_log_callback
                def callback(level: int, text: bytes, user_data: Any) -> None:
                    if active and text:
                        log.append(text.decode("utf-8", "replace"))

                hooks.append((setter, callback))
                setter(callback, None)

            try:
                capture(llama_cpp.llama_log_set, model_log)
                if settings.chat_handler is not None:
                    from llama_cpp import llama_chat_format

                    try:
                        mtmd = importlib.import_module("llama_cpp.mtmd_cpp")
                    except ModuleNotFoundError:
                        if native:
                            raise
                    else:
                        capture(mtmd.mtmd_log_set, vision_log)
                        helper = getattr(mtmd, "mtmd_helper_log_set", None)
                        if helper is not None:
                            capture(helper, vision_log)
                    factory = getattr(llama_chat_format, settings.chat_handler, None)
                    if not (isinstance(factory, type)
                            and issubclass(factory, llama_chat_format.Llava15ChatHandler)):
                        raise ModelRuntimeError(f"unknown vision chat handler {settings.chat_handler!r}")
                    assert settings.projector_path is not None
                    handler = factory(clip_model_path=local[settings.projector_path], verbose=False)
                options: dict[str, Any] = {
                    "model_path": local[settings.model_path], "n_gpu_layers": -1,
                    "split_mode": llama_cpp.LLAMA_SPLIT_MODE_NONE, "main_gpu": index,
                    "n_ctx": settings.n_ctx, "n_batch": settings.n_batch, "n_ubatch": settings.n_ubatch,
                    "embedding": settings.embedding, "flash_attn": settings.flash_attn,
                    "chat_format": settings.chat_format, "chat_handler": handler, "verbose": False,
                }
                if settings.pooling_type is not None:
                    options["pooling_type"] = settings.pooling_type
                if native:
                    # Retain the partly initialized instance on constructor
                    # failure so native cleanup isn't left to __del__.
                    llama = llama_cpp.Llama.__new__(llama_cpp.Llama)
                    options.update(offload_kqv=True, op_offload=True)
                    if getattr(llama_cpp, "__version__", None) == "0.3.19":
                        with _offload_token_embedding(llama_cpp.llama_cpp, index):
                            llama_cpp.Llama.__init__(llama, **options)
                    else:
                        llama_cpp.Llama.__init__(llama, **options)
                else:
                    llama = llama_cpp.Llama(**options)
                if handler is not None:
                    handler._init_mtmd_context(llama)  # Never defer projector load to the first request.
                text = "".join(model_log)
                vision = "".join(vision_log) if native or vision_log else text
                if handler is not None and not vision:
                    vision = "\n"  # A requested projector must emit a placement report.
                problem = _placement_problem(text, vision if handler is not None else "",
                                             index, native=native)
                if problem is not None:
                    raise ModelRuntimeError(f"{profile_id!r}: {problem}; refusing a CPU split")
            except BaseException as exc:
                primary = exc
            finally:
                active = False
                for setter, callback in reversed(hooks):
                    try:
                        setter(llama_cpp._logger.llama_log_callback, None)
                    except BaseException as exc:
                        _FAILED_LOG_CALLBACKS.append(callback)
                        restore_failures.append(exc)

        handle = LlamaCppHandle(profile_id, roles, llama, handler)
        if primary is None and not restore_failures:
            return handle
        detail = primary if primary is not None else restore_failures[0]
        _failed_load_cleanup(handle, detail, restore_failures)
        if isinstance(detail, ModelRuntimeError) or not isinstance(detail, Exception):
            raise detail
        tail = " | ".join(line.strip() for line in "".join(model_log + vision_log).splitlines()[-5:])
        raise ModelRuntimeError(
            f"llama.cpp could not load {profile_id!r} fully on GPU {index} "
            f"(no CPU fallback; out of GPU memory?): {detail}; log: {tail}"
        ) from detail


def _failed_load_cleanup(
    handle: LlamaCppHandle, primary: BaseException, previous: Iterable[BaseException] = (),
) -> None:
    failures = [*previous, *_close_all((handle,))]
    if failures:
        descriptions = "; ".join(str(exc) for exc in failures)
        raise _FatalCleanupError(f"{primary}; cleanup after failed load failed: {descriptions}") from primary

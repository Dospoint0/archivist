"""Model runtime, model stores and explicit downloads (CAT-4 and CAT-5).

Nothing here imports an inference library, touches the GPU or opens a network
connection at import time. ``LlamaCppBackend`` imports ``llama_cpp`` only when it
loads a profile; ``download_models`` opens connections only for a consented plan.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import re
import stat
import tempfile
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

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
_LEDGER_HEADER = "| File | Source | Size (bytes) | Purpose |"
_LEDGER_RULE = "| --- | --- | --- | --- |"
_CHUNK = 1 << 20


class ModelSetupError(ArchivistError):
    """Model files could not be located, verified, accounted for or downloaded."""


class ModelRuntimeError(ArchivistError):
    """A model could not be loaded, borrowed or released."""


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
        paths = [file.path for file in self.files]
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
            failures = _close_all(reversed(handles))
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


def _sha256_file(path: Path) -> str:
    with open(path, "rb") as handle:
        return "sha256:" + hashlib.file_digest(handle, "sha256").hexdigest()


def _inspect(root: Path, artifact: Artifact) -> tuple[Path, str | None]:
    """Return the artifact's path in the store and a problem description, if any."""
    candidate = root.joinpath(*artifact.path.split("/"))
    try:
        real_root = root.resolve(strict=True)
    except FileNotFoundError:
        return candidate, "missing (the store folder does not exist)"
    except (OSError, RuntimeError) as exc:
        return candidate, f"store folder unreadable: {exc}"
    try:
        real = candidate.resolve(strict=True)
    except FileNotFoundError:
        return candidate, "missing"
    except (OSError, RuntimeError) as exc:
        return candidate, f"unreadable: {exc}"
    if real != real_root and real_root not in real.parents:
        return candidate, "symlink escapes the model store"
    try:
        info = os.stat(real)
        if not stat.S_ISREG(info.st_mode):
            return candidate, "not a regular file"
        if info.st_size != artifact.size_bytes:
            return candidate, f"size {info.st_size} bytes, expected {artifact.size_bytes}"
        digest = _sha256_file(real)
        after = os.stat(real)
    except OSError as exc:
        return candidate, f"unreadable: {exc}"
    if digest != artifact.sha256:
        return candidate, f"SHA-256 mismatch (found {digest}, expected {artifact.sha256})"
    if _fingerprint(after) != _fingerprint(info):
        return candidate, "changed while it was being verified"
    _remember(real, info, artifact.sha256)
    return candidate, None


def _unique_artifacts(files: Iterable[Artifact]) -> tuple[Artifact, ...]:
    seen: dict[str, Artifact] = {}
    for file in files:
        if not isinstance(file, Artifact):
            raise ValueError(f"expected an Artifact, got {type(file).__name__}")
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
        if models.is_symlink() or not models.is_dir():
            raise ModelSetupError(
                f"{str(models)!r} must be an existing real directory (the repo models/ folder)"
            )
        if override is None:
            return ModelStore(root=models, mode="developer_repo")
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
def _store_lock(root: Path) -> Iterator[None]:
    path = root / _LOCK_FILE
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags, 0o644)
    except OSError as exc:
        raise ModelSetupError(f"cannot open the store lock {str(path)!r}: {exc}") from exc
    try:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ModelSetupError(
                f"another model download holds {str(path)!r}; wait for it to finish"
            ) from exc
        yield
    finally:
        os.close(fd)  # Closing the descriptor releases the lock.


def _ledger_cells(line: str) -> list[str] | None:
    if not (line.startswith("| ") and line.endswith(" |")) or len(line) < 4:
        return None
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", line[2:-2])]


def _ledger_rows(text: str) -> tuple[list[tuple[str, str, int]], int]:
    """Parse the ledger; return its rows and the line index after the last row."""
    lines = text.splitlines()
    start = next((index for index, line in enumerate(lines) if line.startswith("|")), None)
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
        file, url, size, _purpose = cells
        try:
            _artifact_path(file)
        except ValueError as exc:
            raise ModelSetupError(f"invalid file in ledger line {end + 1}: {file!r}") from exc
        parsed = urlsplit(url)
        if parsed.scheme not in ("https", "http") or not parsed.netloc or any(
            char.isspace() for char in url
        ):
            raise ModelSetupError(f"invalid source URL in ledger line {end + 1}: {url!r}")
        if re.fullmatch(r"[0-9]+", size) is None:
            raise ModelSetupError(f"invalid size in ledger line {end + 1}: {size!r}")
        rows.append((file, url, int(size)))
        end += 1
    if any(line.strip() for line in lines[end:]):
        raise ModelSetupError("only blank lines may follow the ledger table")
    return rows, end


def _untracked_bytes(root: Path, tracked: set[tuple[str, int]]) -> int:
    def fail(exc: OSError) -> None:
        raise exc

    total = 0
    for folder, _dirs, names in os.walk(root, onerror=fail, followlinks=False):
        for name in names:
            full = os.path.join(folder, name)
            relative = os.path.relpath(full, root).replace(os.sep, "/")
            if relative in _UNCOUNTED:
                continue
            info = os.lstat(full)
            if stat.S_ISREG(info.st_mode) and (relative, info.st_size) not in tracked:
                total += info.st_size
    return total


def _reserve(root: Path, plan: DownloadPlan) -> None:
    """Check the developer 30 GB hard stop and append ledger rows (P-72)."""
    ledger = root / _LEDGER
    try:
        if not stat.S_ISREG(os.lstat(ledger).st_mode):
            raise ModelSetupError(f"{str(ledger)!r} must be a regular file")
        text = ledger.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ModelSetupError(
            f"hard stop: the download ledger {str(ledger)!r} is missing; tell the lead"
        ) from exc
    except (OSError, UnicodeError) as exc:
        raise ModelSetupError(f"hard stop: cannot read the ledger {str(ledger)!r}: {exc}") from exc
    try:
        rows, end = _ledger_rows(text)
    except ModelSetupError as exc:
        raise ModelSetupError(f"hard stop: {exc} ({str(ledger)!r}); tell the lead") from exc
    reservations = set(rows)
    try:
        untracked = _untracked_bytes(root, {(file, size) for file, _url, size in rows})
    except OSError as exc:
        raise ModelSetupError(
            f"hard stop: cannot account for files under {str(root)!r}: {exc}; tell the lead"
        ) from exc
    new = [a for a in plan.files if (a.path, a.url, a.size_bytes) not in reservations]
    reserved = sum(size for _file, _url, size in reservations)
    total = reserved + sum(a.size_bytes for a in new) + untracked
    if total > DEV_DOWNLOAD_CAP_BYTES:
        raise ModelSetupError(
            f"hard stop: {total} bytes ({reserved} reserved, {untracked} untracked, "
            f"{total - reserved - untracked} new) would exceed the developer cap of "
            f"{DEV_DOWNLOAD_CAP_BYTES} bytes; nothing was downloaded; tell the lead"
        )
    if not new:
        return
    purpose = plan.purpose.replace("|", "\\|")
    added = [f"| {a.path} | {a.url} | {a.size_bytes} | {purpose} |" for a in new]
    lines = text.splitlines()
    updated = "\n".join([*lines[:end], *added, *lines[end:]]) + "\n"
    fd, temp = tempfile.mkstemp(dir=root, prefix=".DOWNLOADS.md.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(updated)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, ledger)
    except OSError as exc:
        with contextlib.suppress(OSError):
            os.unlink(temp)
        raise ModelSetupError(f"cannot update the ledger {str(ledger)!r}: {exc}") from exc


class _HttpsRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        if urlsplit(newurl).scheme != "https":
            raise urllib.error.HTTPError(
                newurl, code, "refusing a redirect away from HTTPS", headers, fp,
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _https_transport(url: str) -> Iterator[bytes]:
    """Stream ``url`` over HTTPS only, without credentials."""
    if urlsplit(url).scheme != "https":
        raise ModelSetupError(f"refusing a non-HTTPS model URL: {url!r}")
    import ssl

    opener = urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=ssl.create_default_context()), _HttpsRedirects,
    )
    request = urllib.request.Request(url, headers={"User-Agent": "archivist-model-setup"})
    with opener.open(request, timeout=60) as response:
        if urlsplit(response.geturl()).scheme != "https":
            raise ModelSetupError(f"the download left HTTPS: {response.geturl()!r}")
        while chunk := response.read(_CHUNK):
            yield chunk


def _make_parent(root: Path, artifact: Artifact) -> Path:
    """Create the target's folders one by one, never following a link out of the store."""
    real_root = root.resolve(strict=True)
    folder = root
    for part in artifact.path.split("/")[:-1]:
        folder = folder / part
        if not os.path.lexists(folder):
            folder.mkdir()
        real = folder.resolve(strict=True)
        if real_root not in real.parents or not real.is_dir():
            raise ModelSetupError(
                f"{artifact.path!r} would be written outside {str(root)!r} or over a file"
            )
    return root.joinpath(*artifact.path.split("/"))


def _transfer_one(root: Path, staging: Path, artifact: Artifact, transport: Transport) -> Path:
    try:
        target = _make_parent(root, artifact)
        fd, temp_name = tempfile.mkstemp(dir=staging, prefix="download-", suffix=".part")
    except OSError as exc:
        raise ModelSetupError(f"cannot prepare {artifact.path!r} in {str(root)!r}: {exc}") from exc
    temp = Path(temp_name)
    try:
        out = os.fdopen(fd, "wb")
    except BaseException:
        os.close(fd)
        temp.unlink()
        raise
    try:
        digest = hashlib.sha256()
        received = 0
        chunks: Iterable[bytes] = ()
        try:
            chunks = transport(artifact.url)
            with out:
                for chunk in chunks:
                    if not isinstance(chunk, (bytes, bytearray, memoryview)):
                        raise ModelSetupError(f"transport returned {type(chunk).__name__}")
                    received += len(chunk)
                    if received > artifact.size_bytes:
                        raise ModelSetupError(
                            f"{artifact.path}: more than the expected {artifact.size_bytes} bytes"
                        )
                    digest.update(chunk)
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
        finally:
            close = getattr(chunks, "close", None)
            if callable(close):
                close()
        if received != artifact.size_bytes:
            raise ModelSetupError(
                f"{artifact.path}: received {received} bytes, expected {artifact.size_bytes}"
            )
        found = "sha256:" + digest.hexdigest()
        if found != artifact.sha256:
            raise ModelSetupError(
                f"{artifact.path}: SHA-256 mismatch (got {found}, expected {artifact.sha256})"
            )
        if _inspect(root, artifact)[1] is None:
            temp.unlink()  # Never overwrite a verified file that is already in place.
        else:
            os.chmod(temp, 0o644)
            os.replace(temp, target)
        info = os.stat(target)
        _remember(target.resolve(), info, artifact.sha256)
        return target
    except BaseException as exc:
        out.close()
        with contextlib.suppress(OSError):
            temp.unlink()
        if isinstance(exc, ModelSetupError) or not isinstance(exc, Exception):
            raise
        raise ModelSetupError(f"downloading {artifact.path} failed: {exc}") from exc


def download_models(
    plan: DownloadPlan, consent: DownloadConsent, *, transport: Transport | None = None,
) -> tuple[VerifiedArtifact, ...]:
    """Transfer exactly the consented plan into its store; return its verified files."""
    if not plan.files:
        return ()
    if not consent.approved:
        raise ModelSetupError("model download was not approved; nothing was downloaded")
    if consent.plan != plan:
        raise ModelSetupError("the consent is for a different download plan; confirm again")
    store = plan.store
    root = store.root
    if store.mode == "predownloaded":
        raise ModelSetupError(f"{str(root)!r} is a read-only predownloaded model folder")
    if store.mode == "app_data":
        try:
            root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ModelSetupError(f"cannot create the model folder {str(root)!r}: {exc}") from exc
    if not root.is_dir() or (store.mode == "developer_repo" and root.is_symlink()):
        raise ModelSetupError(f"the model store {str(root)!r} is not a usable directory")
    with _store_lock(root):
        current = plan_downloads(store, plan.files, purpose=plan.purpose)
        if current != plan:
            raise ModelSetupError(
                "the model files changed since the download was planned; plan and confirm again"
            )
        if store.mode == "developer_repo":
            _reserve(root, plan)
        staging = root / _STAGING
        try:
            staging.mkdir(exist_ok=True)
        except OSError as exc:
            raise ModelSetupError(f"cannot create {str(staging)!r}: {exc}") from exc
        if staging.is_symlink() or not staging.is_dir():
            raise ModelSetupError(f"{str(staging)!r} must be a real directory")
        fetch = transport if transport is not None else _https_transport
        return tuple(
            VerifiedArtifact(
                artifact=artifact, local_path=_transfer_one(root, staging, artifact, fetch),
            )
            for artifact in plan.files
        )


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
            except Exception as exc:
                failures.append(exc)
        if llama is not None:
            try:
                llama.close()
            except Exception as exc:
                failures.append(exc)
        if failures:
            raise ModelRuntimeError(
                f"closing {self._profile_id!r} failed: {failures[0]!r}"
            ) from failures[0]


_LOG_LOCK = threading.Lock()
_log_callback: Any = None  # Keep the ctypes callback alive while llama.cpp may call it.


def _revalidate(file: VerifiedArtifact) -> None:
    path = file.local_path
    try:
        info = os.stat(path)
        real = path.resolve(strict=True)
    except OSError as exc:
        raise ModelRuntimeError(f"model file {str(path)!r} is unavailable: {exc}") from exc
    if not stat.S_ISREG(info.st_mode) or info.st_size != file.artifact.size_bytes:
        raise ModelRuntimeError(f"model file {str(path)!r} changed size; run model setup again")
    with _FINGERPRINT_LOCK:
        cached = _FINGERPRINTS.get(str(real))
    if cached == (_fingerprint(info), file.artifact.sha256):
        return
    try:
        digest = _sha256_file(real)
    except OSError as exc:
        raise ModelRuntimeError(f"cannot read model file {str(path)!r}: {exc}") from exc
    if digest != file.artifact.sha256:
        raise ModelRuntimeError(f"model file {str(path)!r} failed SHA-256 verification")
    _remember(real, info, file.artifact.sha256)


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
    if count > 1 and (
        os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID" or "CUDA_VISIBLE_DEVICES" in os.environ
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


class LlamaCppBackend:
    """Real llama.cpp loader: full GPU offload on one device, or a typed failure."""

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
        for file in files:
            _revalidate(file)
        local = {file.artifact.path: str(file.local_path) for file in files}

        try:
            from archivist._cuda import preload_cuda12

            preload_cuda12()
            import llama_cpp
            import llama_cpp._logger
        except Exception as exc:
            raise ModelRuntimeError(f"the llama.cpp CUDA backend cannot start: {exc}") from exc
        if not llama_cpp.llama_supports_gpu_offload():
            raise ModelRuntimeError("this llama-cpp-python build cannot offload to an NVIDIA GPU")
        index = _device_index(gpu_uuid, profile, settings)
        roles = tuple(item.role for item in profile.roles)
        return self._load(llama_cpp, profile.id, roles, settings, local, index)

    @staticmethod
    def _load(
        llama_cpp: Any, profile_id: str, roles: tuple[Role, ...],
        settings: LlamaProfileSettings, local: dict[str, str], index: int,
    ) -> LlamaCppHandle:
        global _log_callback
        log: list[str] = []
        llama = handler = None
        with _LOG_LOCK:

            @llama_cpp.llama_log_callback
            def capture(level: int, text: bytes, user_data: Any) -> None:
                log.append(text.decode("utf-8", "replace") if text else "")

            _log_callback = capture
            llama_cpp.llama_log_set(capture, ctypes.c_void_p(0))
            try:
                if settings.chat_handler is not None:
                    from llama_cpp import llama_chat_format

                    factory = getattr(llama_chat_format, settings.chat_handler, None)
                    if not (isinstance(factory, type)
                            and issubclass(factory, llama_chat_format.Llava15ChatHandler)):
                        raise ModelRuntimeError(
                            f"unknown vision chat handler {settings.chat_handler!r}"
                        )
                    assert settings.projector_path is not None
                    handler = factory(clip_model_path=local[settings.projector_path], verbose=False)
                options: dict[str, Any] = {}
                if settings.pooling_type is not None:
                    options["pooling_type"] = settings.pooling_type
                llama = llama_cpp.Llama(
                    model_path=local[settings.model_path],
                    n_gpu_layers=-1,
                    split_mode=llama_cpp.LLAMA_SPLIT_MODE_NONE,
                    main_gpu=index,
                    n_ctx=settings.n_ctx,
                    n_batch=settings.n_batch,
                    n_ubatch=settings.n_ubatch,
                    embedding=settings.embedding,
                    flash_attn=settings.flash_attn,
                    chat_format=settings.chat_format,
                    chat_handler=handler,
                    verbose=False,
                    **options,
                )
                if handler is not None:
                    handler._init_mtmd_context(llama)  # Load the projector now, not lazily.
            except Exception as exc:
                with contextlib.suppress(Exception):
                    LlamaCppHandle(profile_id, roles, llama, handler).close()
                tail = " | ".join(line.strip() for line in "".join(log).splitlines()[-5:])
                if isinstance(exc, ModelRuntimeError):
                    raise
                raise ModelRuntimeError(
                    f"llama.cpp could not load {profile_id!r} fully on GPU {index} "
                    f"(no CPU fallback; out of GPU memory?): {exc}; log: {tail}"
                ) from exc
            finally:
                llama_cpp.llama_log_set(llama_cpp._logger.llama_log_callback, ctypes.c_void_p(0))

        handle = LlamaCppHandle(profile_id, roles, llama, handler)
        text = "".join(log)
        offloaded = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", text)
        problem = None
        if not offloaded or any(done != total or total == "0" for done, total in offloaded):
            problem = f"llama.cpp did not report full GPU offload ({offloaded or 'no report'})"
        elif handler is not None:
            backends = re.findall(r"CLIP using (\S+) backend", text)
            if not backends or any(name != f"CUDA{index}" for name in backends):
                problem = f"the vision projector is not on CUDA{index} ({backends or 'no report'})"
        if problem is not None:
            with contextlib.suppress(ModelRuntimeError):
                handle.close()
            raise ModelRuntimeError(f"{profile_id!r}: {problem}; refusing a CPU split")
        return handle

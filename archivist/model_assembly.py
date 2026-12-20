"""Assemble a release runtime from accepted evidence and verified local artifacts.

No model loading or installation happens here until a runtime borrow or an
explicitly consented setup, respectively. Bench tools are not a release registry.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, distribution
from importlib.resources import files as resources
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Annotated, Literal

from platformdirs import user_data_dir
from pydantic import BaseModel, ConfigDict, Field

from archivist.catalog import (
    Artifact, Backend, Catalog, HardwareInfo, ProbeError, Profile, Role, Selection, Solo,
    is_preset, load_catalog, probe_hardware, rank_models, select_models,
)
from archivist.model_adapters import RuntimeModelSet
from archivist.runtime import (
    DownloadConsent, DownloadPlan, LlamaCppBackend, LlamaProfileSettings,
    ModelHandle, ModelRuntimeError, ModelSetupError, ModelStore, RuntimeManager,
    VerifiedArtifact, _FatalCleanupError, _cuda_index, _failed_load_cleanup, _revalidate,
    download_models, plan_downloads, resolve_model_store, verify_model_files,
)

if TYPE_CHECKING:
    from archivist.convert.audio import ResidentSpeechModel, SpeechModel
    from archivist.engine import Components

__all__ = ["complete_setup", "default_components", "plan_setup"]

_Nonempty = Annotated[str, Field(min_length=1)]
_Sha256 = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]
_PURPOSE = "Install Archivist's selected model profiles"


class _Record(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")


class _LlamaExecution(_Record):
    backend: Literal["llama_cpp"]
    settings: LlamaProfileSettings
    embedding_prefixes: tuple[str, str] | None
    scan_dpi: Annotated[int, Field(gt=0)] | None


class _WhisperCppExecution(_Record):
    backend: Literal["pywhispercpp"]
    model_path: _Nonempty


class _FasterWhisperExecution(_Record):
    backend: Literal["faster_whisper"]
    compute_type: _Nonempty


class _ExecutableProfile(_Record):
    profile_id: _Nonempty
    runtime_id: _Nonempty
    execution: Annotated[
        _LlamaExecution | _WhisperCppExecution | _FasterWhisperExecution,
        Field(discriminator="backend"),
    ]


class _BuildFile(_Record):
    path: _Nonempty
    sha256: _Sha256


class _DistributionBuild(_Record):
    name: _Nonempty  # normalized packaging name
    version: _Nonempty
    files: Annotated[tuple[_BuildFile, ...], Field(min_length=1)]


class _RuntimeBuild(_Record):
    runtime_id: _Nonempty
    backend: Backend
    distributions: Annotated[tuple[_DistributionBuild, ...], Field(min_length=1)]


class _ReleaseEvidence(_Record):
    # Recorded independently when a real release benchmark is accepted, never
    # filled in by the readiness path using whatever metadata is installed.
    fingerprint: _Sha256
    executables: tuple[_ExecutableProfile, ...]
    builds: tuple[_RuntimeBuild, ...]


# Additional ranked releases are independent of the owner-selected preset.
_RELEASES: tuple[_ReleaseEvidence, ...] = ()


def _release_fingerprint(
    catalog: Catalog,
    executables: tuple[_ExecutableProfile, ...],
    builds: tuple[_RuntimeBuild, ...],
) -> str:
    """Bind all benchmark rows, policy, manifests, executable settings and builds."""
    payload = {
        "schema": 1,
        "catalog": catalog.model_dump(mode="json"),
        "executables": [item.model_dump(mode="json") for item in executables],
        "builds": [item.model_dump(mode="json") for item in builds],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return "sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class _BoundProfile:
    profile: Profile
    executable: _ExecutableProfile
    build: _RuntimeBuild
    artifacts: tuple[Artifact, ...]  # catalog profile order, as expected by the backend


@dataclass(frozen=True)
class _Resolved:
    catalog: Catalog
    selection: Selection
    profiles: tuple[_BoundProfile, ...]
    store: ModelStore
    artifacts: tuple[Artifact, ...]  # full deduplicated manifest in path order
    ingest_peaks: Mapping[str, int]
    ask_peak: int


_REQUIRED_DISTRIBUTIONS: Mapping[Backend, frozenset[str]] = {
    "llama_cpp": frozenset({"llama-cpp-python"}),
    "pywhispercpp": frozenset({"pywhispercpp"}),
    "faster_whisper": frozenset({"faster-whisper", "ctranslate2"}),
}
_CT2_REQUIRED = frozenset({"config.json", "tokenizer.json", "model.bin"})
_CT2_VOCAB = frozenset({"vocabulary.json", "vocabulary.txt"})
_CT2_OPTIONAL = _CT2_VOCAB | {"preprocessor_config.json"}


def _validate_execution(bound: _BoundProfile) -> None:
    profile = bound.profile
    execution = bound.executable.execution
    paths = set(profile.artifact_paths)
    roles = {limit.role for limit in profile.roles}

    def invalid(detail: str) -> ModelRuntimeError:
        return ModelRuntimeError(f"invalid release execution for {profile.id!r}: {detail}")

    if isinstance(execution, _LlamaExecution):
        settings = execution.settings
        if "audio" in roles or paths != {settings.model_path, settings.projector_path} - {None}:
            raise invalid("llama.cpp roles or artifact paths do not match")
        vision = "image" in roles
        if vision != (settings.projector_path is not None) or vision != (execution.scan_dpi is not None):
            raise invalid("vision requires the measured projector, chat handler and scan DPI")
        if ("embedding" in roles) != (execution.embedding_prefixes is not None):
            raise invalid("document and query prefixes must be explicit for embedding")
        if roles & {"embedding", "reranker"} and not settings.embedding:
            raise invalid("the embedding and reranker adapters require embedding mode")
        for role_limit in profile.roles:
            limit = role_limit.limit
            capacity = settings.n_ctx
            if role_limit.role in {"embedding", "reranker"}:
                capacity = min(capacity, settings.n_batch, settings.n_ubatch)
            if limit.max_input + (limit.max_output_tokens or 0) > capacity:
                raise invalid(f"{role_limit.role} limits exceed executable capacity")
        return

    if roles != {"audio"}:
        raise invalid("speech backends must serve just the audio role")
    if isinstance(execution, _WhisperCppExecution):
        if paths != {execution.model_path}:
            raise invalid("whisper.cpp requires its single catalog model file")
    else:
        if execution.compute_type in {"auto", "default"}:
            raise invalid("faster-whisper requires an explicit measured compute type")
        files = tuple(PurePosixPath(path) for path in paths)
        names = {file.name for file in files}
        if (len({file.parent for file in files}) != 1
                or not _CT2_REQUIRED <= names <= _CT2_REQUIRED | _CT2_OPTIONAL
                or not names & _CT2_VOCAB):
            raise invalid("faster-whisper requires one complete, explicitly catalogued model directory")


def _bound_profiles(catalog: Catalog, selection: Selection) -> tuple[_BoundProfile, ...]:
    releases = _RELEASES
    if is_preset(catalog):
        pinned = _ReleaseEvidence.model_validate_json(resources("archivist").joinpath("_release.json").read_bytes())
        if pinned.fingerprint != "sha256:50a54d090dd6f6d74ecea8b11eb1e27e7ed414faa5c2b2fcc4c702cc8e0983c0":
            raise ModelRuntimeError("unexpected preset execution fingerprint")
        releases = (pinned,)
    release = next((
        item for item in releases
        if item.fingerprint == _release_fingerprint(catalog, item.executables, item.builds)
    ), None)
    if release is None:
        raise ModelRuntimeError("No accepted release evidence for this catalog and runtime configuration")
    # The current real answer handle has no checker. Never downgrade a ranked
    # check-on group: off has distinct evidence and query semantics (D77).
    if selection.ask.support_check:
        raise ModelRuntimeError("the selected D77 check-on group lacks a qualified support callback")

    executions = {item.profile_id: item for item in release.executables}
    builds = {item.runtime_id: item for item in release.builds}
    if len(executions) != len(release.executables) or len(builds) != len(release.builds):
        raise ModelRuntimeError("duplicate executable profile or runtime build in release evidence")
    profiles = {item.id: item for item in catalog.profiles}
    models = {item.id: item for item in catalog.models}
    ids = dict.fromkeys((
        *(choice.profile_id for choice in selection.ingest),
        selection.ask.embedding_profile_id, selection.ask.reranker_profile_id,
        selection.ask.answer_profile_id,
    ))
    selected = []
    for profile_id in ids:
        profile = profiles[profile_id]
        model = models[profile.model_id]
        executable = executions.get(profile.id)
        build = builds.get(profile.runtime_id)
        if (executable is None or executable.runtime_id != profile.runtime_id
                or executable.execution.backend != model.backend
                or build is None or build.backend != model.backend
                or not _REQUIRED_DISTRIBUTIONS[model.backend] <= {
                    dependency.name for dependency in build.distributions
                }):
            raise ModelRuntimeError(f"no accepted executable settings/build for {profile.id!r}")
        artifacts = {file.path: file for file in model.artifacts}
        bound = _BoundProfile(
            profile, executable, build, tuple(artifacts[path] for path in profile.artifact_paths),
        )
        _validate_execution(bound)
        selected.append(bound)
    return tuple(selected)


def _selected_peaks(catalog: Catalog, hardware: HardwareInfo, selection: Selection) -> tuple[dict[str, int], int]:
    if is_preset(catalog):
        # Conservative admission reservation. CPU indexing uses no GPU layers.
        return {c.profile_id: 0 if c.role == "embedding" else 4_000_000_000
                for c in selection.ingest}, 4_000_000_000
    # Use the same ranking and exact workload/UUID; never estimate from bytes
    # on disk or add up individual peaks for the ask group.
    ask = (
        row.benchmark.fit.peak_vram_bytes
        for row in rank_models(catalog, hardware, scope="ask").options
        if row.gpu_uuid == selection.gpu_uuid and row.benchmark.workload == selection.ask
    )
    ask_peak = next(ask, None)
    if ask_peak is None:
        raise ModelRuntimeError("missing ranked fit evidence for the selected ask group")
    peaks: dict[str, int] = {}
    for choice in selection.ingest:
        role = choice.role
        if role in ("answer", "reranker"):
            raise ModelRuntimeError(f"unexpected ingest role {role!r}")
        workload = Solo(role=role, profile_id=choice.profile_id)
        peak = next((
            row.benchmark.fit.peak_vram_bytes
            for row in rank_models(catalog, hardware, scope=role).options
            if row.gpu_uuid == selection.gpu_uuid and row.benchmark.workload == workload
        ), None)
        if peak is None:
            raise ModelRuntimeError(f"missing ranked fit evidence for {role!r} ({choice.profile_id!r})")
        peaks[choice.profile_id] = max(peaks.get(choice.profile_id, 0), peak)
    return peaks, ask_peak


def _resolve(data_dir: Path, dev_repo_root: Path | None) -> _Resolved:
    catalog = load_catalog()
    hardware = probe_hardware()
    result = select_models(catalog, hardware)
    if result.selection is None:
        detail = "; ".join(f"{issue.code}: {issue.detail}" for issue in result.issues)
        raise ModelRuntimeError(detail or "No proven model plan")
    selection = result.selection
    profiles = _bound_profiles(catalog, selection)
    ingest_peaks, ask_peak = _selected_peaks(catalog, hardware, selection)
    override = os.environ.get("ARCHIVIST_MODELS_DIR")
    store = resolve_model_store(
        data_dir, override=Path(override) if override is not None else None,
        dev_repo_root=dev_repo_root,
    )
    artifacts = {item.path: item for bound in profiles for item in bound.artifacts}
    if is_preset(catalog):
        artifacts.update((file.path, file) for model in catalog.models for file in model.artifacts)
    return _Resolved(
        catalog, selection, profiles, store, tuple(artifacts[path] for path in sorted(artifacts)),
        ingest_peaks, ask_peak,
    )


def plan_setup(data_dir: Path, *, dev_repo_root: Path | None = None) -> DownloadPlan:
    """Read-only plan for the selected profiles; display it before asking for consent."""
    resolved = _resolve(data_dir, dev_repo_root)
    return plan_downloads(resolved.store, resolved.artifacts, purpose=_PURPOSE)


def complete_setup(
    data_dir: Path, plan: DownloadPlan, consent: DownloadConsent | None = None, *,
    dev_repo_root: Path | None = None,
) -> tuple[VerifiedArtifact, ...]:
    """Re-plan, transfer only with matching consent, and verify the full manifest."""
    if plan.files and (consent is None or not consent.approved or consent.plan != plan):
        raise ModelSetupError("model setup requires approval for the exact download plan")
    resolved = _resolve(data_dir, dev_repo_root)
    current = plan_downloads(resolved.store, resolved.artifacts, purpose=_PURPOSE)
    if current != plan:
        raise ModelSetupError("model setup plan changed; show the new plan and obtain consent again")
    if current.files:
        assert consent is not None  # Nonempty and equal to the approved plan.
        download_models(current, consent)
    return verify_model_files(resolved.store, resolved.artifacts)


def _verify_build(build: _RuntimeBuild) -> None:
    try:
        for dependency in build.distributions:
            installed = distribution(dependency.name)
            if installed.version != dependency.version:
                raise ValueError(f"expected {dependency.name} {dependency.version}, found {installed.version}")
            installed_files = {str(path): path for path in installed.files or ()}
            for file in dependency.files:
                relative = PurePosixPath(file.path)
                if (relative.is_absolute() or ".." in relative.parts or "\\" in file.path
                        or relative.as_posix() != file.path or file.path not in installed_files):
                    raise ValueError(f"invalid or missing installed build file {file.path!r}")
                with installed.locate_file(installed_files[file.path]).open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if file.sha256 != "sha256:" + digest:
                    raise ValueError(f"build file {file.path!r} does not match its accepted SHA-256")
    except (OSError, PackageNotFoundError, ValueError) as exc:
        raise ModelRuntimeError(f"cannot verify runtime build {build.runtime_id!r}: {exc}") from exc


class _SpeechHandle:
    def __init__(self, profile: Profile, model: ResidentSpeechModel) -> None:
        self.profile_id = profile.id
        self.roles = tuple(item.role for item in profile.roles)
        self._model: ResidentSpeechModel | None = model

    @property
    def speech_model(self) -> SpeechModel:
        if self._model is None:
            raise ModelRuntimeError(f"speech runtime {self.profile_id!r} is closed")
        return self._model

    def close(self) -> None:
        model, self._model = self._model, None
        if model is not None:
            model.close()


class _ReleaseBackend:
    def __init__(self, resolved: _Resolved, files: tuple[VerifiedArtifact, ...]) -> None:
        self._intern = tuple(f for f in files if f.artifact.path.startswith("intern/")) if is_preset(resolved.catalog) else ()
        self._profiles = {item.profile.id: item for item in resolved.profiles}
        self._gpu_uuid = resolved.selection.gpu_uuid
        settings: dict[str, dict[str, LlamaProfileSettings]] = {}
        for bound in resolved.profiles:
            execution = bound.executable.execution
            if isinstance(execution, _LlamaExecution):
                settings.setdefault(bound.profile.runtime_id, {})[bound.profile.id] = execution.settings
        self._llama = {runtime_id: LlamaCppBackend(runtime_id, by_profile)
                       for runtime_id, by_profile in settings.items()}

    def load(self, profile: Profile, files: tuple[VerifiedArtifact, ...], gpu_uuid: str) -> ModelHandle:
        bound = self._profiles.get(profile.id)
        if (bound is None or bound.profile != profile or gpu_uuid != self._gpu_uuid
                or tuple(file.artifact for file in files) != bound.artifacts):
            raise ModelRuntimeError(f"unapproved runtime inputs for {profile.id!r}")
        execution = bound.executable.execution
        if isinstance(execution, _LlamaExecution):
            backend = self._llama[profile.runtime_id]
            if self._intern and profile.id == "qwen35-4b":
                from archivist.evidence import ReviewHandle

                weight, = (f for f in self._intern if f.artifact.path.endswith(".gguf"))
                assets = tuple(f for f in self._intern if f is not weight)
                path = weight.artifact.path
                intern = profile.model_copy(update={"artifact_paths": (path,)})
                settings = execution.settings.model_copy(update={"model_path": path})
                decision = LlamaCppBackend(profile.runtime_id, {profile.id: settings})

                def load(loader, target, inputs):
                    # After releasing the previous GPU model, check fit again before each swap.
                    device = next((g for g in probe_hardware().gpus if g.uuid == gpu_uuid), None)
                    if device is None or device.free_vram_bytes < 4_000_000_000:
                        raise ModelRuntimeError("insufficient GPU memory for reviewer")
                    return loader.load(target, inputs, gpu_uuid)

                return ReviewHandle(profile, lambda: load(decision, intern, (weight,)),
                                    lambda: load(backend, profile, files), assets)
            return backend.load(profile, files, gpu_uuid)
        return self._load_speech(profile, execution, files, gpu_uuid)

    @staticmethod
    def _load_speech(
        profile: Profile,
        execution: _WhisperCppExecution | _FasterWhisperExecution,
        files: tuple[VerifiedArtifact, ...],
        gpu_uuid: str,
    ) -> _SpeechHandle:
        from archivist.convert.audio import open_faster_whisper, open_pywhispercpp

        handle: _SpeechHandle | None = None
        try:
            with ExitStack() as stack:
                pinned: dict[str, Path] = {}
                for file in files:
                    _, fd, _ = stack.enter_context(_revalidate(file))
                    path = Path(f"/proc/self/fd/{fd}")
                    if not os.path.samestat(path.stat(), os.fstat(fd)):
                        raise ModelRuntimeError(f"cannot pin verified speech artifact {file.artifact.path!r}")
                    pinned[file.artifact.path] = path
                index = _cuda_index(gpu_uuid)
                if isinstance(execution, _WhisperCppExecution):
                    model = open_pywhispercpp(
                        pinned[execution.model_path], model_id=profile.id, device_index=index,
                    )
                else:
                    # The explicit file map is the only input; the directory
                    # label is not an input path for the audio opener in this mode.
                    model = open_faster_whisper(
                        PurePosixPath(profile.artifact_paths[0]).parent,
                        model_id=profile.id, compute_type=execution.compute_type,
                        device_index=index, files={PurePosixPath(name).name: path
                                                  for name, path in pinned.items()},
                    )
                if not callable(getattr(model, "close", None)):
                    raise _FatalCleanupError(
                        f"speech backend for {profile.id!r} cannot close its runtime"
                    )
                handle = _SpeechHandle(profile, model)
                if model.model_id != profile.id or not callable(model.transcribe):
                    raise ModelRuntimeError(f"speech backend returned the wrong model for {profile.id!r}")
            return handle
        except BaseException as exc:
            if handle is not None:
                _failed_load_cleanup(handle, exc)
            raise


class _ReleaseRuntimeManager(RuntimeManager):
    def __init__(self, resolved: _Resolved, files: tuple[VerifiedArtifact, ...]) -> None:
        self._release = resolved
        super().__init__(resolved.catalog, resolved.selection, _ReleaseBackend(resolved, files), files)

    def _load(self, key: tuple[str, ...], group: tuple[tuple[Profile, tuple[Role, ...]], ...]) -> None:
        # RuntimeManager has torn down incompatible residents under its exclusive
        # lock. Recheck the whole group's measured fit before loading any member.
        resolved = self._release
        build_by_profile = {item.profile.id: item.build for item in resolved.profiles}
        for build in dict.fromkeys(build_by_profile[profile.id] for profile, _ in group):
            _verify_build(build)
        try:
            hardware = probe_hardware()
        except ProbeError as exc:
            raise ModelRuntimeError(f"cannot recheck hardware before loading models: {exc}") from exc
        gpu_uuid = resolved.selection.gpu_uuid
        device = next((gpu for gpu in hardware.gpus if gpu.uuid == gpu_uuid), None)
        if device is None:
            detail = hardware.nvidia_detail or "probe again"
            raise ModelRuntimeError(f"selected NVIDIA device {gpu_uuid!r} is unavailable: {detail}")
        peak = resolved.ask_peak if key[0] == "ask" else resolved.ingest_peaks[key[1]]
        if min(device.total_vram_bytes, device.free_vram_bytes) < peak:
            basis = "required" if is_preset(resolved.catalog) else "measured"
            raise ModelRuntimeError(f"GPU {gpu_uuid!r} lacks the {basis} {peak} bytes of VRAM for {key[0]}")
        for profile, _ in group:
            if hardware.total_ram_bytes < profile.min_system_ram_bytes or (
                profile.min_cuda_compute is not None
                and (device.compute_capability is None or device.compute_capability < profile.min_cuda_compute)
            ):
                raise ModelRuntimeError(f"the host or GPU no longer meets the requirements for {profile.id!r}")
        super()._load(key, group)


def default_components(data_dir: Path | None = None) -> Components:
    """Build a lazy Engine runtime from verified files; never plan or download."""
    from archivist.engine import Components

    root = Path(user_data_dir("archivist")) if data_dir is None else data_dir
    resolved = _resolve(root, None)
    files = verify_model_files(resolved.store, resolved.artifacts)
    image_id = next(choice.profile_id for choice in resolved.selection.ingest if choice.role == "image")
    image = next(item.executable.execution for item in resolved.profiles if item.profile.id == image_id)
    assert isinstance(image, _LlamaExecution) and image.scan_dpi is not None
    prefixes = {
        item.profile.id: execution.embedding_prefixes
        for item in resolved.profiles
        if isinstance(execution := item.executable.execution, _LlamaExecution)
        and execution.embedding_prefixes is not None
    }
    manager = _ReleaseRuntimeManager(resolved, files)
    selector = None
    if is_preset(resolved.catalog):
        from archivist.evidence import EvidenceSelector

        selector = EvidenceSelector(tuple(f for f in files if f.artifact.path.startswith("readers/")))
    models = RuntimeModelSet(resolved.catalog, resolved.selection, manager,
                             embedding_prefixes=prefixes, selector=selector)
    return Components(
        models=models, scan_dpi=image.scan_dpi, index_cache_dir=root.resolve() / "cache" / "torch",
    )

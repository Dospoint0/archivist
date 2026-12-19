"""Model catalog declarations and hardware snapshots (CAT-1 through CAT-3)."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from decimal import Decimal
from importlib.resources import files
from pathlib import PureWindowsPath
from typing import Annotated, Literal, get_args
from urllib.parse import unquote, urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from archivist.errors import ArchivistError

Role = Literal["audio", "image", "extraction", "summarizer", "embedding", "reranker", "answer"]
Backend = Literal["llama_cpp", "pywhispercpp", "faster_whisper"]
RankScope = Literal["audio", "image", "extraction", "summarizer", "embedding", "ask"]

_Nonempty = Annotated[str, Field(min_length=1)]
_Nonnegative = Annotated[int, Field(ge=0)]
_Positive = Annotated[int, Field(gt=0)]
_Finite = Annotated[float, Field(allow_inf_nan=False)]
_ComputeCapability = tuple[_Nonnegative, _Nonnegative]
_GENERATION_ROLES = frozenset({"image", "extraction", "summarizer", "answer"})
_NO_DEVICE = "NVIDIA CUDA GPU required; this hardware is not supported yet"


class ProbeError(ArchivistError):
    """The required host physical RAM could not be measured."""


class _Record(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")


def _unique(values: Iterable[Hashable], what: str) -> None:
    seen: set[Hashable] = set()
    for value in values:
        if value in seen:
            raise ValueError(f"duplicate {what}: {value!r}")
        seen.add(value)


def _artifact_path(path: str) -> str:
    parts = path.split("/")
    if (
        not unicodedata.is_normalized("NFC", path)
        or any(not part or part.endswith((" ", ".")) for part in parts)
        or any(char in '\\:<>"|?*' or ord(char) < 32 for char in path)
        or any(PureWindowsPath(part).is_reserved() for part in parts)
    ):
        raise ValueError(f"expected a normalized relative artifact path, got {path!r}")
    return path


def _path_key(path: str) -> str:
    # A model store can be on a case-insensitive or Unicode-normalizing volume.
    return unicodedata.normalize("NFC", path.casefold())


_ArtifactPath = Annotated[str, Field(min_length=1)]


class Artifact(_Record):
    path: _ArtifactPath
    url: _Nonempty
    size_bytes: _Positive
    sha256: _Nonempty

    _validate_path = field_validator("path")(_artifact_path)

    @field_validator("sha256")
    @classmethod
    def _validate_hash(cls, value: str) -> str:
        if re.fullmatch(r"sha256:[0-9a-f]{64}", value) is None:
            raise ValueError("expected sha256: followed by 64 lowercase hex digits")
        return value

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        parts = tuple(unquote(part) for part in parsed.path.split("/"))
        if (
            not value.startswith("https://")
            or any(char.isspace() or ord(char) < 32 for char in value)
            or parsed.netloc != "huggingface.co"
            or parsed.query not in ("", "download=true")
            or "#" in value
            or len(parts) < 6
            or parts[0] != ""
            or parts[3] != "resolve"
            or re.fullmatch(r"[0-9a-fA-F]{40}", parts[4]) is None
            or any(
                part in ("", ".", "..")
                or any(char in "/\\?#" or ord(char) < 32 for char in part)
                for part in parts[1:]
            )
        ):
            raise ValueError("expected a Hugging Face HTTPS file URL pinned to a commit")
        return value


class ModelDescriptor(_Record):
    id: _Nonempty
    label: _Nonempty
    roles: Annotated[tuple[Role, ...], Field(min_length=1)]
    backend: Backend
    license_id: _Nonempty
    license_url: _Nonempty
    artifacts: Annotated[tuple[Artifact, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _validate_roles_and_files(self) -> ModelDescriptor:
        _unique(self.roles, "model role")
        _unique((_path_key(file.path) for file in self.artifacts), "model artifact path")
        if any((role == "audio") != (self.backend != "llama_cpp") for role in self.roles):
            raise ValueError(f"unsupported roles {self.roles!r} for backend {self.backend}")
        return self


class InputLimit(_Record):
    unit: Literal["tokens", "milliseconds"]
    max_input: _Positive
    prefix_headroom_tokens: _Nonnegative
    max_output_tokens: _Positive | None

    @model_validator(mode="after")
    def _validate_budget(self) -> InputLimit:
        if self.unit == "milliseconds" and (
            self.prefix_headroom_tokens or self.max_output_tokens is not None
        ):
            raise ValueError("a time limit cannot include token allowances")
        if self.prefix_headroom_tokens >= self.max_input:
            raise ValueError("prefix headroom must be smaller than the input limit")
        return self


class RoleLimit(_Record):
    role: Role
    limit: InputLimit

    @model_validator(mode="after")
    def _validate_limit(self) -> RoleLimit:
        unit = "milliseconds" if self.role == "audio" else "tokens"
        if self.limit.unit != unit:
            raise ValueError(f"{self.role} input must be measured in {unit}")
        if bool(self.limit.prefix_headroom_tokens) != (self.role == "embedding"):
            raise ValueError("only embedding requires positive prefix headroom")
        if (self.limit.max_output_tokens is not None) != (self.role in _GENERATION_ROLES):
            raise ValueError("only generation roles require a positive output allowance")
        return self


class Profile(_Record):
    id: _Nonempty
    model_id: _Nonempty
    runtime_id: _Nonempty
    roles: Annotated[tuple[RoleLimit, ...], Field(min_length=1)]
    artifact_paths: Annotated[tuple[_ArtifactPath, ...], Field(min_length=1)]
    min_system_ram_bytes: _Nonnegative
    min_cuda_compute: _ComputeCapability | None

    @field_validator("artifact_paths")
    @classmethod
    def _validate_paths(cls, paths: tuple[str, ...]) -> tuple[str, ...]:
        _unique((_path_key(_artifact_path(path)) for path in paths), "profile artifact path")
        return paths

    @model_validator(mode="after")
    def _validate_roles(self) -> Profile:
        _unique((item.role for item in self.roles), "profile role")
        return self


class AnswerGroup(_Record):
    embedding_profile_id: _Nonempty
    reranker_profile_id: _Nonempty
    answer_profile_id: _Nonempty
    support_check: bool


class Solo(_Record):
    role: Role
    profile_id: _Nonempty


Workload = Solo | AnswerGroup


class QualityScore(_Record):
    metric_id: _Nonempty
    value: _Finite


class FitEvidence(_Record):
    device_name: _Nonempty
    driver_version: _Nonempty
    harness_id: _Nonempty
    peak_vram_bytes: _Nonnegative
    fully_on_gpu: bool


class Benchmark(_Record):
    workload: Workload
    suite_id: _Nonempty
    quality: QualityScore
    elapsed_ms: _Nonnegative
    fit: FitEvidence
    sourcing_quality: QualityScore | None


class MetricRule(_Record):
    metric_id: _Nonempty
    direction: Literal["higher", "lower"]
    accepted_floor: _Finite | None


class EvaluationPolicy(_Record):
    solo_suite_ids: tuple[tuple[Role, _Nonempty], ...]
    answer_suite_id: _Nonempty
    solo_metrics: tuple[tuple[Role, MetricRule], ...]
    answer_metric: MetricRule
    fit_harness_id: _Nonempty
    reference_device_name: _Nonempty
    sourcing_metric: MetricRule
    required_sourcing_gain: Annotated[float, Field(ge=0, allow_inf_nan=False)]

    @model_validator(mode="after")
    def _validate_solo_keys(self) -> EvaluationPolicy:
        _unique((role for role, _ in self.solo_suite_ids), "solo suite role")
        _unique((role for role, _ in self.solo_metrics), "solo metric role")
        return self


class Catalog(_Record):
    models: tuple[ModelDescriptor, ...]
    profiles: tuple[Profile, ...]
    benchmarks: tuple[Benchmark, ...]
    policy: EvaluationPolicy

    @model_validator(mode="after")
    def _validate_references(self) -> Catalog:
        _unique((model.id for model in self.models), "model ID")
        _unique((profile.id for profile in self.profiles), "profile ID")
        models = {model.id: model for model in self.models}
        profiles = {profile.id: profile for profile in self.profiles}
        artifacts: dict[str, Artifact] = {}
        for model in self.models:
            for file in model.artifacts:
                key = _path_key(file.path)
                if artifacts.setdefault(key, file) != file:
                    raise ValueError(f"inconsistent or aliased artifact path: {file.path!r}")
        for path in artifacts:
            parts = path.split("/")
            if any("/".join(parts[:index]) in artifacts for index in range(1, len(parts))):
                raise ValueError(f"artifact path conflicts with a parent file: {path!r}")
        for profile in self.profiles:
            model = models.get(profile.model_id)
            if model is None:
                raise ValueError(f"unknown model {profile.model_id!r} for {profile.id!r}")
            if not {item.role for item in profile.roles}.issubset(model.roles):
                raise ValueError(f"profile {profile.id!r} declares unsupported model roles")
            if not set(profile.artifact_paths).issubset(file.path for file in model.artifacts):
                raise ValueError(f"profile {profile.id!r} references unknown model artifacts")
        for benchmark in self.benchmarks:
            workload = benchmark.workload
            roles: tuple[tuple[Role, str], ...]
            if isinstance(workload, Solo):
                roles = ((workload.role, workload.profile_id),)
            else:
                roles = (
                    ("embedding", workload.embedding_profile_id),
                    ("reranker", workload.reranker_profile_id),
                    ("answer", workload.answer_profile_id),
                )
            for role, profile_id in roles:
                profile = profiles.get(profile_id)
                if profile is None or not any(item.role == role for item in profile.roles):
                    raise ValueError(
                        f"benchmark references a missing or incompatible {role} profile: "
                        f"{profile_id!r}"
                    )
        return self


class NvidiaDevice(_Record):
    uuid: _Nonempty
    name: _Nonempty
    total_vram_bytes: _Nonnegative
    free_vram_bytes: _Nonnegative
    compute_capability: _ComputeCapability | None

    @model_validator(mode="after")
    def _validate_memory(self) -> NvidiaDevice:
        if self.free_vram_bytes > self.total_vram_bytes:
            raise ValueError("free VRAM cannot exceed total VRAM")
        return self


class HardwareInfo(_Record):
    nvidia_status: Literal["visible", "no_device", "unavailable"]
    nvidia_detail: str | None
    driver_version: _Nonempty | None
    gpus: tuple[NvidiaDevice, ...]
    total_ram_bytes: _Nonnegative
    logical_cpus: _Positive | None

    @model_validator(mode="after")
    def _validate_devices(self) -> HardwareInfo:
        _unique((device.uuid for device in self.gpus), "GPU UUID")
        if self.nvidia_status == "visible":
            if not self.gpus or self.driver_version is None:
                raise ValueError("visible NVIDIA devices require GPU records and a driver version")
        elif self.gpus:
            raise ValueError("only visible NVIDIA devices can have GPU records")
        return self


class RankedOption(_Record):
    gpu_uuid: _Nonempty
    benchmark: Benchmark


class SelectionIssue(_Record):
    code: Literal[
        "unsupported_hardware", "probe_unavailable", "no_evidence",
        "no_compatible_fit", "no_complete_plan",
    ]
    role: Role | None
    detail: _Nonempty


class Rankings(_Record):
    options: tuple[RankedOption, ...]
    issues: tuple[SelectionIssue, ...]


class RoleChoice(_Record):
    role: Role
    profile_id: _Nonempty


class Selection(_Record):
    gpu_uuid: _Nonempty
    ingest: tuple[RoleChoice, ...]
    ask: AnswerGroup

    @model_validator(mode="after")
    def _validate_roles(self) -> Selection:
        _unique((choice.role for choice in self.ingest), "ingest role")
        return self


class SelectionResult(_Record):
    selection: Selection | None
    issues: tuple[SelectionIssue, ...]


_VRAM_BUDGET_BYTES = 4_000_000_000
_EXTRACTION_MIN_RECALL = 0.8
_INGEST_SCOPES: tuple[Literal["audio", "image", "extraction", "summarizer", "embedding"], ...] = (
    "audio", "image", "extraction", "summarizer", "embedding",
)


def _hardware_issue(hardware: HardwareInfo) -> SelectionIssue | None:
    if hardware.nvidia_status == "no_device":
        return SelectionIssue(code="unsupported_hardware", role=None, detail=_NO_DEVICE)
    if hardware.nvidia_status == "unavailable":
        detail = "NVIDIA/CUDA could not be inspected; check driver and GPU device access."
        if hardware.nvidia_detail:
            detail = f"{detail} {hardware.nvidia_detail}"
        return SelectionIssue(code="probe_unavailable", role=None, detail=detail)
    return None


def _profile_ids(workload: Workload) -> tuple[str, ...]:
    if isinstance(workload, Solo):
        return (workload.profile_id,)
    return (workload.embedding_profile_id, workload.reranker_profile_id, workload.answer_profile_id)


def _quality_key(score: QualityScore, rule: MetricRule) -> float:
    return -score.value if rule.direction == "higher" else score.value


def _passes_floor(score: QualityScore, rule: MetricRule) -> bool:
    if rule.accepted_floor is None:
        return True
    if rule.direction == "higher":
        return score.value >= rule.accepted_floor
    return score.value <= rule.accepted_floor


def _missing_issue(scope: RankScope, *, measured: bool, subject: str) -> SelectionIssue:
    role = "answer" if scope == "ask" else scope
    if measured:
        return SelectionIssue(
            code="no_compatible_fit", role=role,
            detail=f"{subject}: passing quality evidence, but no compatible measured GPU fit",
        )
    return SelectionIssue(
        code="no_evidence", role=role, detail=f"{subject}: no passing comparable evidence",
    )


@dataclass(frozen=True)
class _ScopeEvidence:
    comparable: tuple[Benchmark, ...] = ()
    passing_quality: tuple[Benchmark, ...] = ()
    options: tuple[RankedOption, ...] = ()


class _Ranker:
    def __init__(self, catalog: Catalog, hardware: HardwareInfo):
        self.catalog = catalog
        self.hardware = hardware
        self.profiles = {profile.id: profile for profile in catalog.profiles}
        self.solo_suites = dict(catalog.policy.solo_suite_ids)
        self.solo_rules = dict(catalog.policy.solo_metrics)

    def _support_baselines(self, comparable: tuple[Benchmark, ...]) -> dict[
        tuple[tuple[str, ...], str], float
    ]:
        rule = self.catalog.policy.sourcing_metric
        baselines: dict[tuple[tuple[str, ...], str], float] = {}
        for row in comparable:
            group, score = row.workload, row.sourcing_quality
            if (isinstance(group, AnswerGroup) and not group.support_check
                    and score is not None and score.metric_id == rule.metric_id):
                key = (_profile_ids(group), row.fit.driver_version)
                quality = _quality_key(score, rule)
                # Do not cherry-pick a weaker baseline if several measured rows match.
                baselines[key] = min(quality, baselines.get(key, quality))
        return baselines

    def _support_passes(
        self, row: Benchmark, baselines: dict[tuple[tuple[str, ...], str], float],
    ) -> bool:
        group = row.workload
        if isinstance(group, Solo) or not group.support_check:
            return True
        policy = self.catalog.policy
        score, rule = row.sourcing_quality, policy.sourcing_metric
        if score is None or score.metric_id != rule.metric_id or not _passes_floor(score, rule):
            return False
        baseline = baselines.get((_profile_ids(group), row.fit.driver_version))
        if baseline is None:
            return False
        # Compare decimal score values so e.g. 0.7 - 0.6 meets a threshold of 0.1.
        gain = Decimal(str(baseline)) - Decimal(str(_quality_key(score, rule)))
        return gain > 0 and gain >= Decimal(str(policy.required_sourcing_gain))

    def _fits(self, row: Benchmark, gpu: NvidiaDevice) -> bool:
        peak = row.fit.peak_vram_bytes
        if not row.fit.fully_on_gpu or not 0 < peak <= min(
            _VRAM_BUDGET_BYTES, gpu.total_vram_bytes, gpu.free_vram_bytes,
        ):
            return False
        for profile_id in _profile_ids(row.workload):
            profile = self.profiles[profile_id]
            if profile.min_system_ram_bytes > self.hardware.total_ram_bytes:
                return False
            compute = profile.min_cuda_compute
            if compute is not None and (
                gpu.compute_capability is None or gpu.compute_capability < compute
            ):
                return False
        return True

    def rank(self, scope: RankScope) -> _ScopeEvidence:
        policy = self.catalog.policy
        if scope == "ask":
            suite, rule = policy.answer_suite_id, policy.answer_metric
        else:
            suite, rule = self.solo_suites.get(scope), self.solo_rules.get(scope)
        if suite is None or rule is None:
            return _ScopeEvidence()
        if (scope == "audio" and rule.direction != "lower") or (
            scope == "extraction" and rule.direction != "higher"
        ):
            return _ScopeEvidence()
        comparable = tuple(
            row for row in self.catalog.benchmarks
            if row.suite_id == suite
            and row.quality.metric_id == rule.metric_id
            and row.fit.harness_id == policy.fit_harness_id
            and row.fit.device_name == policy.reference_device_name
            and (row.workload.role if isinstance(row.workload, Solo) else "ask") == scope
        )
        baselines = self._support_baselines(comparable) if scope == "ask" else {}
        passing = tuple(
            row for row in comparable
            if _passes_floor(row.quality, rule)
            and (scope != "extraction" or row.quality.value >= _EXTRACTION_MIN_RECALL)
            and self._support_passes(row, baselines)
        )

        def rank_key(option: RankedOption) -> tuple[float, int, tuple[str, ...], bool, str]:
            row = option.benchmark
            group = row.workload
            return (
                _quality_key(row.quality, rule), row.elapsed_ms, _profile_ids(group),
                isinstance(group, AnswerGroup) and group.support_check, option.gpu_uuid,
            )

        options = tuple(sorted(
            (RankedOption(gpu_uuid=gpu.uuid, benchmark=row)
             for row in passing for gpu in self.hardware.gpus if self._fits(row, gpu)),
            key=rank_key,
        ))
        return _ScopeEvidence(comparable=comparable, passing_quality=passing, options=options)


def rank_models(catalog: Catalog, hardware: HardwareInfo, *, scope: RankScope) -> Rankings:
    """Rank evidence-backed options for a single workload scope, without I/O."""
    if scope not in get_args(RankScope):
        # Reranker and answer are group members, ranked only through the ask scope.
        raise ValueError(f"unknown rank scope {scope!r}; expected one of {get_args(RankScope)}")
    hardware_issue = _hardware_issue(hardware)
    if hardware_issue is not None:
        return Rankings(options=(), issues=(hardware_issue,))
    evidence = _Ranker(catalog, hardware).rank(scope)
    if evidence.options:
        return Rankings(options=evidence.options, issues=())
    issue = _missing_issue(scope, measured=bool(evidence.passing_quality), subject=scope)
    return Rankings(options=(), issues=(issue,))


def _extraction_filter(
    evidence: _ScopeEvidence, profiles: dict[str, Profile], sizes: dict[str, int],
    answer_model_id: str,
) -> Callable[[Benchmark], bool]:
    baselines = [
        row.quality.value for row in evidence.comparable
        if profiles[_profile_ids(row.workload)[0]].model_id == answer_model_id
    ]
    baseline = max(baselines, default=None)

    def allowed(row: Benchmark) -> bool:
        model_id = profiles[_profile_ids(row.workload)[0]].model_id
        if model_id == answer_model_id:
            return True
        # Catalogued variant sizes establish "smaller", never fit or ranking.
        return (
            sizes[model_id] < sizes[answer_model_id]
            and baseline is not None
            and row.quality.value >= baseline
        )

    return allowed


def is_preset(catalog: Catalog) -> bool:
    """In validated metadata. Out exact shipped identity to isolate fixed selection from ranking."""
    return hashlib.sha256(catalog.model_dump_json().encode()).hexdigest() == (
        "2ee2292022a54bc0a9e2062b72eb9b1e3ac6adfeee50404abeb26c3813ac2720"
    )


def _preset_selection(catalog: Catalog, hardware: HardwareInfo) -> SelectionResult:
    """In pinned profiles and host. Reserve the full cap for GPU work without inventing fit rows."""
    gpu = max(hardware.gpus, key=lambda device: device.free_vram_bytes, default=None)
    if gpu is None or gpu.free_vram_bytes < _VRAM_BUDGET_BYTES:
        issue = SelectionIssue(code="no_compatible_fit", role=None,
                               detail="The fixed preset requires 4,000,000,000 free NVIDIA VRAM bytes.")
        return SelectionResult(selection=None, issues=(issue,))
    ids = {item.role: p.id for p in catalog.profiles for item in p.roles}
    ask = AnswerGroup(embedding_profile_id=ids["embedding"], reranker_profile_id=ids["reranker"],
                      answer_profile_id=ids["answer"], support_check=False)
    ingest = tuple(RoleChoice(role=role, profile_id=ids[role]) for role in _INGEST_SCOPES)
    return SelectionResult(selection=Selection(gpu_uuid=gpu.uuid, ingest=ingest, ask=ask), issues=())


def select_models(catalog: Catalog, hardware: HardwareInfo) -> SelectionResult:
    """In catalog and hardware. Out the shipped preset or a complete ranked plan for other catalogs."""
    hardware_issue = _hardware_issue(hardware)
    if hardware_issue is not None:
        return SelectionResult(selection=None, issues=(hardware_issue,))
    if is_preset(catalog):
        return _preset_selection(catalog, hardware)
    ranker = _Ranker(catalog, hardware)
    ask = ranker.rank("ask")
    if not ask.options:
        issue = _missing_issue("ask", measured=bool(ask.passing_quality), subject="ask")
        return SelectionResult(selection=None, issues=(issue,))

    ingest = {scope: ranker.rank(scope) for scope in _INGEST_SCOPES}
    sizes = {model.id: sum(file.size_bytes for file in model.artifacts) for model in catalog.models}
    failures: dict[SelectionIssue, None] = {}
    for option in ask.options:
        group = option.benchmark.workload
        assert isinstance(group, AnswerGroup)
        answer_model_id = ranker.profiles[group.answer_profile_id].model_id
        extraction_allowed = _extraction_filter(
            ingest["extraction"], ranker.profiles, sizes, answer_model_id,
        )

        def allowed(scope: RankScope, row: Benchmark) -> bool:
            profile_id = _profile_ids(row.workload)[0]
            if scope == "embedding":
                return profile_id == group.embedding_profile_id
            if scope == "summarizer":
                return ranker.profiles[profile_id].model_id == answer_model_id
            if scope == "extraction":
                return extraction_allowed(row)
            return True

        choices: list[RoleChoice] = []
        for scope, evidence in ingest.items():
            best = next((
                ranked for ranked in evidence.options
                if ranked.gpu_uuid == option.gpu_uuid and allowed(scope, ranked.benchmark)
            ), None)
            if best is None:
                issue = _missing_issue(
                    scope,
                    measured=any(allowed(scope, row) for row in evidence.passing_quality),
                    subject=(
                        f"{scope} for ask profiles {_profile_ids(group)!r} "
                        f"on {option.gpu_uuid!r}"
                    ),
                )
                failures[issue] = None
            else:
                choices.append(RoleChoice(
                    role=scope, profile_id=_profile_ids(best.benchmark.workload)[0],
                ))
        if len(choices) == len(_INGEST_SCOPES):
            return SelectionResult(
                selection=Selection(gpu_uuid=option.gpu_uuid, ingest=tuple(choices), ask=group),
                issues=(),
            )

    issue = SelectionIssue(
        code="no_complete_plan", role=None,
        detail="No ask group has a complete ingest plan on one GPU",
    )
    return SelectionResult(selection=None, issues=(issue, *failures))


def load_catalog() -> Catalog:
    """Read packaged metadata without probing, loading models, or using the network.

    The fixed preset leaves unused ranking fields unconfigured.
    """
    metadata = files("archivist").joinpath("_catalog.json")
    return Catalog.model_validate_json(metadata.read_bytes())


def chunk_token_budget(profile: Profile) -> int:
    """Return the chunk allowance before verifying the fully prepared embedding input."""
    for item in profile.roles:
        if item.role == "embedding":
            return item.limit.max_input - item.limit.prefix_headroom_tokens
    raise ValueError(f"profile {profile.id!r} does not support embedding")


def _nvml_text(value: str | bytes) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"invalid NVML text: {value!r}")
    return value


def _diagnostic(exc: Exception) -> str:
    return str(exc) or type(exc).__name__


def probe_hardware() -> HardwareInfo:
    """Read one host and NVIDIA snapshot; never initialize an inference backend."""
    try:
        import psutil

        total_ram = psutil.virtual_memory().total
        if type(total_ram) is not int or total_ram <= 0:
            raise ValueError(f"invalid physical RAM total: {total_ram!r}")
    except Exception as exc:
        raise ProbeError(
            f"Could not measure physical RAM; check psutil and system permissions: "
            f"{_diagnostic(exc)}"
        ) from exc

    try:
        logical_cpus = psutil.cpu_count(logical=True)
    except Exception:
        logical_cpus = None
    if type(logical_cpus) is not int or logical_cpus <= 0:
        logical_cpus = None

    status, detail, driver_version, gpus = _probe_nvidia()
    return HardwareInfo(
        nvidia_status=status,
        nvidia_detail=detail,
        driver_version=driver_version,
        gpus=gpus,
        total_ram_bytes=total_ram,
        logical_cpus=logical_cpus,
    )


_NvidiaSnapshot = tuple[
    Literal["visible", "no_device", "unavailable"], str | None, str | None,
    tuple[NvidiaDevice, ...],
]


def _probe_nvidia() -> _NvidiaSnapshot:
    driver = None
    devices: dict[str, NvidiaDevice] = {}
    problems: list[str] = []
    try:
        import pynvml as nvml  # nvidia-ml-py exposes this import name.

        nvml.nvmlInit()
        try:
            count = nvml.nvmlDeviceGetCount()
            if type(count) is not int or count < 0:
                raise ValueError(f"invalid NVML device count: {count!r}")
            driver = _nvml_text(nvml.nvmlSystemGetDriverVersion())
            for index in range(count):
                try:
                    handle = nvml.nvmlDeviceGetHandleByIndex(index)
                    memory = nvml.nvmlDeviceGetMemoryInfo(handle)
                    capability = None
                    get_capability = getattr(nvml, "nvmlDeviceGetCudaComputeCapability", None)
                    if get_capability is not None:
                        try:
                            capability = get_capability(handle)
                        except (nvml.NVMLError_NotSupported, nvml.NVMLError_FunctionNotFound):
                            pass  # Optional on older NVML versions or devices.
                    device = NvidiaDevice(
                        uuid=_nvml_text(nvml.nvmlDeviceGetUUID(handle)),
                        name=_nvml_text(nvml.nvmlDeviceGetName(handle)),
                        total_vram_bytes=memory.total,
                        free_vram_bytes=memory.free,
                        compute_capability=capability,
                    )
                    if device.uuid in devices:
                        raise ValueError(f"duplicate device UUID: {device.uuid!r}")
                    devices[device.uuid] = device
                except Exception as exc:
                    problems.append(f"device index {index}: {_diagnostic(exc)}")
        finally:
            nvml.nvmlShutdown()
    except Exception as exc:
        problems.append(_diagnostic(exc))

    if devices:
        detail = "; ".join(problems) if problems else None
        return "visible", detail, driver, tuple(devices[uuid] for uuid in sorted(devices))
    if problems:
        detail = (
            "NVIDIA/CUDA could not be inspected; check nvidia-ml-py, the NVIDIA "
            f"driver, and GPU device permissions: {'; '.join(problems)}"
        )
        return "unavailable", detail, driver, ()
    return "no_device", _NO_DEVICE, driver, ()


_RUNTIME_EXPORTS = frozenset({
    "DEV_DOWNLOAD_CAP_BYTES", "DownloadConsent", "DownloadPlan", "LlamaCppBackend",
    "LlamaCppHandle", "LlamaProfileSettings", "ModelHandle", "ModelRuntimeError",
    "ModelSetupError", "ModelStore", "RuntimeBackend", "RuntimeManager", "RuntimeView",
    "Transport", "VerifiedArtifact", "download_models", "plan_downloads",
    "resolve_model_store", "verify_model_files",
})


def __getattr__(name: str) -> object:
    # CAT-4/CAT-5 live in archivist.runtime; re-export lazily to avoid an import cycle.
    if name in _RUNTIME_EXPORTS:
        from archivist import runtime

        return getattr(runtime, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

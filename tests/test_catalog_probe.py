"""CAT-1 and CAT-2 checks; hardware probes use fake modules, not CUDA."""

import sys
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from archivist.catalog import (
    Artifact,
    Benchmark,
    Catalog,
    FitEvidence,
    HardwareInfo,
    InputLimit,
    ModelDescriptor,
    ProbeError,
    Profile,
    QualityScore,
    RoleLimit,
    Solo,
    chunk_token_budget,
    load_catalog,
    probe_hardware,
)
from archivist.errors import ArchivistError


def _artifact(**changes):
    return Artifact(**{
        "path": "weights/model.gguf",
        "url": f"https://huggingface.co/example/test/resolve/{'a' * 40}/model.gguf",
        "size_bytes": 12,
        "sha256": f"sha256:{'b' * 64}",
        **changes,
    })


def _model(**changes):
    return ModelDescriptor(**{
        "id": "weights-v1",
        "label": "Synthetic fixture, not a release candidate",
        "roles": ("embedding",),
        "backend": "llama_cpp",
        "license_id": "MIT",
        "license_url": "https://opensource.org/license/mit",
        "artifacts": (_artifact(),),
        **changes,
    })


def _profile(**changes):
    return Profile(**{
        "id": "embed-v1",
        "model_id": "weights-v1",
        "runtime_id": "backend-build-v1",
        "roles": (RoleLimit(role="embedding", limit=_limit()),),
        "artifact_paths": ("weights/model.gguf",),
        "min_system_ram_bytes": 0,
        "min_cuda_compute": (8, 6),
        **changes,
    })


def _limit(**changes):
    return InputLimit(**{
        "unit": "tokens",
        "max_input": 64,
        "prefix_headroom_tokens": 16,
        "max_output_tokens": None,
        **changes,
    })


def test_packaged_catalog_does_not_claim_evidence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "pynvml", None)
    monkeypatch.setitem(sys.modules, "psutil", None)
    catalog = load_catalog()
    assert catalog.benchmarks == ()
    assert len(catalog.profiles) == len(catalog.models) == 6
    assert catalog.policy.answer_suite_id == "intern_all_check"


@pytest.mark.parametrize("changes", [
    {"size_bytes": True}, {"size_bytes": 0}, {"path": "../weight.gguf"},
    {"path": "weights\\model.gguf"}, {"path": "weights/NUL.txt"},
    {"url": "https://huggingface.co/u/repo/resolve/main/weight.gguf"},
    {"sha256": "sha256:" + "B" * 64}, {"unexpected": 1},
])
def test_invalid_artifact_rejected(changes):
    with pytest.raises(ValidationError):
        _artifact(**changes)


def test_records_are_frozen_and_require_tuples():
    with pytest.raises(ValidationError):
        _model(roles=["embedding"])
    with pytest.raises(ValidationError):
        _profile(roles=[RoleLimit(role="embedding", limit=_limit())])
    model = _model()
    with pytest.raises(ValidationError, match="frozen_instance"):
        model.id = "different"


def test_catalog_checks_reference_and_artifact_consistency():
    model, profile = _model(), _profile()
    args = dict(models=(model,), profiles=(profile,), benchmarks=(), policy=load_catalog().policy)
    assert Catalog(**args).profiles == (profile,)
    for changes, diagnostic in (
        ({"models": (model, model)}, "duplicate model ID"),
        ({"profiles": (profile, profile)}, "duplicate profile ID"),
        ({"models": ()}, "unknown model"),
        ({"profiles": (_profile(artifact_paths=("weights/projector.gguf",)),)}, "unknown model artifacts"),
        ({"models": (model, _model(id="another", artifacts=(_artifact(size_bytes=13),)))}, "inconsistent"),
        ({"models": (model, _model(id="another", artifacts=(_artifact(path="Weights/model.gguf"),)))}, "aliased"),
    ):
        with pytest.raises(ValidationError, match=diagnostic):
            Catalog(**(args | changes))
    with pytest.raises(ValidationError, match="unsupported roles"):
        _model(roles=("audio",))


def test_budget_rejects_unsupported_roles_and_invalid_allowances():
    assert chunk_token_budget(_profile()) == 48
    with pytest.raises(ValidationError, match="prefix headroom"):
        _limit(prefix_headroom_tokens=64)
    with pytest.raises(ValidationError, match="prefix headroom"):
        RoleLimit(role="embedding", limit=_limit(prefix_headroom_tokens=0))
    with pytest.raises(ValidationError, match="prefix headroom"):
        RoleLimit(role="reranker", limit=_limit())
    with pytest.raises(ValidationError, match="milliseconds"):
        RoleLimit(role="audio", limit=_limit(prefix_headroom_tokens=0))
    with pytest.raises(ValidationError, match="output allowance"):
        RoleLimit(role="answer", limit=_limit(prefix_headroom_tokens=0))
    with pytest.raises(ValueError, match="does not support embedding"):
        chunk_token_budget(_profile(roles=(
            RoleLimit(role="reranker", limit=_limit(prefix_headroom_tokens=0)),
        )))


def test_evidence_validates_shape_and_references_not_eligibility():
    with pytest.raises(ValidationError):
        QualityScore(metric_id="bad", value=float("inf"))
    raw = {
        "workload": {"role": "embedding", "profile_id": "embed-v1"},
        "suite_id": "not-the-policy-suite",
        "quality": QualityScore(metric_id="synthetic", value=0.1),
        "elapsed_ms": 0,
        "fit": FitEvidence(device_name="other device", driver_version="123",
                           harness_id="different harness", peak_vram_bytes=0,
                           fully_on_gpu=False),
        "sourcing_quality": None,
    }
    bench = Benchmark.model_validate(raw)
    assert bench.workload == Solo(role="embedding", profile_id="embed-v1")
    catalog = Catalog(models=(_model(),), profiles=(_profile(),), benchmarks=(bench,),
                      policy=load_catalog().policy)
    assert catalog.benchmarks == (bench,)
    assert Catalog.model_validate_json(catalog.model_dump_json()) == catalog
    with pytest.raises(ValidationError, match="missing or incompatible"):
        Catalog(models=(_model(),), profiles=(), benchmarks=(bench,), policy=catalog.policy)
    with pytest.raises(ValidationError, match="sourcing_quality"):
        Benchmark.model_validate({key: value for key, value in raw.items()
                                  if key != "sourcing_quality"})


def _fail(message):
    raise OSError(message)


class _OptionalCapabilityUnsupported(Exception):
    pass


class _OptionalCapabilityMissing(Exception):
    pass


class _NVML:
    NVMLError_NotSupported = _OptionalCapabilityUnsupported
    NVMLError_FunctionNotFound = _OptionalCapabilityMissing

    def __init__(self):
        self.uuids = [b"GPU-Z", "GPU-A"]
        self.free = [3_000_000_000, 2_000_000_000]
        self.events = []

    def nvmlInit(self):
        self.events.append("init")

    def nvmlShutdown(self):
        self.events.append("shutdown")

    def nvmlDeviceGetCount(self):
        return len(self.uuids)

    def nvmlSystemGetDriverVersion(self):
        return b"560.10"

    def nvmlDeviceGetHandleByIndex(self, index):
        return index

    def nvmlDeviceGetUUID(self, handle):
        return self.uuids[handle]

    def nvmlDeviceGetName(self, handle):
        return f"Fake GPU {handle}"

    def nvmlDeviceGetMemoryInfo(self, handle):
        return SimpleNamespace(total=4_000_000_000, free=self.free[handle])

    def nvmlDeviceGetCudaComputeCapability(self, handle):
        if handle == 0:
            raise self.NVMLError_NotSupported()
        return (8, 6)


@pytest.fixture
def host_and_nvml(monkeypatch):
    host = SimpleNamespace(virtual_memory=lambda: SimpleNamespace(total=16_000_000_000),
                           cpu_count=lambda *, logical: 8 if logical else 4)
    nvml = _NVML()
    monkeypatch.setitem(sys.modules, "psutil", host)
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    return host, nvml


def test_visible_devices_are_uuid_ordered_and_fresh(host_and_nvml):
    _, nvml = host_and_nvml
    info = probe_hardware()
    assert (info.nvidia_status, info.nvidia_detail, info.driver_version) == (
        "visible", None, "560.10",
    )
    assert (info.total_ram_bytes, info.logical_cpus) == (16_000_000_000, 8)
    assert tuple(gpu.uuid for gpu in info.gpus) == ("GPU-A", "GPU-Z")
    assert tuple(gpu.compute_capability for gpu in info.gpus) == ((8, 6), None)
    nvml.free[1] = 1
    assert probe_hardware().gpus[0].free_vram_bytes == 1
    assert info.gpus[0].free_vram_bytes == 2_000_000_000
    assert nvml.events == ["init", "shutdown", "init", "shutdown"]


def test_successful_empty_enumeration_is_unsupported(host_and_nvml):
    host, nvml = host_and_nvml
    nvml.uuids = []
    host.cpu_count = lambda **kwargs: _fail("no cpu count")
    info = probe_hardware()
    assert info.nvidia_status == "no_device"
    assert info.nvidia_detail == "NVIDIA CUDA GPU required; this hardware is not supported yet"
    assert (info.gpus, info.logical_cpus) == ((), None)
    assert nvml.events == ["init", "shutdown"]


def test_unavailable_binding_and_error_details(host_and_nvml, monkeypatch):
    _, nvml = host_and_nvml
    monkeypatch.setitem(sys.modules, "pynvml", None)
    missing = probe_hardware()
    assert missing.nvidia_status == "unavailable"
    assert "pynvml" in missing.nvidia_detail
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    nvml.nvmlInit = lambda: _fail("permission denied on device nodes")
    blocked = probe_hardware()
    assert blocked.nvidia_status == "unavailable"
    assert "permission denied on device nodes" in blocked.nvidia_detail
    assert nvml.events == []


def test_broken_driver_does_not_prove_absence(host_and_nvml):
    _, nvml = host_and_nvml
    nvml.nvmlSystemGetDriverVersion = lambda: _fail("driver/library version mismatch")
    info = probe_hardware()
    assert info.nvidia_status == "unavailable"
    assert "driver/library version mismatch" in info.nvidia_detail
    assert nvml.events == ["init", "shutdown"]


def test_partial_and_total_device_record_failure(host_and_nvml):
    _, nvml = host_and_nvml
    nvml.free[1] = 5_000_000_000
    partial = probe_hardware()
    assert partial.nvidia_status == "visible"
    assert tuple(gpu.uuid for gpu in partial.gpus) == ("GPU-Z",)
    assert "device index 1" in partial.nvidia_detail
    nvml.nvmlDeviceGetMemoryInfo = lambda _: _fail("VM blocked memory inspection")
    unavailable = probe_hardware()
    assert unavailable.nvidia_status == "unavailable"
    assert unavailable.gpus == ()
    assert "VM blocked memory inspection" in unavailable.nvidia_detail
    assert nvml.events == ["init", "shutdown", "init", "shutdown"]


def test_host_ram_failure_is_typed(host_and_nvml):
    host, nvml = host_and_nvml
    host.virtual_memory = lambda: _fail("failed to read meminfo")
    with pytest.raises(ProbeError, match="failed to read meminfo") as caught:
        probe_hardware()
    assert isinstance(caught.value, ArchivistError)
    assert nvml.events == []


def test_inconsistent_hardware_record_is_rejected():
    with pytest.raises(ValidationError, match="GPU records and a driver version"):
        HardwareInfo(nvidia_status="visible", nvidia_detail=None, driver_version=None,
                     gpus=(), total_ram_bytes=1, logical_cpus=None)

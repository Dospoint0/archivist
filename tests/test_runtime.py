"""CAT-4/CAT-5: runtime lifecycle, model stores and downloads.

Fake backends, fake ``llama_cpp``/NVML modules and a fake transport only: no model
weights, GPU work or network. Stores live under ``tmp_path``; developer-repo mode
uses a fake repository root there, never the real ``models/`` folder.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from pydantic import ValidationError

import archivist._cuda
from archivist.catalog import (
    AnswerGroup,
    Artifact,
    Catalog,
    EvaluationPolicy,
    InputLimit,
    MetricRule,
    ModelDescriptor,
    Profile,
    RoleChoice,
    RoleLimit,
    Selection,
)
from archivist.errors import ArchivistError
from archivist.runtime import (
    DEV_DOWNLOAD_CAP_BYTES,
    DownloadConsent,
    DownloadPlan,
    LlamaCppBackend,
    LlamaProfileSettings,
    ModelRuntimeError,
    ModelSetupError,
    ModelStore,
    RuntimeManager,
    VerifiedArtifact,
    _https_transport,
    download_models,
    plan_downloads,
    resolve_model_store,
    verify_model_files,
)

GPU = "GPU-fake-0"
GENERATION = {"image", "extraction", "summarizer", "answer"}
POLICY = EvaluationPolicy(
    solo_suite_ids=(), answer_suite_id="ask-suite", solo_metrics=(),
    answer_metric=MetricRule(metric_id="m", direction="higher", accepted_floor=None),
    fit_harness_id="h", reference_device_name="d",
    sourcing_metric=MetricRule(metric_id="s", direction="higher", accepted_floor=None),
    required_sourcing_gain=0.1,
)


def _sha(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _artifact(path: str, data: bytes) -> Artifact:
    return Artifact(
        path=path, url=f"https://huggingface.co/org/repo/resolve/{'a' * 40}/{path}",
        size_bytes=len(data), sha256=_sha(data),
    )


def _limit(role: str) -> RoleLimit:
    return RoleLimit(role=role, limit=InputLimit(
        unit="milliseconds" if role == "audio" else "tokens", max_input=128,
        prefix_headroom_tokens=16 if role == "embedding" else 0,
        max_output_tokens=32 if role in GENERATION else None,
    ))


CONTENT = {
    "whisper/model.bin": b"audio weights",
    "vlm/model.gguf": b"vision weights",
    "vlm/mmproj.gguf": b"projector",
    "llm/model.gguf": b"answer weights",
    "emb/model.gguf": b"embedding weights",
    "rr/model.gguf": b"reranker weights",
    "dual/model.gguf": b"dual weights",
}
ARTIFACTS = {path: _artifact(path, data) for path, data in CONTENT.items()}

# model id, backend, roles, artifact paths
MODELS = (
    ("whisper", "faster_whisper", ("audio",), ("whisper/model.bin",)),
    ("vlm", "llama_cpp", ("image",), ("vlm/model.gguf", "vlm/mmproj.gguf")),
    ("llm", "llama_cpp", ("extraction", "summarizer", "answer"), ("llm/model.gguf",)),
    ("emb", "llama_cpp", ("embedding",), ("emb/model.gguf",)),
    ("rr", "llama_cpp", ("reranker",), ("rr/model.gguf",)),
    ("dual", "llama_cpp", ("embedding", "reranker"), ("dual/model.gguf",)),
)


def _catalog() -> Catalog:
    models, profiles = [], []
    for model_id, backend, roles, paths in MODELS:
        models.append(ModelDescriptor(
            id=model_id, label=model_id, roles=roles, backend=backend, license_id="MIT",
            license_url="https://example.invalid/license",
            artifacts=tuple(ARTIFACTS[path] for path in paths),
        ))
        profiles.append(Profile(
            id=f"{model_id}-p", model_id=model_id, runtime_id="fake-rt",
            roles=tuple(_limit(role) for role in roles), artifact_paths=paths,
            min_system_ram_bytes=1000, min_cuda_compute=(8, 6),
        ))
    return Catalog(models=tuple(models), profiles=tuple(profiles), benchmarks=(), policy=POLICY)


CATALOG = _catalog()
PROFILES = {profile.id: profile for profile in CATALOG.profiles}
INGEST = (("audio", "whisper-p"), ("image", "vlm-p"), ("extraction", "llm-p"),
          ("summarizer", "llm-p"), ("embedding", "emb-p"))


def _selection(ask=("emb-p", "rr-p", "llm-p"), ingest=INGEST) -> Selection:
    return Selection(
        gpu_uuid=GPU,
        ingest=tuple(RoleChoice(role=role, profile_id=pid) for role, pid in ingest),
        ask=AnswerGroup(embedding_profile_id=ask[0], reranker_profile_id=ask[1],
                        answer_profile_id=ask[2], support_check=False),
    )


def _files(root: Path = Path("/nonexistent-store")) -> tuple[VerifiedArtifact, ...]:
    return tuple(
        VerifiedArtifact(artifact=artifact, local_path=root / artifact.path)
        for artifact in ARTIFACTS.values()
    )


class FakeHandle:
    def __init__(self, backend: FakeBackend, profile_id: str, roles: tuple[str, ...]):
        self.backend, self.profile_id, self.roles = backend, profile_id, roles
        self.closed = 0

    def close(self) -> None:
        self.closed += 1
        self.backend.events.append(("close", self.profile_id))
        if self.profile_id in self.backend.fail_close:
            raise RuntimeError(f"close {self.profile_id} failed")


class FakeBackend:
    def __init__(self, *, fail_load=(), fail_close=(), wrong_id=(), extra_role=()):
        self.events: list[tuple[str, str]] = []
        self.calls: list[tuple[str, tuple[str, ...], str]] = []
        self.handles: list[FakeHandle] = []
        self.fail_load, self.fail_close = set(fail_load), set(fail_close)
        self.wrong_id, self.extra_role = set(wrong_id), set(extra_role)

    def load(self, profile, files, gpu_uuid):
        self.calls.append((profile.id, tuple(f.artifact.path for f in files), gpu_uuid))
        if profile.id in self.fail_load:
            raise ValueError(f"cannot load {profile.id}")
        roles = tuple(item.role for item in profile.roles)
        if profile.id in self.extra_role:
            roles += ("audio",)
        pid = "someone-else" if profile.id in self.wrong_id else profile.id
        handle = FakeHandle(self, pid, roles)
        self.handles.append(handle)
        self.events.append(("load", profile.id))
        return handle


def _manager(backend=None, selection=None, files=None):
    backend = backend or FakeBackend()
    manager = RuntimeManager(CATALOG, selection or _selection(), backend,
                             _files() if files is None else files)
    return manager, backend


# ------------------------------------------------------------------ RuntimeManager


def test_errors_are_typed_archivist_errors():
    assert issubclass(ModelSetupError, ArchivistError)
    assert issubclass(ModelRuntimeError, ArchivistError)


def test_constructor_validates_without_loading():
    manager, backend = _manager()
    assert backend.events == []
    with pytest.raises(ValueError, match="not in the catalog"):
        _manager(selection=_selection(ask=("emb-p", "missing", "llm-p")))
    with pytest.raises(ValueError, match="does not support"):
        _manager(selection=_selection(ask=("rr-p", "rr-p", "llm-p")))
    without_llm = tuple(f for f in _files() if f.artifact.path != "llm/model.gguf")
    with pytest.raises(ModelRuntimeError, match="llm/model.gguf"):
        _manager(files=without_llm)
    with pytest.raises(ModelRuntimeError, match="two"):
        _manager(files=_files() + _files()[:1])
    changed = ARTIFACTS["emb/model.gguf"].model_copy(update={"size_bytes": 999})
    bad = tuple(f for f in _files() if f.artifact.path != "emb/model.gguf") + (
        VerifiedArtifact(artifact=changed, local_path=Path("/x/emb/model.gguf")),
    )
    with pytest.raises(ModelRuntimeError, match="differs"):
        _manager(files=bad)


def test_ingest_keeps_one_resident_profile_and_reuses_it():
    manager, backend = _manager()
    with manager.ingest("extraction") as view:
        assert view.roles == ("extraction",)
        first = view.handle("extraction")
        with pytest.raises(ModelRuntimeError):
            view.handle("summarizer")
    with manager.ingest("summarizer") as view:
        assert view.handle("summarizer") is first
    assert backend.events == [("load", "llm-p")]
    with manager.ingest("image") as view:
        assert view.handle("image").profile_id == "vlm-p"
    # The old profile is released before the next one loads.
    assert backend.events == [("load", "llm-p"), ("close", "llm-p"), ("load", "vlm-p")]
    assert backend.calls[-1] == ("vlm-p", ("vlm/model.gguf", "vlm/mmproj.gguf"), GPU)
    with pytest.raises(ModelRuntimeError, match="reranker"):
        with manager.ingest("reranker"):
            pass


def test_view_expires_after_the_block():
    manager, _ = _manager()
    with manager.ingest("audio") as view:
        pass
    with pytest.raises(ModelRuntimeError, match="expired"):
        view.handle("audio")


def test_ask_loads_full_group_in_order_and_retains_it():
    manager, backend = _manager()
    with manager.ingest("embedding"):
        pass
    for _ in range(3):
        with manager.ask() as view:
            assert view.roles == ("embedding", "reranker", "answer")
            assert [view.handle(r).profile_id for r in view.roles] == ["emb-p", "rr-p", "llm-p"]
            with pytest.raises(ModelRuntimeError):
                view.handle("audio")
    # Ingest -> ask tears down even the shared embedding profile, then loads all three.
    assert backend.events == [
        ("load", "emb-p"), ("close", "emb-p"),
        ("load", "emb-p"), ("load", "rr-p"), ("load", "llm-p"),
    ]
    with manager.ingest("audio"):
        pass
    assert backend.events[5:] == [
        ("close", "llm-p"), ("close", "rr-p"), ("close", "emb-p"), ("load", "whisper-p"),
    ]


def test_profile_shared_by_ask_roles_loads_once():
    manager, backend = _manager(selection=_selection(ask=("dual-p", "dual-p", "llm-p")))
    with manager.ask() as view:
        assert view.handle("embedding") is view.handle("reranker")
    assert backend.events == [("load", "dual-p"), ("load", "llm-p")]


def test_load_failure_closes_the_transition_and_exposes_nothing():
    manager, backend = _manager(backend=FakeBackend(fail_load={"rr-p"}))
    with pytest.raises(ModelRuntimeError) as caught:
        with manager.ask():
            pytest.fail("no view may be exposed after a failed load")
    assert isinstance(caught.value.__cause__, ValueError)
    assert backend.events == [("load", "emb-p"), ("close", "emb-p")]
    backend.fail_load.clear()
    with manager.ask() as view:  # Still usable: nothing was left resident.
        assert view.handle("reranker").profile_id == "rr-p"
    assert backend.events[2:] == [("load", "emb-p"), ("load", "rr-p"), ("load", "llm-p")]


@pytest.mark.parametrize("backend", [
    FakeBackend(wrong_id={"llm-p"}), FakeBackend(extra_role={"llm-p"}),
], ids=["wrong-profile", "role-outside-profile"])
def test_mismatched_handle_is_closed_and_rejected(backend):
    manager, _ = _manager(backend=backend)
    with pytest.raises(ModelRuntimeError):
        with manager.ingest("extraction"):
            pass
    assert [h.closed for h in backend.handles] == [1]


def test_cleanup_failure_makes_the_manager_unusable():
    manager, backend = _manager(backend=FakeBackend(fail_close={"llm-p"}))
    with manager.ingest("extraction"):
        pass
    with pytest.raises(ModelRuntimeError, match="releasing"):
        with manager.ingest("audio"):
            pass
    with pytest.raises(ModelRuntimeError, match="unusable"):
        with manager.ingest("extraction"):
            pass
    assert ("load", "whisper-p") not in backend.events

    manager, backend = _manager(backend=FakeBackend(fail_load={"llm-p"}, fail_close={"rr-p"}))
    with pytest.raises(ModelRuntimeError):
        with manager.ask():
            pass
    assert backend.events == [("load", "emb-p"), ("load", "rr-p"), ("close", "rr-p"),
                              ("close", "emb-p")]
    with pytest.raises(ModelRuntimeError, match="unusable"):
        with manager.ingest("audio"):
            pass


def test_body_exception_propagates_and_keeps_residents():
    manager, backend = _manager()
    with pytest.raises(KeyError):
        with manager.ask():
            raise KeyError("boom")
    with manager.ask():
        pass
    assert [event for event in backend.events if event[0] == "load"] == [
        ("load", "emb-p"), ("load", "rr-p"), ("load", "llm-p"),
    ]


def test_nested_borrow_and_close_inside_borrow_fail():
    manager, _ = _manager()
    with manager.ingest("audio") as view:
        with pytest.raises(ModelRuntimeError, match="nested"):
            with manager.ask():
                pass
        with pytest.raises(ModelRuntimeError):
            manager.close()
        assert view.handle("audio").profile_id == "whisper-p"


def test_borrows_are_exclusive_across_threads():
    manager, backend = _manager()
    entered, release, order = threading.Event(), threading.Event(), []

    def first():
        with manager.ingest("audio"):
            entered.set()
            release.wait(5)
            order.append("first done")

    def second():
        entered.wait(5)
        with manager.ingest("image"):
            order.append("second in")

    threads = [threading.Thread(target=first), threading.Thread(target=second)]
    for thread in threads:
        thread.start()
    entered.wait(5)
    time.sleep(0.05)
    assert order == []
    release.set()
    for thread in threads:
        thread.join(5)
    assert order == ["first done", "second in"]
    assert backend.events == [("load", "whisper-p"), ("close", "whisper-p"), ("load", "vlm-p")]


def test_close_is_idempotent_and_blocks_future_borrows():
    manager, backend = _manager()
    with manager.ask():
        pass
    manager.close()
    manager.close()
    assert backend.events[3:] == [("close", "llm-p"), ("close", "rr-p"), ("close", "emb-p")]
    with pytest.raises(ModelRuntimeError, match="closed"):
        with manager.ingest("audio"):
            pass

    manager, backend = _manager(backend=FakeBackend(fail_close={"rr-p"}))
    with manager.ask():
        pass
    with pytest.raises(ModelRuntimeError):
        manager.close()
    assert [h.closed for h in backend.handles] == [1, 1, 1]  # Attempted every handle.
    manager.close()


# ------------------------------------------------------------- LlamaCppBackend


def _settings(**changes) -> LlamaProfileSettings:
    return LlamaProfileSettings(**{
        "model_path": "llm/model.gguf", "n_ctx": 2048, "n_batch": 512, "n_ubatch": 512,
        "embedding": False, "pooling_type": None, "flash_attn": True, "chat_format": None,
        "projector_path": None, "chat_handler": None, "min_free_vram_bytes": 1000,
        **changes,
    })


def test_llama_settings_require_projector_and_handler_together():
    with pytest.raises(ValidationError):
        _settings(projector_path="vlm/mmproj.gguf")
    with pytest.raises(ValidationError):
        _settings(chat_handler="Qwen25VLChatHandler")


@pytest.fixture
def store(tmp_path) -> ModelStore:
    root = tmp_path / "app" / "models"
    for path, data in CONTENT.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return ModelStore(root=root, mode="app_data")


class FakeLlama:
    instances: list[FakeLlama] = []

    def __init__(self, module, **kwargs):
        self.kwargs, self.closed = kwargs, False
        module.log(module.load_log)
        if module.load_error:
            raise ValueError(module.load_error)
        FakeLlama.instances.append(self)

    def close(self):
        self.closed = True


@pytest.fixture
def fake_gpu(monkeypatch):
    """Install fake llama_cpp, pynvml and psutil modules; return the llama_cpp fake."""
    preloads = []
    monkeypatch.setattr(archivist._cuda, "preload_cuda12", lambda: preloads.append(1) or ())
    llama = ModuleType("llama_cpp")
    logger = ModuleType("llama_cpp._logger")
    logger.llama_log_callback = "default-callback"
    llama._logger = logger
    llama.preloads = preloads
    llama.callback = None
    llama.offload = True
    llama.load_log = "load_tensors: offloaded 29/29 layers to GPU\n"
    llama.load_error = None
    llama.LLAMA_SPLIT_MODE_NONE = 0
    llama.llama_supports_gpu_offload = lambda: llama.offload
    llama.llama_log_callback = lambda function: function

    def log_set(callback, _user):
        llama.callback = callback

    llama.llama_log_set = log_set
    llama.log = lambda text: llama.callback(1, text.encode(), None)
    llama.Llama = lambda **kwargs: FakeLlama(llama, **kwargs)
    monkeypatch.setitem(sys.modules, "llama_cpp", llama)
    monkeypatch.setitem(sys.modules, "llama_cpp._logger", logger)

    nvml = ModuleType("pynvml")
    nvml.devices = [("GPU-other", 8_000_000_000, (8, 9)), (GPU, 4_000_000_000, (8, 6))]
    nvml.nvmlInit = nvml.nvmlShutdown = lambda: None
    nvml.nvmlDeviceGetCount = lambda: len(nvml.devices)
    nvml.nvmlDeviceGetHandleByIndex = lambda index: nvml.devices[index]
    nvml.nvmlDeviceGetUUID = lambda device: device[0]
    nvml.nvmlDeviceGetMemoryInfo = lambda device: SimpleNamespace(free=device[1])
    nvml.nvmlDeviceGetCudaComputeCapability = lambda device: device[2]
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    psutil = ModuleType("psutil")
    psutil.virtual_memory = lambda: SimpleNamespace(total=16_000_000_000)
    monkeypatch.setitem(sys.modules, "psutil", psutil)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    FakeLlama.instances = []
    llama.nvml = nvml
    return llama


def _verified(store: ModelStore, *paths: str) -> tuple[VerifiedArtifact, ...]:
    return verify_model_files(store, tuple(ARTIFACTS[path] for path in paths))


def test_llama_backend_loads_fully_on_the_selected_device(store, fake_gpu):
    backend = LlamaCppBackend("fake-rt", {"llm-p": _settings()})
    handle = backend.load(PROFILES["llm-p"], _verified(store, "llm/model.gguf"), GPU)
    assert fake_gpu.preloads == [1]
    assert handle.profile_id == "llm-p" and handle.roles == ("extraction", "summarizer", "answer")
    kwargs = handle.llama.kwargs
    assert (kwargs["n_gpu_layers"], kwargs["split_mode"], kwargs["main_gpu"]) == (-1, 0, 1)
    assert kwargs["model_path"] == str(store.root / "llm/model.gguf")
    assert fake_gpu.callback == "default-callback"  # The global log hook was restored.
    llama = handle.llama
    handle.close()
    handle.close()
    assert llama.closed
    with pytest.raises(ModelRuntimeError, match="closed"):
        handle.llama


@pytest.mark.parametrize("change, match", [
    ({"load_log": "load_tensors: offloaded 20/29 layers to GPU\n"}, "full GPU offload"),
    ({"load_log": "nothing useful\n"}, "full GPU offload"),
    ({"load_error": "Failed to load model from file"}, "no CPU fallback"),
    ({"offload": False}, "cannot offload"),
])
def test_llama_backend_fails_closed(store, fake_gpu, change, match):
    for key, value in change.items():
        setattr(fake_gpu, key, value)
    backend = LlamaCppBackend("fake-rt", {"llm-p": _settings()})
    with pytest.raises(ModelRuntimeError, match=match):
        backend.load(PROFILES["llm-p"], _verified(store, "llm/model.gguf"), GPU)
    assert all(instance.closed for instance in FakeLlama.instances)
    assert fake_gpu.callback in (None, "default-callback")


@pytest.mark.parametrize("setup, match", [
    (lambda gpu, mp: setattr(gpu.nvml, "devices", [("GPU-other", 10**10, (8, 9))]), "not visible"),
    (lambda gpu, mp: setattr(gpu.nvml, "devices", [(GPU, 999, (8, 6))]), "free VRAM"),
    (lambda gpu, mp: setattr(gpu.nvml, "devices", [(GPU, 10**10, (7, 5))]), "compute"),
    (lambda gpu, mp: mp.setenv("CUDA_VISIBLE_DEVICES", "1"), "CUDA_VISIBLE_DEVICES"),
    (lambda gpu, mp: mp.delenv("CUDA_DEVICE_ORDER"), "PCI_BUS_ID"),
])
def test_llama_backend_rechecks_the_device(store, fake_gpu, monkeypatch, setup, match):
    setup(fake_gpu, monkeypatch)
    backend = LlamaCppBackend("fake-rt", {"llm-p": _settings()})
    with pytest.raises(ModelRuntimeError, match=match):
        backend.load(PROFILES["llm-p"], _verified(store, "llm/model.gguf"), GPU)
    assert FakeLlama.instances == []


def test_llama_backend_checks_configuration_before_importing(store, monkeypatch):
    def forbidden():
        raise AssertionError("must not start CUDA")

    monkeypatch.setattr(archivist._cuda, "preload_cuda12", forbidden)
    monkeypatch.setitem(sys.modules, "llama_cpp", None)
    files = _verified(store, "llm/model.gguf")
    profile = PROFILES["llm-p"]
    with pytest.raises(ModelRuntimeError, match="runtime"):
        LlamaCppBackend("other-rt", {"llm-p": _settings()}).load(profile, files, GPU)
    with pytest.raises(ModelRuntimeError, match="settings"):
        LlamaCppBackend("fake-rt", {}).load(profile, files, GPU)
    with pytest.raises(ModelRuntimeError, match="do not match"):
        LlamaCppBackend("fake-rt", {"llm-p": _settings(model_path="x/other.gguf")}).load(
            profile, files, GPU)
    with pytest.raises(ModelRuntimeError, match="do not match"):
        LlamaCppBackend("fake-rt", {"llm-p": _settings()}).load(profile, (), GPU)
    # Same size, different bytes: revalidation rehashes and refuses the file.
    (store.root / "llm/model.gguf").write_bytes(b"answer WEIGHTS")
    with pytest.raises(ModelRuntimeError, match="SHA-256"):
        LlamaCppBackend("fake-rt", {"llm-p": _settings()}).load(profile, files, GPU)


# --------------------------------------------------------------------- stores


def test_resolve_model_store_modes(tmp_path):
    app = tmp_path / "appdata"
    assert resolve_model_store(app) == ModelStore(root=app / "models", mode="app_data")
    assert not app.exists()
    other = tmp_path / "predownloaded"
    other.mkdir()
    assert resolve_model_store(app, override=other) == ModelStore(
        root=other.resolve(), mode="predownloaded")
    with pytest.raises(ModelSetupError):
        resolve_model_store(app, override=tmp_path / "missing")
    with pytest.raises(ModelSetupError):
        resolve_model_store(Path("relative/app"))

    repo = tmp_path / "repo"
    with pytest.raises(ModelSetupError):  # No repo models/ folder.
        resolve_model_store(app, dev_repo_root=repo)
    (repo / "models" / "sub").mkdir(parents=True)
    assert resolve_model_store(app, dev_repo_root=repo) == ModelStore(
        root=repo / "models", mode="developer_repo")
    assert resolve_model_store(app, dev_repo_root=repo, override=repo / "models" / "sub") == (
        ModelStore(root=(repo / "models" / "sub").resolve(), mode="predownloaded"))
    with pytest.raises(ModelSetupError, match="inside"):
        resolve_model_store(app, dev_repo_root=repo, override=other)

    linked = tmp_path / "linked-repo"
    linked.mkdir()
    (linked / "models").symlink_to(other)
    with pytest.raises(ModelSetupError):
        resolve_model_store(app, dev_repo_root=linked)


def test_verify_model_files_reports_every_problem(store, tmp_path):
    files = tuple(ARTIFACTS.values())
    verified = verify_model_files(store, files + files[:2])
    assert [v.artifact for v in verified] == list(files)
    assert verified[0].local_path == store.root / files[0].path

    root = store.root
    (root / "whisper/model.bin").unlink()
    (root / "vlm/model.gguf").write_bytes(b"short")
    (root / "vlm/mmproj.gguf").write_bytes(b"PROJECTOR")
    (root / "emb/model.gguf").unlink()
    (root / "emb/model.gguf").mkdir()
    outside = tmp_path / "outside.gguf"
    outside.write_bytes(CONTENT["rr/model.gguf"])
    (root / "rr/model.gguf").unlink()
    (root / "rr/model.gguf").symlink_to(outside)
    with pytest.raises(ModelSetupError) as caught:
        verify_model_files(store, files)
    message = str(caught.value)
    for expected in ("whisper/model.bin: missing", "vlm/model.gguf: size 5", "vlm/mmproj.gguf: SHA",
                     "emb/model.gguf: not a regular", "rr/model.gguf: symlink escapes"):
        assert expected in message, (expected, message)
    assert "llm/model.gguf" not in message


def test_verify_rejects_conflicting_or_aliased_records(store):
    one = ARTIFACTS["llm/model.gguf"]
    with pytest.raises(ValueError):
        verify_model_files(store, (one, one.model_copy(update={"size_bytes": 1})))
    with pytest.raises(ValueError):
        verify_model_files(store, (one, one.model_copy(update={"path": "LLM/model.gguf"})))


def test_plan_downloads_lists_missing_and_invalid_files_sorted(store):
    (store.root / "rr/model.gguf").unlink()
    (store.root / "emb/model.gguf").write_bytes(b"x")
    files = tuple(ARTIFACTS.values())
    plan = plan_downloads(store, files, purpose="first-run setup")
    assert [f.path for f in plan.files] == ["emb/model.gguf", "rr/model.gguf"]
    assert plan.total_bytes == len(CONTENT["emb/model.gguf"]) + len(CONTENT["rr/model.gguf"])
    assert (store.root / "emb/model.gguf").read_bytes() == b"x"  # Read-only.
    for purpose in ("", "two\nlines", " padded "):
        with pytest.raises(ValueError):
            plan_downloads(store, files, purpose=purpose)

    readonly = ModelStore(root=store.root, mode="predownloaded")
    with pytest.raises(ModelSetupError, match="rr/model.gguf"):
        plan_downloads(readonly, files, purpose="setup")
    ok = (ARTIFACTS["llm/model.gguf"],)
    assert plan_downloads(readonly, ok, purpose="setup").files == ()


# ------------------------------------------------------------------ downloads


class FakeTransport:
    def __init__(self, bodies=None, *, fail=None, endless=()):
        self.bodies = dict(bodies if bodies is not None else CONTENT)
        self.fail, self.endless = fail, set(endless)
        self.urls: list[str] = []
        self.closed = 0
        self.yielded = 0

    def __call__(self, url):
        self.urls.append(url)
        path = url.split(f"{'a' * 40}/", 1)[1]
        if path == self.fail:
            raise OSError("connection reset")
        return self._stream(path)

    def _stream(self, path):
        try:
            if path in self.endless:
                while True:
                    self.yielded += 1
                    yield b"x" * 4
            data = self.bodies[path]
            yield data[:3]
            yield data[3:]
        finally:
            self.closed += 1


def _consent(plan: DownloadPlan, approved: bool = True) -> DownloadConsent:
    return DownloadConsent(plan=plan, approved=approved)


def _empty_app_store(tmp_path) -> ModelStore:
    return ModelStore(root=tmp_path / "fresh-app" / "models", mode="app_data")


def _staging_files(root: Path) -> list[Path]:
    staging = root / ".staging"
    return sorted(staging.iterdir()) if staging.exists() else []


def test_download_publishes_verified_files_in_plan_order(tmp_path):
    store = _empty_app_store(tmp_path)
    files = (ARTIFACTS["rr/model.gguf"], ARTIFACTS["emb/model.gguf"])
    plan = plan_downloads(store, files, purpose="setup")
    assert not store.root.exists()
    transport = FakeTransport()
    result = download_models(plan, _consent(plan), transport=transport)
    assert [v.artifact.path for v in result] == ["emb/model.gguf", "rr/model.gguf"]
    assert transport.closed == 2 and len(transport.urls) == 2
    assert (store.root / "rr/model.gguf").read_bytes() == CONTENT["rr/model.gguf"]
    assert _staging_files(store.root) == []
    assert verify_model_files(store, files)  # Reusable offline.
    again = plan_downloads(store, files, purpose="setup")
    assert again.files == ()
    assert download_models(again, _consent(again), transport=FakeTransport(fail="x")) == ()


def test_download_needs_consent_for_the_exact_plan(tmp_path):
    store = _empty_app_store(tmp_path)
    plan = plan_downloads(store, (ARTIFACTS["rr/model.gguf"],), purpose="setup")
    other = plan_downloads(store, (ARTIFACTS["emb/model.gguf"],), purpose="setup")
    transport = FakeTransport()
    for consent in (_consent(plan, approved=False), _consent(other)):
        with pytest.raises(ModelSetupError):
            download_models(plan, consent, transport=transport)
    assert transport.urls == [] and not store.root.exists()

    readonly = DownloadPlan(store=ModelStore(root=store.root, mode="predownloaded"),
                            files=plan.files, total_bytes=plan.total_bytes, purpose="setup")
    with pytest.raises(ModelSetupError, match="read-only"):
        download_models(readonly, _consent(readonly), transport=transport)
    assert transport.urls == []


def test_download_refuses_a_held_lock_or_a_changed_store(tmp_path):
    store = _empty_app_store(tmp_path)
    store.root.mkdir(parents=True)
    plan = plan_downloads(store, (ARTIFACTS["rr/model.gguf"],), purpose="setup")
    transport = FakeTransport()
    with open(store.root / ".download.lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ModelSetupError, match="another model download"):
            download_models(plan, _consent(plan), transport=transport)
    (store.root / "rr").mkdir()
    (store.root / "rr/model.gguf").write_bytes(CONTENT["rr/model.gguf"])
    with pytest.raises(ModelSetupError, match="plan and confirm again"):
        download_models(plan, _consent(plan), transport=transport)
    assert transport.urls == []


@pytest.mark.parametrize("transport, match", [
    (FakeTransport(endless={"rr/model.gguf"}), "more than"),
    (FakeTransport({**CONTENT, "rr/model.gguf": b"reranker"}), "received 8 bytes"),
    (FakeTransport({**CONTENT, "rr/model.gguf": b"reranker weightZ"}), "SHA-256"),
    (FakeTransport(fail="rr/model.gguf"), "connection reset"),
])
def test_failed_transfer_leaves_no_usable_file(tmp_path, transport, match):
    store = _empty_app_store(tmp_path)
    files = (ARTIFACTS["emb/model.gguf"], ARTIFACTS["rr/model.gguf"])
    plan = plan_downloads(store, files, purpose="setup")
    with pytest.raises(ModelSetupError, match=match):
        download_models(plan, _consent(plan), transport=transport)
    assert transport.yielded < 10  # A too-large body is aborted at the declared size.
    assert not (store.root / "rr/model.gguf").exists()
    assert _staging_files(store.root) == []
    # The file published before the failure stays and is reused.
    assert [f.path for f in plan_downloads(store, files, purpose="setup").files] == [
        "rr/model.gguf"]


def test_invalid_existing_file_is_replaced(tmp_path):
    store = _empty_app_store(tmp_path)
    (store.root / "rr").mkdir(parents=True)
    (store.root / "rr/model.gguf").write_bytes(b"corrupt")
    plan = plan_downloads(store, (ARTIFACTS["rr/model.gguf"],), purpose="setup")
    download_models(plan, _consent(plan), transport=FakeTransport())
    assert (store.root / "rr/model.gguf").read_bytes() == CONTENT["rr/model.gguf"]


def test_https_transport_refuses_plain_http():
    with pytest.raises(ModelSetupError, match="non-HTTPS"):
        next(iter(_https_transport("http://huggingface.co/x")))


# ------------------------------------------------------- developer ledger and cap

HEADER = ("# Model downloads (P-72; hard stop at 30 GB total)\n\n"
          "| File | Source | Size (bytes) | Purpose |\n| --- | --- | --- | --- |\n")


def _dev_store(tmp_path, ledger: str | None = HEADER) -> ModelStore:
    repo = tmp_path / "fake-repo"
    (repo / "models").mkdir(parents=True)
    if ledger is not None:
        (repo / "models" / "DOWNLOADS.md").write_text(ledger, encoding="utf-8")
    (repo / "models" / ".gpu.lock").write_bytes(b"")
    return resolve_model_store(tmp_path / "unused", dev_repo_root=repo)


def _row(path: str, size: int, purpose: str = "bench") -> str:
    url = f"https://huggingface.co/org/repo/resolve/{'a' * 40}/{path}"
    return f"| {path} | {url} | {size} | {purpose} |\n"


def test_developer_download_appends_ledger_rows(tmp_path):
    store = _dev_store(tmp_path, HEADER + _row("emb/model.gguf", 17) + "\n")
    files = (ARTIFACTS["emb/model.gguf"], ARTIFACTS["rr/model.gguf"])
    plan = plan_downloads(store, files, purpose="bench a|b")
    download_models(plan, _consent(plan), transport=FakeTransport())
    ledger = (store.root / "DOWNLOADS.md").read_text(encoding="utf-8")
    rr = ARTIFACTS["rr/model.gguf"]
    assert ledger == (HEADER + _row("emb/model.gguf", 17)
                      + f"| rr/model.gguf | {rr.url} | {rr.size_bytes} | bench a\\|b |\n\n")
    # A retry reuses the identical reservations instead of adding rows.
    (store.root / "rr/model.gguf").unlink()
    plan = plan_downloads(store, files, purpose="other purpose")
    download_models(plan, _consent(plan), transport=FakeTransport())
    assert (store.root / "DOWNLOADS.md").read_text(encoding="utf-8") == ledger


def test_developer_cap_is_inclusive_and_counts_untracked_bytes(tmp_path):
    rr = ARTIFACTS["rr/model.gguf"]
    other = DEV_DOWNLOAD_CAP_BYTES - rr.size_bytes
    store = _dev_store(tmp_path, HEADER + _row("big/elsewhere.gguf", other))
    (store.root / ".download.lock").write_bytes(b"")
    plan = plan_downloads(store, (rr,), purpose="bench")
    assert download_models(plan, _consent(plan), transport=FakeTransport())  # Equality is OK.

    store = _dev_store(tmp_path / "second", HEADER + _row("big/elsewhere.gguf", other))
    (store.root / "stray.bin").write_bytes(b"1")
    before = (store.root / "DOWNLOADS.md").read_text(encoding="utf-8")
    plan = plan_downloads(store, (rr,), purpose="bench")
    transport = FakeTransport()
    with pytest.raises(ModelSetupError, match="hard stop"):
        download_models(plan, _consent(plan), transport=transport)
    assert transport.urls == []
    assert (store.root / "DOWNLOADS.md").read_text(encoding="utf-8") == before
    assert not (store.root / "rr").exists()


def test_existing_tracked_file_is_not_counted_twice(tmp_path):
    emb, rr = ARTIFACTS["emb/model.gguf"], ARTIFACTS["rr/model.gguf"]
    other = DEV_DOWNLOAD_CAP_BYTES - emb.size_bytes - rr.size_bytes
    store = _dev_store(tmp_path, HEADER + _row("emb/model.gguf", emb.size_bytes)
                       + _row("big/elsewhere.gguf", other))
    (store.root / "emb").mkdir()
    (store.root / "emb/model.gguf").write_bytes(CONTENT["emb/model.gguf"])
    plan = plan_downloads(store, (emb, rr), purpose="bench")
    download_models(plan, _consent(plan), transport=FakeTransport())
    assert (store.root / "rr/model.gguf").exists()


@pytest.mark.parametrize("ledger", [
    None,
    "| not the header |\n",
    HEADER.replace("| --- | --- | --- | --- |", "|---|---|---|---|"),
    HEADER + "| a.gguf | https://h/x | 12kB | bad size |\n",
    HEADER + "| ../escape.gguf | https://h/x | 12 | bad path |\n",
    HEADER + "| a.gguf | ftp://h/x | 12 | bad url |\n",
    HEADER + "| a.gguf | https://h/x | 12 |\n",
    HEADER + "\ntrailing text\n",
    "| stray pipe line\n" + HEADER,
], ids=["missing", "header", "rule", "size", "path", "url", "cells", "trailing", "pipe-before"])
def test_malformed_or_missing_ledger_is_a_hard_stop(tmp_path, ledger):
    store = _dev_store(tmp_path, ledger)
    plan = plan_downloads(store, (ARTIFACTS["rr/model.gguf"],), purpose="bench")
    transport = FakeTransport()
    with pytest.raises(ModelSetupError, match="hard stop"):
        download_models(plan, _consent(plan), transport=transport)
    assert transport.urls == []


def test_fake_repo_is_not_the_real_models_folder(tmp_path):
    store = _dev_store(tmp_path)
    assert store.mode == "developer_repo"
    assert Path(os.path.commonpath([store.root, tmp_path])) == tmp_path


@pytest.mark.parametrize("clip_backend, ok", [("CUDA1", True), ("CPU", False), ("CUDA0", False)])
def test_llama_backend_requires_projector_on_the_same_gpu(store, fake_gpu, monkeypatch,
                                                          clip_backend, ok):
    formats = ModuleType("llama_cpp.llama_chat_format")

    class Llava15ChatHandler:
        def __init__(self, clip_model_path, verbose):
            self.clip_model_path = clip_model_path
            self._exit_stack = SimpleNamespace(close=lambda: setattr(self, "freed", True))

        def _init_mtmd_context(self, llama):
            fake_gpu.log(f"clip_ctx: CLIP using {clip_backend} backend\n")

    class Qwen25VLChatHandler(Llava15ChatHandler):
        pass

    formats.Llava15ChatHandler, formats.Qwen25VLChatHandler = (
        Llava15ChatHandler, Qwen25VLChatHandler)
    fake_gpu.llama_chat_format = formats
    monkeypatch.setitem(sys.modules, "llama_cpp.llama_chat_format", formats)
    settings = _settings(model_path="vlm/model.gguf", projector_path="vlm/mmproj.gguf",
                         chat_handler="Qwen25VLChatHandler")
    backend = LlamaCppBackend("fake-rt", {"vlm-p": settings})
    files = _verified(store, "vlm/model.gguf", "vlm/mmproj.gguf")
    if ok:
        handle = backend.load(PROFILES["vlm-p"], files, GPU)
        handler = handle.llama.kwargs["chat_handler"]
        assert handler.clip_model_path == str(store.root / "vlm/mmproj.gguf")
        handle.close()
        assert handler.freed
    else:
        with pytest.raises(ModelRuntimeError, match="projector"):
            backend.load(PROFILES["vlm-p"], files, GPU)
        assert all(instance.closed for instance in FakeLlama.instances)
    with pytest.raises(ModelRuntimeError, match="chat handler"):
        LlamaCppBackend("fake-rt", {"vlm-p": settings.model_copy(
            update={"chat_handler": "NoSuchHandler"})}).load(PROFILES["vlm-p"], files, GPU)


def test_download_never_writes_through_a_link_out_of_the_store(tmp_path):
    store = _empty_app_store(tmp_path)
    store.root.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (store.root / "rr").symlink_to(outside)
    plan = plan_downloads(store, (ARTIFACTS["rr/model.gguf"],), purpose="setup")
    with pytest.raises(ModelSetupError, match="outside"):
        download_models(plan, _consent(plan), transport=FakeTransport())
    assert list(outside.iterdir()) == []

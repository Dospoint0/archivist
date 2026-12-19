"""Release assembly with actual ranking and local fake bytes, never native models."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from archivist import model_assembly as assembly
from archivist.catalog import Artifact, Catalog, Profile, select_models
from archivist.convert import audio
from archivist.runtime import DownloadConsent, LlamaProfileSettings, ModelRuntimeError, ModelSetupError
from test_catalog_selection import CAP, GROUP, _catalog, _gpu, _hardware, _ingest, _row, _solo


def _asset(path: str) -> Artifact:
    body = path.encode()
    return Artifact(
        path=path, url=f"https://huggingface.co/example/test/resolve/{'a' * 40}/{path}",
        size_bytes=len(body), sha256="sha256:" + hashlib.sha256(body).hexdigest(),
    )


def _install(root: Path, artifact: Artifact) -> None:
    path = root / artifact.path
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(artifact.path.encode())


def _build(runtime_id: str, backend: str) -> assembly._RuntimeBuild:
    return assembly._RuntimeBuild(
        runtime_id=runtime_id, backend=backend,
        distributions=tuple(assembly._DistributionBuild(
            name=name, version="fake-version",
            files=(assembly._BuildFile(path="fake.so", sha256=_asset("fake.so").sha256),),
        ) for name in sorted(assembly._REQUIRED_DISTRIBUTIONS[backend])),
    )


def _evidence(catalog: Catalog, executables: tuple, builds: tuple) -> assembly._ReleaseEvidence:
    return assembly._ReleaseEvidence(
        fingerprint=assembly._release_fingerprint(catalog, executables, builds),
        executables=executables, builds=builds,
    )


def _fixture(monkeypatch, *, speech_backend="pywhispercpp", support_on=False):
    monkeypatch.delenv("ARCHIVIST_MODELS_DIR", raising=False)
    benchmarks = (_row(GROUP, sourcing=0.5), *_ingest())
    if support_on:
        benchmarks += (_row(GROUP.model_copy(update={"support_check": True}), 0.99, sourcing=0.9),)
    baseline = _catalog(*benchmarks)
    models, profiles, executables = [], [], []
    for original in baseline.models:
        name = original.id
        if name == "audio":
            paths = ("audio.bin",) if speech_backend == "pywhispercpp" else tuple(
                f"ct2/{file}" for file in ("model.bin", "config.json", "tokenizer.json", "vocabulary.json")
            )
            backend = speech_backend
        else:
            paths = (f"{name}.gguf", "projector.gguf") if name == "vision" else (f"{name}.gguf",)
            backend = original.backend
        model = original.model_copy(update={"artifacts": tuple(map(_asset, paths)), "backend": backend})
        models.append(model)
        for profile in baseline.profiles:
            if profile.model_id != name:
                continue
            profile = profile.model_copy(update={"artifact_paths": paths, "runtime_id": f"fake-{backend}"})
            profiles.append(profile)
            roles = {limit.role for limit in profile.roles}
            if backend == "llama_cpp":
                execution = assembly._LlamaExecution(
                    backend=backend, embedding_prefixes=("doc:", "query:") if "embedding" in roles else None,
                    scan_dpi=173 if "image" in roles else None,
                    settings=LlamaProfileSettings(
                        model_path=paths[0], n_ctx=512, n_batch=256, n_ubatch=256, flash_attn=False,
                        embedding=bool(roles & {"embedding", "reranker"}), pooling_type=None,
                        chat_format="chatml", projector_path=paths[1] if "image" in roles else None,
                        chat_handler="Llava15ChatHandler" if "image" in roles else None, min_free_vram_bytes=20,
                    ),
                )
            elif backend == "pywhispercpp":
                execution = assembly._WhisperCppExecution(backend=backend, model_path=paths[0])
            else:
                execution = assembly._FasterWhisperExecution(backend=backend, compute_type="float16")
            if name != "aud-alt":  # A candidate without release execution settings.
                executables.append(assembly._ExecutableProfile(
                    profile_id=profile.id, runtime_id=profile.runtime_id, execution=execution,
                ))
    catalog = Catalog(models=tuple(models), profiles=tuple(profiles), benchmarks=benchmarks, policy=baseline.policy)
    builds = tuple(_build(f"fake-{backend}", backend) for backend in ("llama_cpp", speech_backend))
    release = _evidence(catalog, tuple(executables), builds)
    monkeypatch.setattr(assembly, "load_catalog", lambda: catalog)
    monkeypatch.setattr(assembly, "probe_hardware", _hardware)
    monkeypatch.setattr(assembly, "_RELEASES", (release,))
    return catalog, release


def _never(*args, **kwargs):
    pytest.fail("unexpected model load, transfer, or setup")


def test_unconfigured_catalog_fails_closed_without_ranked_proof(tmp_path, monkeypatch):
    empty = Catalog(models=(), profiles=(), benchmarks=(), policy=assembly.load_catalog().policy)
    monkeypatch.setattr(assembly, "load_catalog", lambda: empty)
    monkeypatch.setattr(assembly, "probe_hardware", _hardware)
    monkeypatch.setattr(assembly, "resolve_model_store", _never)
    monkeypatch.setattr(assembly, "download_models", _never)
    for run in (assembly.default_components, assembly.plan_setup):
        with pytest.raises(ModelRuntimeError, match="no_evidence"):
            run(tmp_path)
    assert not (tmp_path / "models").exists()


@pytest.mark.parametrize("change", ["no-release", "benchmark", "settings", "build", "profile"])
def test_complete_ranking_does_not_override_release_binding(change, tmp_path, monkeypatch):
    catalog, release = _fixture(monkeypatch)
    if change == "no-release":
        monkeypatch.setattr(assembly, "_RELEASES", ())
    elif change == "benchmark":
        row = catalog.benchmarks[0].model_copy(update={"elapsed_ms": 999})
        catalog = catalog.model_copy(update={"benchmarks": (row, *catalog.benchmarks[1:])})
    elif change == "settings":
        execute = release.executables[0]
        settings = execute.execution.settings.model_copy(update={"n_ctx": 2048})
        execute = execute.model_copy(update={"execution": execute.execution.model_copy(update={"settings": settings})})
        monkeypatch.setattr(assembly, "_RELEASES", (release.model_copy(update={
            "executables": (execute, *release.executables[1:]),
        }),))
    elif change == "profile":
        profile = catalog.profiles[0].model_copy(update={"min_system_ram_bytes": 123})
        catalog = catalog.model_copy(update={"profiles": (profile, *catalog.profiles[1:])})
    else:
        build = release.builds[0]
        dep = build.distributions[0].model_copy(update={"version": "changed"})
        monkeypatch.setattr(assembly, "_RELEASES", (release.model_copy(update={
            "builds": (build.model_copy(update={"distributions": (dep,)}), *release.builds[1:]),
        }),))
    assert select_models(catalog, _hardware()).selection is not None
    monkeypatch.setattr(assembly, "load_catalog", lambda: catalog)
    monkeypatch.setattr(assembly, "resolve_model_store", _never)
    with pytest.raises(ModelRuntimeError, match="No accepted release evidence"):
        assembly.plan_setup(tmp_path)


def test_never_falls_back_to_lower_ranked_configured_profile(tmp_path, monkeypatch):
    catalog, release = _fixture(monkeypatch)
    better = _solo("audio", "aud-alt", 0.05)
    catalog = catalog.model_copy(update={"benchmarks": (*catalog.benchmarks, better)})
    monkeypatch.setattr(assembly, "load_catalog", lambda: catalog)
    monkeypatch.setattr(assembly, "_RELEASES", (_evidence(catalog, release.executables, release.builds),))
    with pytest.raises(ModelRuntimeError, match="no accepted executable settings/build for 'aud-alt'"):
        assembly.plan_setup(tmp_path)


def test_ranked_d77_on_fails_closed_without_qualified_callback(tmp_path, monkeypatch):
    catalog, _ = _fixture(monkeypatch, support_on=True)
    assert select_models(catalog, _hardware()).selection.ask.support_check
    monkeypatch.setattr(assembly, "resolve_model_store", _never)
    with pytest.raises(ModelRuntimeError, match="check-on group lacks a qualified support callback"):
        assembly.default_components(tmp_path)


def test_explicit_exact_consent_and_full_manifest_verification(tmp_path, monkeypatch):
    _fixture(monkeypatch)
    plan = assembly.plan_setup(tmp_path)
    assert not plan.store.root.exists()
    assert tuple(item.path for item in plan.files) == (
        "audio.bin", "embed.gguf", "projector.gguf", "rerank.gguf", "text.gguf", "vision.gguf",
    )
    assert plan.total_bytes == sum(item.size_bytes for item in plan.files)
    monkeypatch.setattr(assembly, "download_models", _never)
    with pytest.raises(ModelSetupError, match="requires approval"):
        assembly.complete_setup(tmp_path, plan)
    wrong = plan.model_copy(update={"purpose": "another plan"})
    with pytest.raises(ModelSetupError, match="requires approval"):
        assembly.complete_setup(tmp_path, plan, DownloadConsent(plan=wrong, approved=True))
    with pytest.raises(ModelSetupError, match="audio.bin"):
        assembly.default_components(tmp_path)
    first = plan.files[0]
    _install(plan.store.root, first)
    with pytest.raises(ModelSetupError, match="plan changed"):
        assembly.complete_setup(tmp_path, plan, DownloadConsent(plan=plan, approved=True))
    remaining = assembly.plan_setup(tmp_path)
    assert remaining.files == plan.files[1:]
    consent = DownloadConsent(plan=remaining, approved=True)

    def fake_download(request, approval):
        assert request == remaining and approval == consent
        for artifact in request.files:
            _install(request.store.root, artifact)
        return ()  # Assembly must verify the full manifest itself, not trust this result.

    monkeypatch.setattr(assembly, "download_models", fake_download)
    verified = assembly.complete_setup(tmp_path, remaining, consent)
    assert tuple(item.artifact for item in verified) == plan.files
    assert assembly.complete_setup(tmp_path, assembly.plan_setup(tmp_path)) == verified


def test_override_is_read_only_and_approval_free_when_verified(tmp_path, monkeypatch):
    _fixture(monkeypatch)
    plan = assembly.plan_setup(tmp_path)
    override = tmp_path / "offline"
    override.mkdir()
    monkeypatch.setenv("ARCHIVIST_MODELS_DIR", str(override))
    monkeypatch.setattr(assembly, "download_models", _never)
    with pytest.raises(ModelSetupError, match="audio.bin"):
        assembly.plan_setup(tmp_path)
    assert not (tmp_path / "models").exists()
    assert list(override.iterdir()) == []
    for artifact in plan.files:
        _install(override, artifact)
    assert not assembly.plan_setup(tmp_path).files
    monkeypatch.setattr(assembly, "plan_downloads", _never)
    components = assembly.default_components(tmp_path)
    assert components.scan_dpi == 173
    assert components.index_cache_dir == tmp_path.resolve() / "cache" / "torch"
    assert components.models.model_id("speech") == "aud"
    assert components.models.model_id("vision") == "img"
    components.models.close()
    (override / "audio.bin").write_bytes(b"bad bytes")
    with pytest.raises(ModelSetupError, match="audio.bin"):
        assembly.default_components(tmp_path)
    assert not (tmp_path / "models").exists()


@pytest.mark.parametrize("backend", ["pywhispercpp", "faster_whisper"])
def test_backend_dispatch_pins_files_and_closes_before_transition(backend, tmp_path, monkeypatch):
    _fixture(monkeypatch, speech_backend=backend)
    plan = assembly.plan_setup(tmp_path)
    for artifact in plan.files:
        _install(plan.store.root, artifact)
    monkeypatch.setattr(assembly, "_cuda_index", lambda gpu_uuid: 3 if gpu_uuid == "gpu" else _never())
    monkeypatch.setattr(assembly, "_verify_build", lambda _build: None)
    events = []

    def fake_speech():
        events.append(("load", backend))
        return SimpleNamespace(
            model_id="aud", transcribe=lambda pcm: pcm,
            close=lambda: events.append(("close", backend)),
        )

    def fake_cpp(path, *, model_id, device_index):
        assert model_id == "aud" and device_index == 3
        assert str(path).startswith("/proc/self/fd/") and path.read_bytes() == b"audio.bin"
        return fake_speech()

    def fake_ct2(path, *, model_id, device_index, compute_type, files):
        assert model_id == "aud" and device_index == 3 and compute_type == "float16"
        assert str(path) == "ct2"
        assert set(files) == {"config.json", "tokenizer.json", "vocabulary.json", "model.bin"}
        for name, file in files.items():
            assert str(file).startswith("/proc/self/fd/") and file.read_bytes() == f"ct2/{name}".encode()
        return fake_speech()

    class FakeLlamaBackend:
        def __init__(self, runtime_id, settings):
            assert runtime_id == "fake-llama_cpp" and settings["ext"].model_path == "text.gguf"

        def load(self, profile: Profile, files, gpu_uuid):
            assert gpu_uuid == "gpu" and tuple(file.artifact.path for file in files) == profile.artifact_paths
            events.append(("load", profile.id))
            return SimpleNamespace(
                profile_id=profile.id, roles=tuple(item.role for item in profile.roles),
                llama=SimpleNamespace(n_ctx=lambda: 512, chat_handler=None, chat_format="chatml"),
                close=lambda: events.append(("close", profile.id)),
            )

    monkeypatch.setattr(audio, "open_pywhispercpp", fake_cpp if backend == "pywhispercpp" else _never)
    monkeypatch.setattr(audio, "open_faster_whisper", fake_ct2 if backend == "faster_whisper" else _never)
    monkeypatch.setattr(assembly, "LlamaCppBackend", FakeLlamaBackend)
    models = assembly.default_components(tmp_path).models
    assert not events
    with models.speech() as speech:
        assert speech.transcribe("payload") == "payload"
    with models.speech():
        assert events == [("load", backend)]
    with models.extraction():
        assert events == [("load", backend), ("close", backend), ("load", "ext")]
    monkeypatch.setattr(assembly, "probe_hardware", lambda: _hardware(_gpu(free=CAP - 1)))
    with pytest.raises(ModelRuntimeError, match="measured .* bytes of VRAM for ask"):
        with models.ask():
            pytest.fail("group lacks its measured aggregate headroom")
    assert events[-1] == ("close", "ext")
    models.close()
    assert events == [("load", backend), ("close", backend), ("load", "ext"), ("close", "ext")]


def test_speech_artifact_is_reverified_at_load_after_readiness(tmp_path, monkeypatch):
    _fixture(monkeypatch)
    plan = assembly.plan_setup(tmp_path)
    for artifact in plan.files:
        _install(plan.store.root, artifact)
    monkeypatch.setattr(assembly, "_verify_build", lambda _build: None)
    monkeypatch.setattr(assembly, "_cuda_index", _never)
    monkeypatch.setattr(audio, "open_pywhispercpp", _never)
    models = assembly.default_components(tmp_path).models
    (plan.store.root / "audio.bin").write_bytes(b"other.bin")
    with pytest.raises(ModelRuntimeError, match=r"audio\.bin.+failed verification"):
        with models.speech():
            pytest.fail("handed changed bytes to the speech backend")
    models.close()


def test_build_file_digest_and_version_are_rechecked_before_any_load(tmp_path, monkeypatch):
    _fixture(monkeypatch)
    plan = assembly.plan_setup(tmp_path)
    for artifact in plan.files:
        _install(plan.store.root, artifact)
    build_dir = tmp_path / "fake-install"
    build_dir.mkdir()
    native = build_dir / "fake.so"
    native.write_bytes(b"fake.so")
    installed = SimpleNamespace(version="wrong", files=(Path("fake.so"),), locate_file=lambda path: build_dir / path)
    monkeypatch.setattr(assembly, "distribution", lambda _: installed)
    monkeypatch.setattr(audio, "open_pywhispercpp", _never)
    models = assembly.default_components(tmp_path).models
    with pytest.raises(ModelRuntimeError, match="expected pywhispercpp fake-version, found wrong"):
        with models.speech():
            pytest.fail("loaded the wrong runtime version")
    installed.version = "fake-version"
    native.write_bytes(b"corrupt")
    with pytest.raises(ModelRuntimeError, match="does not match its accepted SHA-256"):
        with models.speech():
            pytest.fail("loaded different native build bytes")
    models.close()

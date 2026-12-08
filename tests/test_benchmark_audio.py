"""Benchmark policy and runner tests; no real CUDA or model assets."""

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from scripts import benchmark_audio as bench


@pytest.fixture
def manifest() -> bench.Manifest:
    provenance = bench.Provenance(
        librivox_url="https://example.invalid/librivox", recording_id="test-project",
        track_url="https://example.invalid/track", track_id="test-track", reader="Double",
        start_seconds=1.0, end_seconds=2.0, text_url="https://example.invalid/text",
        text_edition="test edition", text_span="test span",
    )
    return bench.Manifest(
        fixtures=(
            bench.Fixture(id="a", book="alice", reference_text="One!",
                          audio_path="a.wav", provenance=provenance),
            bench.Fixture(id="b", book="fairnilee", reference_text="one two three four five",
                          audio_path="b.wav", provenance=provenance),
        ),
        candidates=(
            bench.Candidate(id="fw", backend="faster-whisper", checkpoint_path="fw-dir",
                            model_id="test-fw", source_url="https://example.invalid/fw",
                            revision="fw-test"),
            bench.Candidate(id="cpp", backend="pywhispercpp", checkpoint_path="cpp-file",
                            model_id="test-cpp", source_url="https://example.invalid/cpp",
                            revision="cpp-test"),
        ),
    )


def test_score_normalization_and_empty_hypothesis():
    assert bench.normalize_words("  Ａlice’s\tStraẞe—É\u0301  ") == [
        "alice", "s", "strasse", "é\u0301",
    ]
    assert bench.score_words("ONE, two three four", "one tree four extra").edits == 3
    assert bench.score_words("One-two Three!", "").wer == 1.0
    assert bench.score_words("one", "one two three").wer == 2.0
    with pytest.raises(ValueError, match="reference word"):
        bench.score_words("\t!!!", "x")


def fake_measurement(
    candidate: str, edits: tuple[int, int], seconds: float, *,
    load: int = 10, warm_sm: int = 1, run_sm: int = 1,
) -> bench.Measurement:
    return bench.Measurement(
        candidate_id=candidate,
        spans=(
            bench.SpanScore(fixture_id="a", book="alice", language="en", seconds=seconds,
                            words=bench.WordScore(edits=edits[0], reference_words=1)),
            bench.SpanScore(fixture_id="b", book="fairnilee", language="en", seconds=seconds,
                            words=bench.WordScore(edits=edits[1], reference_words=5)),
        ),
        gpu=bench.GpuMeasurement(
            load=bench.MemoryPeak(process_bytes=load, device_bytes=load + 20, samples=3),
            warm=bench.MemoryPeak(process_bytes=8, device_bytes=28, samples=3),
            run=bench.MemoryPeak(process_bytes=9, device_bytes=29, samples=3),
            warm_sm_percent=warm_sm, run_sm_percent=run_sm,
        ),
        runtime=bench.Runtime(gpu_name="double", gpu_uuid="GPU-double", driver_version="test",
                              python_version="3.12", package_versions={}),
    )


def outcome(measurement: bench.Measurement) -> bench.Outcome:
    return bench.Outcome(candidate_id=measurement.candidate_id, measurement=measurement)


def test_pool_then_rank_accuracy_before_speed(manifest):
    slower = fake_measurement("fw", (1, 0), 5.0)
    faster = fake_measurement("cpp", (0, 2), 1.0)
    assert slower.by_book["alice"].wer == 1.0
    assert slower.by_book["fairnilee"].wer == 0.0
    assert slower.pooled.wer == 1 / 6  # Not the mean of two book ratios.
    assert bench.select_winner(manifest, [outcome(slower), outcome(faster)])[0] == "fw"
    same_wer = fake_measurement("cpp", (0, 1), 1.0)
    assert bench.select_winner(manifest, [outcome(slower), outcome(same_wer)])[0] == "cpp"
    same_wer_and_time = fake_measurement("cpp", (0, 1), 5.0)
    assert bench.select_winner(manifest, [outcome(slower), outcome(same_wer_and_time)])[0] is None


def test_budget_counts_load_and_is_inclusive(manifest):
    assert bench.VRAM_BUDGET_BYTES == 4_000_000_000
    at_budget = fake_measurement("fw", (0, 0), 2.0, load=4_000_000_000)
    too_big = fake_measurement("fw", (0, 0), 2.0, load=4_000_000_001)
    smaller = fake_measurement("cpp", (1, 0), 1.0)
    assert at_budget.fits and not too_big.fits
    assert bench.select_winner(manifest, [outcome(at_budget), outcome(smaller)])[0] == "fw"
    assert bench.select_winner(manifest, [outcome(too_big), outcome(smaller)])[0] == "cpp"


def test_no_winner_when_data_missing_cpu_or_incomparable(manifest):
    good = outcome(fake_measurement("fw", (0, 0), 1.0))
    cpu = outcome(fake_measurement("cpp", (0, 0), 1.0, warm_sm=0, run_sm=0))
    cpp = fake_measurement("cpp", (0, 0), 1.0)
    partial = outcome(cpp.model_copy(update={"spans": cpp.spans[:1]}))
    different_device = outcome(cpp.model_copy(update={
        "runtime": cpp.runtime.model_copy(update={"gpu_uuid": "GPU-other"}),
    }))
    error = bench.Outcome(candidate_id="cpp", error="CUDA runtime unavailable")
    for bad in (cpu, partial, error, different_device, good):
        assert bench.select_winner(manifest, [good, bad])[0] is None, bad
    assert bench.select_winner(manifest, [good])[0] is None


def test_manifest_validation(manifest):
    raw = manifest.model_dump(mode="json")
    raw["fixtures"][0]["provenance"]["start_seconds"] = 2.0
    with pytest.raises(ValueError, match="end_seconds must be greater"):
        bench.Manifest.model_validate_json(json.dumps(raw))
    raw = manifest.model_dump(mode="json")
    raw["fixtures"][0]["reference_text"] = "!!!"
    with pytest.raises(ValueError, match="no reference words"):
        bench.Manifest.model_validate_json(json.dumps(raw))
    raw = manifest.model_dump(mode="json")
    raw["candidates"].pop()
    with pytest.raises(ValueError, match="both D63 backends"):
        bench.Manifest.model_validate_json(json.dumps(raw))


class NotFound(Exception):
    pass


def test_nvml_filters_pid_and_activity_window():
    nvml = SimpleNamespace(
        nvmlDeviceGetComputeRunningProcesses=lambda device: [
            SimpleNamespace(pid=20, usedGpuMemory=9000),
            SimpleNamespace(pid=10, usedGpuMemory=1000),
        ],
        nvmlDeviceGetMemoryInfo=lambda device: SimpleNamespace(used=11_000),
        nvmlDeviceGetProcessUtilization=lambda device, since: [
            SimpleNamespace(pid=20, timeStamp=250, smUtil=90),
            SimpleNamespace(pid=10, timeStamp=130, smUtil=80),
            SimpleNamespace(pid=10, timeStamp=280, smUtil=50),
            SimpleNamespace(pid=10, timeStamp=350, smUtil=100),
            SimpleNamespace(pid=10, timeStamp=290, smUtil=2**32 - 1),
        ],
        NVMLError_NotFound=NotFound,
    )
    assert bench.process_memory(nvml, "device", 10) == (1000, 11_000)
    assert bench.process_memory(nvml, "device", 123) == (0, 11_000)
    assert bench.process_sm_percent(nvml, "device", 10, 200, 300) == 50
    assert bench.process_sm_percent(nvml, "device", 10, 100, 120) == 0
    nvml.nvmlDeviceGetComputeRunningProcesses = lambda device: [
        SimpleNamespace(pid=10, usedGpuMemory=None),
    ]
    with pytest.raises(RuntimeError, match="VRAM telemetry unavailable"):
        bench.process_memory(nvml, "device", 10)


def test_sampler_tracks_load_transient_and_phase_peaks(monkeypatch):
    samples = iter([1, 80, 5, 6, 7, 40, 8, 9, 4])
    commands = iter([None, "warm", None, "run", None, "peaks", "stop"])
    responses = []

    class Pipe:
        def poll(self, timeout):
            self.command = next(commands)
            return self.command is not None

        def recv(self):
            return self.command

        def send(self, result):
            responses.append(result)

        def close(self):
            pass

    fake_nvml = SimpleNamespace(
        nvmlInit=lambda: None, nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByUUID=lambda uuid: uuid,
    )

    def read(nvml, device, pid):
        assert (nvml, device, pid) == (fake_nvml, "GPU-target", 10)
        process = next(samples)
        return process, process + 20

    monkeypatch.setitem(sys.modules, "pynvml", fake_nvml)
    monkeypatch.setattr(bench, "process_memory", read)
    bench._sample_memory(Pipe(), "GPU-target", 10)
    assert responses[:3] == [(None, None)] * 3  # ready, warm phase, run phase
    assert {phase: peak.process_bytes for phase, peak in responses[3][1].items()} == {
        "load": 80, "warm": 40, "run": 9,
    }


def test_spawned_sampler_transports_peaks_with_nvml_double(tmp_path, monkeypatch):
    (tmp_path / "pynvml.py").write_text(
        "from types import SimpleNamespace\n"
        "def nvmlInit(): pass\n"
        "def nvmlShutdown(): pass\n"
        "def nvmlDeviceGetHandleByUUID(uuid): return uuid\n"
        "def nvmlDeviceGetComputeRunningProcesses(device):\n"
        "    return [SimpleNamespace(pid=10, usedGpuMemory=42)]\n"
        "def nvmlDeviceGetMemoryInfo(device): return SimpleNamespace(used=99)\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    with bench.MemorySampler("GPU-fake", 10) as sampler:
        sampler.phase("warm")
        sampler.phase("run")
        peaks = sampler.peaks()
    assert set(peaks) == {"load", "warm", "run"}
    assert all(peak.process_bytes == 42 and peak.device_bytes == 99 for peak in peaks.values())


def test_measure_uses_local_converter_twice_on_warm_clip(tmp_path, monkeypatch, manifest):
    (tmp_path / "fw-dir").mkdir()
    (tmp_path / "a.wav").touch()
    (tmp_path / "b.wav").touch()
    events = []
    model = object()
    converter = ModuleType("archivist.convert.audio")

    def open_fw(path, *, model_id, compute_type):
        assert path == tmp_path / "fw-dir"
        assert (model_id, compute_type) == ("test-fw", "float16")
        events.append("load")
        return model

    def convert(path, loaded):
        assert loaded is model
        events.append(path.name)
        content = "[00:00:00] One\n" if path.name == "a.wav" else "[00:00:13] One two\n"
        return SimpleNamespace(body=content, language="en")

    converter.open_faster_whisper = open_fw
    converter.open_pywhispercpp = object()
    converter.convert_audio = convert
    monkeypatch.setitem(sys.modules, "archivist.convert.audio", converter)
    fake_nvml = SimpleNamespace(
        nvmlInit=lambda: None, nvmlShutdown=lambda: events.append("shutdown"),
        nvmlDeviceGetHandleByIndex=lambda index: index,
        nvmlDeviceGetUUID=lambda device: f"GPU-{device}",
        nvmlDeviceGetName=lambda device: "test", nvmlSystemGetDriverVersion=lambda: "driver",
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake_nvml)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "will be replaced by worker")
    monkeypatch.setattr(bench, "SM_DRAIN_SECONDS", 0)
    monkeypatch.setattr(bench.importlib.metadata, "version", lambda package: "test")
    monkeypatch.setattr(bench, "process_sm_percent", lambda *args: 10)

    class Monitor:
        def __init__(self, uuid, pid):
            assert uuid == "GPU-3" and pid == bench.os.getpid()

        def __enter__(self):
            events.append("sampling")
            return self

        def __exit__(self, *args):
            pass

        def phase(self, phase):
            events.append(phase)

        def peaks(self):
            peak = bench.MemoryPeak(process_bytes=500, device_bytes=700, samples=4)
            return dict(load=peak, warm=peak, run=peak)

    monkeypatch.setattr(bench, "MemorySampler", Monitor)
    result = bench.measure(manifest, tmp_path, manifest.candidates[0], 3)
    assert bench.os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-3"
    assert events == ["sampling", "load", "warm", "a.wav", "run", "a.wav", "b.wav", "shutdown"]
    assert result.gpu.cuda_verified
    assert result.pooled == bench.WordScore(edits=3, reference_words=6)


def test_cli_uses_one_worker_per_candidate_and_round_trips(tmp_path, monkeypatch, manifest, capsys):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(), encoding="utf-8")
    launched = []

    def start_worker(command, *, stdout, env, cwd, start_new_session):
        assert command[0:2] == [sys.executable, "-B"]
        assert Path(command[3]) == manifest_path
        assert command[4:8] in (["--gpu-index", "2", "--worker-id", "fw"],
                                ["--gpu-index", "2", "--worker-id", "cpp"])
        candidate_id = command[7]
        launched.append(candidate_id)
        assert start_new_session and Path(cwd).is_relative_to(bench.SCRATCH)
        assert env["TMPDIR"] == env["HOME"] == cwd
        assert Path(env["HF_HUB_CACHE"]).is_relative_to(cwd)
        assert env["HF_HUB_OFFLINE"] == env["CUDA_CACHE_DISABLE"] == "1"
        score = outcome(fake_measurement(candidate_id, (0, int(candidate_id == "cpp")), 1.0))
        Path(command[9]).write_text(score.model_dump_json(round_trip=True), encoding="utf-8")

        def wait(*, timeout):
            assert timeout == bench.WORKER_TIMEOUT_SECONDS
            return 0

        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(bench.subprocess, "Popen", start_worker)
    assert bench.main([str(manifest_path), "--gpu-index", "2"]) == 0
    assert launched == ["fw", "cpp"]
    payload = json.loads(capsys.readouterr().out)
    assert payload["winner"] == "fw"
    assert payload["budget_bytes"] == 4_000_000_000
    assert payload["results"][1]["measurement"]["pooled"]["wer"] == 1 / 6


def test_worker_timeout_kills_group_and_bounds_cleanup(tmp_path, monkeypatch, manifest):
    waits = []
    killed = []

    def wait(*, timeout):
        waits.append(timeout)
        if len(waits) == 1:
            raise bench.subprocess.TimeoutExpired("worker", timeout)
        return -bench.signal.SIGKILL

    monkeypatch.setattr(
        bench.subprocess, "Popen", lambda *args, **kwargs: SimpleNamespace(pid=123, wait=wait),
    )
    monkeypatch.setattr(bench.os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    outcome = bench.run_worker(tmp_path / "manifest.json", manifest.candidates[0], 0)
    assert waits == [bench.WORKER_TIMEOUT_SECONDS, bench.CLEANUP_TIMEOUT_SECONDS]
    assert killed == [(123, bench.signal.SIGKILL)]
    assert outcome.measurement is None and "timed out" in outcome.error


def test_real_cli_workers_stop_before_cuda_when_checkpoints_missing(tmp_path, manifest):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(), encoding="utf-8")
    process = bench.subprocess.run(
        [sys.executable, "-B", str(Path(bench.__file__).resolve()), str(manifest_path)],
        capture_output=True, text=True, timeout=10, check=False,
    )
    assert process.returncode == 1, process.stderr
    payload = json.loads(process.stdout)
    assert payload["winner"] is None
    assert all(
        result["measurement"] is None and "missing local" in result["error"]
        for result in payload["results"]
    )

#!/usr/bin/env python3
"""Compare local CUDA speech checkpoints; see docs/research/bench-audio.md."""

from __future__ import annotations

import argparse
import importlib.metadata
import multiprocessing
import os
import signal
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections.abc import Sequence
from fractions import Fraction
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT / "tests" / "tmp"
VRAM_BUDGET_BYTES = 4_000_000_000
WORKER_TIMEOUT_SECONDS = 30 * 60
CLEANUP_TIMEOUT_SECONDS = 5
SAMPLE_SECONDS = 0.02
# Drain coarse NVML SM samples outside the timed work. Also separates phases.
SM_DRAIN_SECONDS = 2.0
Backend = Literal["faster-whisper", "pywhispercpp"]
Book = Literal["alice", "fairnilee"]
Phase = Literal["load", "warm", "run"]
Text = Annotated[str, Field(min_length=1, pattern=r"\S")]
Count = Annotated[int, Field(ge=0)]
Duration = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Record(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")


class Provenance(Record):
    librivox_url: Text
    recording_id: Text
    track_url: Text
    track_id: Text
    reader: Text
    start_seconds: Duration
    end_seconds: Duration
    text_url: Text
    text_edition: Text
    text_span: Text

    @model_validator(mode="after")
    def validate_bounds(self) -> Provenance:
        if self.end_seconds <= self.start_seconds:
            raise ValueError("end_seconds must be greater than start_seconds")
        return self


class Fixture(Record):
    id: Text
    book: Book
    audio_path: Text
    reference_text: Text
    provenance: Provenance


class Candidate(Record):
    id: Text
    backend: Backend
    checkpoint_path: Text
    model_id: Text
    source_url: Text
    revision: Text
    compute_type: Text | None = None

    @model_validator(mode="after")
    def validate_compute_type(self) -> Candidate:
        if self.backend == "pywhispercpp" and self.compute_type is not None:
            raise ValueError("compute_type applies only to faster-whisper")
        return self


class Manifest(Record):
    fixtures: tuple[Fixture, ...]
    candidates: tuple[Candidate, ...]

    @model_validator(mode="after")
    def validate_matrix(self) -> Manifest:
        if {f.book for f in self.fixtures} != {"alice", "fairnilee"}:
            raise ValueError("include at least one span from each D85 book")
        if {c.backend for c in self.candidates} != {"faster-whisper", "pywhispercpp"}:
            raise ValueError("include candidates for both D63 backends")
        for entries in (self.fixtures, self.candidates):
            if len({entry.id for entry in entries}) != len(entries):
                raise ValueError("fixture IDs and candidate IDs must each be unique")
        for fixture in self.fixtures:
            if not normalize_words(fixture.reference_text):
                raise ValueError(f"fixture {fixture.id!r} has no reference words")
        return self


class WordScore(Record):
    edits: Count
    reference_words: Annotated[int, Field(gt=0)]

    @computed_field
    @property
    def wer(self) -> float:
        return self.edits / self.reference_words


class SpanScore(Record):
    fixture_id: Text
    book: Book
    language: Text
    seconds: Duration
    words: WordScore


class MemoryPeak(Record):
    process_bytes: Count
    device_bytes: Count
    samples: Annotated[int, Field(gt=0)]


class GpuMeasurement(Record):
    load: MemoryPeak
    warm: MemoryPeak
    run: MemoryPeak
    warm_sm_percent: Annotated[int, Field(ge=0, le=100)]
    run_sm_percent: Annotated[int, Field(ge=0, le=100)]

    @computed_field
    @property
    def peak_process_bytes(self) -> int:
        return max(self.load.process_bytes, self.warm.process_bytes, self.run.process_bytes)

    @computed_field
    @property
    def cuda_verified(self) -> bool:
        return all(
            (self.warm_sm_percent, self.run_sm_percent,
             self.warm.process_bytes, self.run.process_bytes)
        )


class Runtime(Record):
    gpu_name: Text
    gpu_uuid: Text
    driver_version: Text
    python_version: Text
    package_versions: dict[str, str]


class Measurement(Record):
    candidate_id: Text
    runtime: Runtime
    gpu: GpuMeasurement
    spans: Annotated[tuple[SpanScore, ...], Field(min_length=1)]

    @computed_field
    @property
    def pooled(self) -> WordScore:
        return pool(self.spans)

    @computed_field
    @property
    def by_book(self) -> dict[Book, WordScore]:
        return {
            book: pool([span for span in self.spans if span.book == book])
            for book in dict.fromkeys(span.book for span in self.spans)
        }

    @computed_field
    @property
    def seconds(self) -> float:
        return sum(span.seconds for span in self.spans)

    @computed_field
    @property
    def fits(self) -> bool:
        return self.gpu.cuda_verified and self.gpu.peak_process_bytes <= VRAM_BUDGET_BYTES


class Outcome(Record):
    candidate_id: Text
    measurement: Measurement | None = None
    error: Text | None = None


class Report(Record):
    manifest: Manifest
    gpu_index: Count
    budget_bytes: Count = VRAM_BUDGET_BYTES
    results: tuple[Outcome, ...]
    winner: Text | None
    reason: Text


def normalize_words(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKC", text).casefold()
    return "".join(
        " " if unicodedata.category(char).startswith("P") else char for char in folded
    ).split()


def score_words(reference: str, hypothesis: str) -> WordScore:
    from jiwer import process_words

    expected = normalize_words(reference)
    actual = normalize_words(hypothesis)
    if not expected:
        raise ValueError("WER requires at least one normalized reference word")
    # An empty transcript is a valid result. Avoid differences in library handling.
    if not actual:
        return WordScore(edits=len(expected), reference_words=len(expected))
    words = process_words(" ".join(expected), " ".join(actual))
    return WordScore(
        edits=words.substitutions + words.deletions + words.insertions,
        reference_words=len(expected),
    )


def pool(spans: Sequence[SpanScore]) -> WordScore:
    return WordScore(
        edits=sum(span.words.edits for span in spans),
        reference_words=sum(span.words.reference_words for span in spans),
    )


def select_winner(
    manifest: Manifest, outcomes: Sequence[Outcome]
) -> tuple[str | None, str]:
    """Verify the full comparable matrix before considering any configuration."""
    by_id = {outcome.candidate_id: outcome for outcome in outcomes}
    if len(by_id) != len(outcomes) or set(by_id) != {c.id for c in manifest.candidates}:
        return None, "incomplete candidate matrix"
    expected = [
        (fixture.id, fixture.book, len(normalize_words(fixture.reference_text)))
        for fixture in manifest.fixtures
    ]
    eligible = []
    devices = set()
    for outcome in outcomes:
        measurement = outcome.measurement
        if (
            outcome.error is not None
            or measurement is None
            or measurement.candidate_id != outcome.candidate_id
            or not measurement.gpu.cuda_verified
            or [(s.fixture_id, s.book, s.words.reference_words) for s in measurement.spans]
            != expected
        ):
            return None, "incomplete CUDA measurements; no comparison"
        devices.add((measurement.runtime.gpu_uuid, measurement.runtime.driver_version))
        if measurement.fits:
            eligible.append(measurement)
    if len(devices) != 1:
        return None, "candidates did not use the same GPU and driver"
    ranked = sorted(
        (Fraction(m.pooled.edits, m.pooled.reference_words), m.seconds, m.candidate_id)
        for m in eligible
    )
    if not ranked:
        return None, "no CUDA configuration fits the 4 GB budget"
    if len(ranked) > 1 and ranked[0][:2] == ranked[1][:2]:
        return None, "exact tie in pooled WER and elapsed time"
    return ranked[0][2], "lowest pooled WER, then lowest elapsed time among CUDA fits"


def process_memory(nvml, device, pid: int) -> tuple[int, int]:
    process = 0
    for entry in nvml.nvmlDeviceGetComputeRunningProcesses(device):
        if entry.pid == pid:
            used = entry.usedGpuMemory
            if used is None or used == (2**64 - 1):
                raise RuntimeError("NVML process VRAM telemetry unavailable")
            process = max(process, used)
    return process, nvml.nvmlDeviceGetMemoryInfo(device).used


def _sample_memory(pipe: Connection, uuid: str, pid: int) -> None:
    """Run outside the backend process so native calls holding its GIL cannot stall polling."""
    try:
        import pynvml as nvml

        nvml.nvmlInit()
        try:
            device = nvml.nvmlDeviceGetHandleByUUID(uuid)
            peaks: dict[Phase, MemoryPeak] = {}

            def sample(phase: Phase) -> None:
                process, total = process_memory(nvml, device, pid)
                last = peaks.get(phase)
                peaks[phase] = MemoryPeak(
                    process_bytes=max(process, last.process_bytes if last else 0),
                    device_bytes=max(total, last.device_bytes if last else 0),
                    samples=(last.samples if last else 0) + 1,
                )

            phase: Phase = "load"
            sample(phase)  # Before the worker is allowed to import or load the backend.
            pipe.send((None, None))
            while True:
                if not pipe.poll(SAMPLE_SECONDS):
                    sample(phase)
                    continue
                command = pipe.recv()
                if command == "stop":
                    break
                sample(phase)
                if command == "peaks":
                    pipe.send((None, peaks))
                elif command in ("warm", "run"):
                    phase = command
                    sample(phase)
                    pipe.send((None, None))
                else:
                    raise ValueError(f"unknown sampler command: {command!r}")
        finally:
            nvml.nvmlShutdown()
    except (EOFError, BrokenPipeError):
        pass  # The candidate exited before telling us to stop.
    except Exception as exc:
        pipe.send((f"{type(exc).__name__}: {exc}", None))
    finally:
        pipe.close()


class MemorySampler:
    def __init__(self, uuid: str, pid: int) -> None:
        context = multiprocessing.get_context("spawn")
        self._pipe, self._remote = context.Pipe()
        self._process = context.Process(
            target=_sample_memory, args=(self._remote, uuid, pid)
        )

    def _receive(self) -> dict[Phase, MemoryPeak] | None:
        if not self._pipe.poll(10):
            raise RuntimeError("NVML memory sampler timed out")
        error, result = self._pipe.recv()
        if error is not None:
            raise RuntimeError(f"NVML memory sampling failed: {error}")
        return result

    def __enter__(self) -> MemorySampler:
        self._process.start()
        self._remote.close()
        try:
            self._receive()
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc_info: object) -> None:
        try:
            self._pipe.send("stop")
        except (BrokenPipeError, EOFError):
            pass
        finally:
            self._pipe.close()
            self._process.join(timeout=CLEANUP_TIMEOUT_SECONDS)
            if self._process.is_alive():
                self._process.kill()
                self._process.join(timeout=CLEANUP_TIMEOUT_SECONDS)
                if self._process.is_alive():
                    raise RuntimeError("NVML memory sampler did not exit after SIGKILL")
            self._process.close()

    def phase(self, phase: Literal["warm", "run"]) -> None:
        self._pipe.send(phase)
        self._receive()

    def peaks(self) -> dict[Phase, MemoryPeak]:
        self._pipe.send("peaks")
        result = self._receive()
        if result is None:
            raise RuntimeError("NVML memory sampler returned no peaks")
        return result


def process_sm_percent(nvml, device, pid: int, start_us: int, end_us: int) -> int:
    try:
        samples = nvml.nvmlDeviceGetProcessUtilization(device, start_us)
    except nvml.NVMLError_NotFound:
        return 0
    return max(
        (s.smUtil for s in samples if s.pid == pid and start_us < s.timeStamp <= end_us
         and 0 < s.smUtil <= 100),
        default=0,
    )


def _text(value: bytes | str) -> str:
    return value.decode() if isinstance(value, bytes) else value


def _hypothesis(body: str) -> str:
    # Converter guarantees one leading timestamp per nonblank transcript line.
    return " ".join(line.split(" ", 1)[1] for line in body.splitlines() if line)


def _now_us() -> int:
    return time.time_ns() // 1000


def measure(manifest: Manifest, base: Path, candidate: Candidate, gpu_index: int) -> Measurement:
    checkpoint = (base / candidate.checkpoint_path).resolve()
    valid = checkpoint.is_dir() if candidate.backend == "faster-whisper" else checkpoint.is_file()
    if not valid:
        raise ValueError(f"missing local {candidate.backend} checkpoint: {checkpoint}")
    fixture_paths = [(base / f.audio_path).resolve(strict=True) for f in manifest.fixtures]

    import pynvml as nvml

    nvml.nvmlInit()
    try:
        device = nvml.nvmlDeviceGetHandleByIndex(gpu_index)
        uuid = _text(nvml.nvmlDeviceGetUUID(device))
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid  # Set before backend imports in this worker.
        pid = os.getpid()
        start_us = _now_us()
        process_sm_percent(nvml, device, pid, start_us, start_us)  # Require SM telemetry support.
        with MemorySampler(uuid, pid) as monitor:
            from archivist.convert.audio import (
                convert_audio,
                open_faster_whisper,
                open_pywhispercpp,
            )

            if candidate.backend == "faster-whisper":
                model = open_faster_whisper(
                    checkpoint, model_id=candidate.model_id,
                    compute_type=candidate.compute_type or "float16",
                )
            else:
                model = open_pywhispercpp(checkpoint, model_id=candidate.model_id)
            time.sleep(SM_DRAIN_SECONDS)

            monitor.phase("warm")
            start_us = _now_us()
            convert_audio(fixture_paths[0], model)
            time.sleep(SM_DRAIN_SECONDS)
            warm_sm = process_sm_percent(nvml, device, pid, start_us, _now_us())
            if not warm_sm:
                raise RuntimeError("no worker CUDA activity observed in warm-up")

            monitor.phase("run")
            start_us = _now_us()
            timed = []
            for path in fixture_paths:
                start = time.perf_counter()
                converted = convert_audio(path, model)
                timed.append((converted, time.perf_counter() - start))
            time.sleep(SM_DRAIN_SECONDS)
            run_sm = process_sm_percent(nvml, device, pid, start_us, _now_us())
            peaks = monitor.peaks()
        gpu = GpuMeasurement(
            load=peaks["load"], warm=peaks["warm"], run=peaks["run"],
            warm_sm_percent=warm_sm, run_sm_percent=run_sm,
        )
        if not gpu.cuda_verified:
            raise RuntimeError("no worker CUDA activity or VRAM observed in warm/run")
        packages = ["av", "nvidia-ml-py", "jiwer", candidate.backend]
        if candidate.backend == "faster-whisper":
            packages.append("ctranslate2")
        runtime = Runtime(
            gpu_name=_text(nvml.nvmlDeviceGetName(device)), gpu_uuid=uuid,
            driver_version=_text(nvml.nvmlSystemGetDriverVersion()),
            python_version=sys.version.split()[0],
            package_versions={name: importlib.metadata.version(name) for name in packages},
        )
    finally:
        nvml.nvmlShutdown()

    spans = tuple(
        SpanScore(
            fixture_id=fixture.id, book=fixture.book, language=converted.language,
            seconds=seconds,
            words=score_words(fixture.reference_text, _hypothesis(converted.body)),
        )
        for fixture, (converted, seconds) in zip(manifest.fixtures, timed, strict=True)
    )
    return Measurement(candidate_id=candidate.id, runtime=runtime, gpu=gpu, spans=spans)


def stop_worker(worker: subprocess.Popen) -> None:
    # Kill the whole session's process group, including the NVML sampler.
    try:
        os.killpg(worker.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        worker.wait(timeout=CLEANUP_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired as exc:
        raise OSError("worker did not exit after SIGKILL; stopping comparison") from exc


def run_worker(manifest_path: Path, candidate: Candidate, gpu_index: int) -> Outcome:
    if not SCRATCH.resolve().is_relative_to(ROOT):
        raise ValueError("tests/tmp must resolve inside the repository")
    # Native bindings may log to stdout; keep it separate from the report channel.
    with tempfile.TemporaryDirectory(prefix="audio-bench-", dir=SCRATCH) as tmp:
        result = Path(tmp) / "result.json"
        env = os.environ | {
            "TMPDIR": tmp, "TMP": tmp, "TEMP": tmp, "HOME": tmp,
            "XDG_CACHE_HOME": str(Path(tmp) / "cache"),
            "XDG_CONFIG_HOME": str(Path(tmp) / "config"),
            "XDG_DATA_HOME": str(Path(tmp) / "data"),
            "HF_HOME": str(Path(tmp) / "hf"),
            "HF_HUB_CACHE": str(Path(tmp) / "hf" / "hub"),
            "HUGGINGFACE_HUB_CACHE": str(Path(tmp) / "hf" / "hub"),
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1", "CUDA_CACHE_DISABLE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        worker = subprocess.Popen(
            [sys.executable, "-B", str(Path(__file__).resolve()), str(manifest_path),
             "--gpu-index", str(gpu_index), "--worker-id", candidate.id,
             "--output", str(result)],
            stdout=sys.stderr, env=env, cwd=tmp, start_new_session=True,
        )
        try:
            returncode = worker.wait(timeout=WORKER_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            stop_worker(worker)
            return Outcome(
                candidate_id=candidate.id,
                error=f"worker timed out after {WORKER_TIMEOUT_SECONDS} seconds",
            )
        except BaseException:
            stop_worker(worker)
            raise
        if returncode or not result.is_file():
            return Outcome(
                candidate_id=candidate.id, error=f"worker exit: {returncode}; no usable result"
            )
        try:
            return Outcome.model_validate_json(result.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            return Outcome(candidate_id=candidate.id, error=f"invalid worker result: {exc}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON describing local fixtures and checkpoints")
    parser.add_argument("--gpu-index", type=int, default=0, help="physical NVML device index")
    parser.add_argument("--output", type=Path, help="JSON report in tests/tmp or docs (default: stdout)")
    parser.add_argument("--worker-id", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.gpu_index < 0:
        parser.error("--gpu-index must be nonnegative")
    output = args.output.resolve() if args.output is not None else None
    if output is not None and not any(output.is_relative_to(base) for base in (SCRATCH, ROOT / "docs")):
        parser.error("--output must be inside the repository's tests/tmp or docs")
    manifest_path = args.manifest.resolve()
    # Direct script invocation has scripts/, not the checkout root, on sys.path.
    sys.path.insert(0, str(ROOT))
    try:
        manifest = Manifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        if args.worker_id is not None:
            candidate = next((c for c in manifest.candidates if c.id == args.worker_id), None)
            if candidate is None or output is None:
                parser.error("worker requires an existing candidate ID and --output")
            try:
                measured = measure(manifest, manifest_path.parent, candidate, args.gpu_index)
                result = Outcome(candidate_id=candidate.id, measurement=measured)
            except Exception as exc:
                messages = [f"{type(exc).__name__}: {exc}"]
                if exc.__cause__ is not None:
                    messages.append(f"caused by {type(exc.__cause__).__name__}: {exc.__cause__}")
                result = Outcome(candidate_id=candidate.id, error="; ".join(messages))
            # Computed fields are derived again by the parent, not accepted as inputs.
            output.write_text(result.model_dump_json(round_trip=True), encoding="utf-8")
            return 0
        results = tuple(run_worker(manifest_path, c, args.gpu_index) for c in manifest.candidates)
        winner, reason = select_winner(manifest, results)
        report = Report(
            manifest=manifest, gpu_index=args.gpu_index, results=results,
            winner=winner, reason=reason,
        )
        payload = report.model_dump_json(indent=2) + "\n"
        if output is None:
            print(payload, end="")
        else:
            output.write_text(payload, encoding="utf-8")
        return int(winner is None)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())

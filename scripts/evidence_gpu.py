"""Isolate CUDA residents and sample across load, index warmup and every question.

Index: device, idle, guard (GPU checks), StudyBackend, residents, trial, ask, worker (child),
monitor, run (parent owns SQLite and telemetry).
"""
import ctypes
import multiprocessing
import os
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter_ns

from scripts import benchmark_gguf as bench
from scripts import evidence_records as records
from scripts.evidence_trace import run_draft
from scripts.evidence_pool import freeze, replay
from scripts.evidence_select import BinaryScorer, select


@contextmanager
def device():
    """In local NVML inventory. Yield unambiguous GPU or fail before starting a run."""
    import pynvml

    pynvml.nvmlInit()
    try:
        if pynvml.nvmlDeviceGetCount() != 1:
            raise RuntimeError("evidence study requires one visible NVML device")
        uuid = pynvml.nvmlDeviceGetUUID(pynvml.nvmlDeviceGetHandleByIndex(0))
        yield bench.Nvml(pynvml, bench.nvml_string(uuid))
    finally:
        pynvml.nvmlShutdown()


def idle(nvml):
    """In NVML device. Out sampler with stable baseline. Refuse concurrent compute before load."""
    samples = []
    for _ in range(5):
        samples.append(nvml.sample(None))
        time.sleep(bench.SAMPLE_SECONDS)
    sampler = bench.Sampler(nvml.sample, tuple(samples))
    guard(sampler)
    return sampler


def guard(sampler):
    """In cumulative telemetry. Abort on contention, measurement loss or observed budget breach."""
    if sampler.problems:
        raise RuntimeError(", ".join(sorted(sampler.problems)))
    peak = sampler.finish().attributable_observed_peak
    if peak is not None and peak > bench.VRAM_CAP:
        raise RuntimeError(f"observed GPU usage {peak} exceeds {bench.VRAM_CAP}")


class StudyBackend(bench.LlamaCppBackend):
    answer_handle = None

    def load(self, profile, files, gpu_uuid):
        """In manager load request. Out unchanged handle. Retain access only for resident answer scoring."""
        handle = super().load(profile, files, gpu_uuid)
        if "answer" in handle.roles:
            self.answer_handle = handle
        return handle


@contextmanager
def residents(group, uuid, files):
    """In verified GGUF group. Yield simultaneous ask models, closing all handles on exit."""
    from archivist._cuda import preload_cuda12

    preload_cuda12()
    import llama_cpp

    if not isinstance(getattr(llama_cpp.llama_cpp, "_lib", None), ctypes.CDLL):
        raise RuntimeError("native CUDA placement cannot be established")
    workload, candidates = group
    backend = StudyBackend(bench.RUNTIME_ID, {c.profile.id: c.settings for c in candidates})
    catalog = bench.Catalog(models=tuple(c.model for c in candidates),
                            profiles=tuple(c.profile for c in candidates), benchmarks=(),
                            policy=bench.load_catalog().policy)
    selection = bench.Selection(gpu_uuid=uuid, ingest=(), ask=workload)
    prefixes = {c.profile.id: (c.document_prefix, c.query_prefix) for c in candidates
                if c.profile.id == workload.embedding_profile_id}
    with bench.RuntimeManager(catalog, selection, backend, files) as manager:
        with bench.RuntimeModelSet(catalog, selection, manager, embedding_prefixes=prefixes).ask() as models:
            yield models, backend.answer_handle.llama


def trial(conn, key, question, index, models, sources, scorer, trace):
    """In pending job. Checkpoint retrieval before inference and replay across methods, passes and workers."""
    qid = key[-1]
    conn.send(("inputs", qid, None))
    frozen = conn.recv()
    trace["cached"] = frozen is not None
    if frozen is None:
        snapshot = freeze(question, index, models.ranker, sources)
        conn.send(("inputs", qid, snapshot))
        frozen = conn.recv()
    trace.update(frozen)
    found = replay(question, frozen, sources)
    if key[1] == "draft":
        run_draft(question, index, models, sources, trace, found=found)
    else:
        select(key, question, sources, frozen["pool"], models.answer, scorer, trace)


def ask(conn, models, jobs, sources, scratch, load_ns, llama):
    """In isolated inputs. Send one trace per job, waiting for durable acknowledgement before continuing."""
    for name, questions in jobs.items():
        path = scratch / name
        docs = [bench.IndexDocument(file=f, text=t, kind="note") for f, t in sources[name].items()]
        start = perf_counter_ns()
        with ExitStack() as opened:
            with bench.worker_phase(conn, "warmup"):
                bench.initialize_index_runtime(scratch / "torchinductor")
                bench.rebuild_index(path, models.embedding, docs, expected_marker=None)
                index = opened.enter_context(bench.open_index(path, models.embedding))
                scorer = BinaryScorer(llama)
                run_draft("Who booked Blue for Tuesday?", index, models, sources[name], {})
            warmup_ns = perf_counter_ns() - start
            for key, question in questions:
                trace = dict(load_ns=load_ns, warmup_ns=warmup_ns)
                with bench.worker_phase(conn, "run"):
                    start = perf_counter_ns()
                    try:
                        trial(conn, key, question, index, models, sources[name], scorer, trace)
                    except Exception as exc:
                        trace["error"] = repr(exc)
                    trace["elapsed_ns"] = perf_counter_ns() - start
                conn.send((key, trace))
                if conn.recv() != "saved":
                    raise RuntimeError("lost checkpoint acknowledgement")


def worker(conn, group, uuid, jobs, sources, scratch):
    """In child job. Restrict caches to scratch and disable downloads. Send setup errors to coordinator."""
    with conn:
        for variable in ("TMPDIR", "TMP", "TEMP", "HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME",
                         "XDG_DATA_HOME", "XDG_STATE_HOME", "HF_HOME", "HF_HUB_CACHE", "TORCH_HOME",
                         "TRITON_CACHE_DIR", "NUMBA_CACHE_DIR", "CUDA_CACHE_PATH"):
            os.environ[variable] = str(scratch)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_TOKEN="",
                          HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                          TOKENIZERS_PARALLELISM="false")
        os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
        tempfile.tempdir = str(scratch)
        try:
            files = bench.verify_model_files(bench.model_store(), tuple(a for c in group[1] for a in c.model.artifacts))
            with ExitStack() as stack:
                with bench.worker_phase(conn, "load"):
                    start = perf_counter_ns()
                    models, llama = stack.enter_context(residents(group, uuid, files))
                    load_ns = perf_counter_ns() - start
                ask(conn, models, jobs, sources, scratch, load_ns, llama)
        except Exception as exc:
            conn.send(repr(exc))
        else:
            conn.send(None)


def monitor(db, conn, pid, sampler):
    """In worker stream. Sample until each barrier, persist cumulative peaks and fail closed on unsafe runs."""
    phase = None
    deadline = time.monotonic() + bench.WORKER_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if not conn.poll(bench.SAMPLE_SECONDS):
            if phase:
                sampler.observe(phase, pid)
                guard(sampler)
            continue
        event = conn.recv()
        if event is None:
            return
        if isinstance(event, str):
            raise RuntimeError(event)
        if isinstance(event, bench.PhaseEvent):
            sampler.observe(event.phase, pid)
            guard(sampler)
            phase = event.phase if event.edge == "begin" else None
            conn.send("sampled")
            continue
        if event[0] == "inputs":
            conn.send(records.frozen(db, *event[1:]))
            continue
        key, trace = event
        memory = sampler.finish()
        if not memory.peak_process_bytes:
            raise RuntimeError("no worker GPU allocation observed")
        trace["memory"] = memory.model_dump(mode="json")
        (records.fail if "error" in trace else records.save)(db, key, trace)
        conn.send("saved")
        deadline = time.monotonic() + bench.WORKER_TIMEOUT_SECONDS
    raise TimeoutError("no evidence checkpoint before worker timeout")


def run(db, nvml, group, jobs, sources):
    """In pending jobs for one configuration. Run isolated child, reclaiming GPU on errors or interruption."""
    sampler = idle(nvml)
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    with parent, child, tempfile.TemporaryDirectory(dir=bench.ROOT / "tests/tmp") as temp:
        process = ctx.Process(target=worker, args=(child, group, nvml.device.uuid, jobs, sources, Path(temp)))
        process.start()
        child.close()
        try:
            monitor(db, parent, process.pid, sampler)
            process.join(10)
            if process.exitcode != 0:
                raise RuntimeError(f"GPU worker exit status {process.exitcode}")
        finally:
            if process.is_alive():
                process.kill()
            process.join()

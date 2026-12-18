"""Exercise the unattended runner with a fixed index and simulated NVML.

Index: test_held_out_plan, test_gpu_refusal, fake_gpu, test_pilot_restart,
test_dry_run, test_invalid_resume.
"""
import json
import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from archivist.engine import AskModels
from archivist.index import IndexedChunk, IndexHit
from scripts import benchmark_evidence as study
from scripts import benchmark_gguf as bench
from scripts import evidence_gpu as gpu


def test_held_out_plan(monkeypatch):
    """In pinned books. Out separate balanced passes, free of reference answers."""
    monkeypatch.setattr(bench, "runtime_identity", lambda: SimpleNamespace(model_dump=lambda **kw: {}))
    sets = study.fixtures(False)
    assert [len(s.questions) for s in sets.values()] == [80, 40]
    assert [len(s.sources) for s in sets.values()] == [25, 35]
    plan = study.manifest(False, sets, study.profiles())
    assert len(plan["work"]) == 2880
    assert all(set(item) == set(study.records.GROUP) | {"question_id"} for item in plan["work"])
    for config in study.CONFIGS:
        passes = [[i["question_id"] for i in plan["work"] if i["config"] == config and i["pass"] == p]
                  for p in (1, 2, 3)]
        assert passes[0] == passes[1] == passes[2]
        assert len(set(passes[0])) == 120


def test_gpu_refusal():
    """In busy GPU or excessive resident peak. Out refusal before another job."""
    busy = bench.Sample(device_bytes=200, process_bytes=0, other_compute_pids=(123,))
    with pytest.raises(RuntimeError, match="other GPU"):
        gpu.idle(SimpleNamespace(sample=lambda _: busy))
    free = bench.Sample(device_bytes=0, process_bytes=0)
    high = bench.Sample(device_bytes=bench.VRAM_CAP + 1, process_bytes=100)
    sampler = bench.Sampler(lambda _: high, (free,))
    sampler.observe("load", 123)
    with pytest.raises(RuntimeError, match="exceeds"):
        gpu.guard(sampler)


@pytest.fixture
def fake_gpu(monkeypatch, tmp_path):
    """In scratch path. Out fake local deployment exercising real prompt, pipe, sampler and checkpoint paths."""
    sample = bench.Sample(device_bytes=100, process_bytes=50)
    nvml = SimpleNamespace(sample=lambda _: sample)
    monkeypatch.setattr(bench, "runtime_identity", lambda: SimpleNamespace(model_dump=lambda **kw: {}))
    monkeypatch.setattr(study, "RUNS", tmp_path)
    monkeypatch.setattr(study, "preflight", lambda plan, groups: plan.update(device={"uuid": "fake"}) or [])
    monkeypatch.setattr(bench, "gpu_lock", nullcontext)
    monkeypatch.setattr(bench, "open_nvml", lambda uuid: nullcontext(nvml))
    monkeypatch.setattr(bench, "initialize_index_runtime", lambda path: None)
    monkeypatch.setattr(bench, "rebuild_index", lambda *args, **kwargs: None)
    doc = bench.IndexDocument(file="A.md", kind="note", text="Mira booked Room Blue for Tuesday.")
    chunk = IndexedChunk(id="a", file=doc.file, text=doc.text, location={}, prepared=doc.text)
    hits = (IndexHit(document=doc, chunk=chunk, score=1.),)
    index = SimpleNamespace(hybrid=lambda q, limit: hits, neighbors=lambda files: ())
    monkeypatch.setattr(bench, "open_index", lambda *args: nullcontext(index))
    calls = []

    def complete(system, user, **kwargs):
        """In fitted prompt. Out abstention after one simulated recoverable failure."""
        assert "Required evidence" not in user
        if "ids" in kwargs["schema"]["properties"]:
            return '{"ids":[]}'
        calls.append(user)
        if len(calls) == 3:
            raise RuntimeError("temporary")
        return '{"claims":[]}'

    scorer = SimpleNamespace(controls=[], score=lambda prompt: {"margin": -1})
    monkeypatch.setattr(gpu, "BinaryScorer", lambda llama: scorer)
    answer = SimpleNamespace(context_tokens=4096, count_messages=lambda *args: 50, complete_json=complete)
    models = AskModels(embedding=None, ranker=SimpleNamespace(score=lambda q, texts: [1.] * len(texts)), answer=answer)

    def run(db, device, group, jobs, sources):
        """In pending questions. Out actual transactions via in-process worker with scripted models."""
        parent, child = multiprocessing.Pipe()
        with ThreadPoolExecutor() as pool, child, parent:
            task = pool.submit(gpu.ask, child, models, jobs, sources, tmp_path, 100, None)
            task.add_done_callback(lambda _: child.send(None))
            gpu.monitor(db, parent, 101, gpu.idle(device))
            task.result()

    monkeypatch.setattr(gpu, "run", run)
    return calls


def test_pilot_restart(fake_gpu, tmp_path, monkeypatch, capsys):
    """In one failed attempt. Out one retry only, preserved history and GPU-free offline review."""
    assert study.main(["--pilot"]) == 1
    directory, = tmp_path.iterdir()
    path = directory / "summary.json"
    assert json.loads(path.read_bytes())["totals"]["completed"] == 39
    before = len(fake_gpu)

    def unexpected_retrieval(*args):
        """In attempted repeat search. Fail if retry discards the failed draft's committed inputs."""
        pytest.fail("retrieved twice")

    monkeypatch.setattr(gpu, "freeze", unexpected_retrieval)
    path.unlink()
    assert study.main(["--resume", directory.name]) == 0
    assert len(fake_gpu) == before + 4  # warmup and one retrying draft
    assert study.main(["--resume", directory.name]) == 0
    assert len(fake_gpu) == before + 4
    monkeypatch.setattr(study, "profiles", lambda: pytest.fail("offline access loaded profiles"))
    capsys.readouterr()
    assert study.main(["--summary", directory.name]) == 0
    totals = json.loads(capsys.readouterr().out)["totals"]
    assert totals["completed"] == 40
    assert totals["abstentions"] == 30
    assert totals["failed"] == 0 and totals["failed_attempts"] == 1
    assert study.main(["--lookup", directory.name, study.CONFIGS[0], "draft", "1", "dev-1"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["trace"]["cached"] and not result["failures"][0]["cached"]
    assert result["trace"]["pool"] == result["failures"][0]["pool"]
    assert "temporary" in result["failures"][0]["error"]
    assert result["trace"]["memory"]["peak_process_bytes"] == 50
    assert result["trace"]["ranked"][0]["file"] == "A.md"


def test_dry_run(fake_gpu, tmp_path, capsys):
    """In development mode. Out plan without creating records or invoking models."""
    assert study.main(["--dry-run", "--pilot"]) == 0
    assert json.loads(capsys.readouterr().out)["questions"] == 40
    assert not list(tmp_path.iterdir()) and not fake_gpu


def test_invalid_resume(fake_gpu, tmp_path):
    """In absent or escaping run ID. Out explicit refusal without creating a fresh run."""
    with pytest.raises(ValueError):
        study.main(["--resume", "../outside"])
    with pytest.raises(FileNotFoundError):
        study.main(["--resume", "0" * 32])
    assert not list(tmp_path.iterdir())

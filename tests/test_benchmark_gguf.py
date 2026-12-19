"""GPU-free regression tests for the standalone GGUF benchmark."""

import ctypes
import json
import multiprocessing
import sys
from contextlib import contextmanager
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import pytest

from archivist import _cuda
from archivist.catalog import AnswerGroup, Solo
from archivist.engine import AskModels
from archivist.index import IndexedChunk, IndexHit
from archivist.types import Answer, Entity, Location, Passage
from scripts import benchmark_gguf as bench


def test_plan_selects_exact_profiles_without_models_or_gpu(capsys, monkeypatch):
    def unexpected(*_, **__):
        pytest.fail("plan accessed models or GPU")

    monkeypatch.setattr(bench, "verify_model_files", unexpected)
    monkeypatch.setattr(bench, "run_measured", unexpected)
    assert bench.main([
        "--plan", "--questions-per-kind", "1", "answer", "--embedding", "qwen3-embedding",
        "--reranker", "jina-tiny", "--answer", "qwen35-08b",
    ]) == 0
    plan = bench.Plan.model_validate_json(capsys.readouterr().out)
    assert tuple(c.profile.id for c in plan.candidates) == ("qwen3-embedding", "jina-tiny", "qwen35-08b")
    assert len(plan.provenance.selected_question_ids) == 6
    assert plan.provenance.snapshot == bench.SNAPSHOT
    assert not plan.workload.support_check
    assert all(a.sha256.startswith("sha256:") for c in plan.candidates for a in c.model.artifacts)
    with pytest.raises(SystemExit) as exc:
        bench.main(["--plan", "extraction", "--profile", "jina-tiny"])
    assert exc.value.code == 2
    assert "unknown extraction profile" in capsys.readouterr().err


def test_reduced_embedding_profile_does_not_reuse_old_identity():
    candidates = bench.load_candidates()
    old = candidates["qwen3-embedding"]
    new = candidates["qwen3-embedding-ctx1024-in480"]
    assert new.profile.id != old.profile.id
    assert new.model.artifacts == old.model.artifacts
    assert (new.settings.n_ctx, new.settings.n_batch, new.settings.n_ubatch) == (1024, 512, 512)
    assert new.profile.roles[0].limit.max_input == 480
    assert old.profile.roles[0].limit.max_input == 512


def test_long_extraction_diagnostic_uses_distinct_profile_and_real_budget():
    candidates = bench.load_candidates()
    old = candidates["qwen35-2b"]
    candidate = candidates["qwen35-2b-extract-in2560-out1536"]
    role, = candidate.profile.roles
    assert role.role == "extraction"
    assert (role.limit.max_input, role.limit.max_output_tokens, candidate.settings.n_ctx) == (2560, 1536, 4096)
    assert candidate.profile.id != old.profile.id
    assert candidate.model == old.model
    assert old.extraction_budget is None
    assert next(r.limit.max_output_tokens for r in old.profile.roles if r.role == "extraction") == 512

    class FakeAdapter:
        context_tokens = 4096

        def __init__(self):
            self.requests = []

        def count_messages(self, system, user):
            return len(system) + len(user)

        def complete_json(self, system, user, *, schema, max_tokens):
            self.requests.append((self.count_messages(system, user), max_tokens))
            return '{"entities": []}'

    adapter = FakeAdapter()
    model = bench.configure_extraction(candidate, adapter)
    assert bench.configure_extraction(old, adapter) is adapter
    assert model.context_tokens == 3584
    suite = bench.load_suite(1)
    file = suite.provenance.extraction_files[0]
    assert bench.extraction_pass(suite, model, (file,)) == {file: ()}
    assert len(adapter.requests) > 1
    assert all(0 < count <= 2560 and out == 1536 for count, out in adapter.requests)
    with pytest.raises(RuntimeError, match="reservation changed"):
        model.complete_json("", "", schema={}, max_tokens=512)


def test_vision_small_printed_snippets_are_reproducible_and_scored_by_book():
    pytest.importorskip("jiwer")
    suite = bench.load_suite(1)
    fixtures = bench.ocr_fixtures(suite)
    assert tuple(f for f, _ in fixtures) == tuple(f for f, _ in bench.ocr_fixtures(suite))
    assert {f.book for f, _ in fixtures} == set(bench.BOOKS)
    outputs = iter((SimpleNamespace(text=fixtures[0][0].reference.replace(" ", "\n"), description=""),
                    SimpleNamespace(text="", description="A blank page.")))
    result = bench.vision_pass(SimpleNamespace(transcribe=lambda image: next(outputs)), fixtures)
    assert result.by_book["alice"].score.cer == 0
    assert result.by_book["fairnilee"].score.cer == 1
    assert 0 < result.aggregate.cer < 1


def test_entity_recall_matches_aliases_only_once():
    labels = tuple(bench.EntityLabel(file="alice/chapter-01.md", name=name, aliases=aliases)
                   for name, aliases in (("Alice", ()), ("White Rabbit", ("Rabbit",)), ("Rabbit", ())))
    predicted = (Entity(name=" rabbit ", type="person", aliases=()),
                 Entity(name="ALICE", type="person", aliases=()),
                 Entity(name="RABBIT", type="person", aliases=()))
    score = bench.entity_score(labels, predicted)
    assert (score.matched, score.gold, score.predicted, score.recall) == (2, 3, 2, 2 / 3)


def test_strict_retrieval_quote_requires_file_heading_and_whole_quote():
    suite = bench.load_suite(1)
    question = suite.questions[0]
    source = question.answers[0].sources[0]
    quote = Passage(file=source.file, location=Location(heading=source.heading),
                    text=source.quote, score=1.0)
    passages = (quote.model_copy(update={"file": "alice/chapter-02.md"}),
                quote.model_copy(update={"text": source.quote[:25]}), quote)
    row = bench.question_result(question, passages, suite.chapters)
    quality = bench.score_queries((row,), answer_mode=False)
    assert row.fact_ranks == (3,)
    assert quality.by_book["alice"].retrieval.reciprocal_rank == 1 / 3
    assert quality.by_book["fairnilee"].retrieval.recall is None
    assert quality.aggregate.answer is None


def test_ask_retry_and_abstention_use_application_verification():
    suite = bench.load_suite(1)
    doc = suite.documents[0]
    chapter = suite.chapters[doc.file]
    chunk = IndexedChunk(id="example", file=doc.file, location=Location(heading=chapter.heading),
                         text="Alice was beginning to get very tired of sitting by her sister on the bank.",
                         prepared="unused")
    hit = IndexHit(chunk=chunk, document=doc, score=1.0)

    class Index:
        def hybrid(self, question, *, limit):
            assert limit == bench.HYBRID_LIMIT
            return (hit,)

        def neighbors(self, files):
            return ()

        def chunks_for(self, files):
            pytest.fail(f"no targets to expand: {files}")

    class Generation:
        context_tokens = 4096

        def __init__(self, answers):
            self.answers = iter(answers)
            self.payloads = []

        def count_messages(self, system, user):
            return 50

        def complete_json(self, system, user, *, schema, max_tokens):
            self.payloads.append(json.loads(user))
            return json.dumps({"claims": [{"text": text, "quote": quote, "passage": 0}
                                        for text, quote in next(self.answers)]})

    invalid = [("She was flying.", chunk.text)]  # exact quote alone cannot support this in D77 off.
    generation = Generation([invalid, [(chunk.text, chunk.text)]])
    ranker = SimpleNamespace(score=lambda q, texts: [1.0])
    model = AskModels(embedding=None, ranker=ranker, answer=generation)
    passages, result, retried = bench.ask_once("What was Alice up to?", Index(), model)
    assert retried and result.status == "verified" and result.claims[0].quote == chunk.text
    assert len(passages) == 1
    assert generation.payloads[1]["failed_claims"][0]["text"] == "She was flying."

    generation = Generation([[], []])
    model = AskModels(embedding=None, ranker=ranker, answer=generation)
    q = next(q for q in suite.questions if q.kind == "unanswerable")
    passages, result, retried = bench.ask_once(q.question, Index(), model)
    row = bench.question_result(q, passages, suite.chapters, result, retried)
    metric = bench.score_queries((row,), answer_mode=True).by_book_and_kind[q.book][q.kind].answer
    assert result.status == "not_found" and result.closest_note == doc.file and retried
    assert metric.correct_abstentions == metric.unanswerable == 1
    assert generation.payloads[1]["retry_reason"] == "previous draft had no claims"


def test_nvml_process_and_device_peaks_use_all_phases():
    phase_samples = iter(((100, 0), (3000, 2900), (400, 150), (600, 500), (500, 300), (1100, 1000)))

    def sample(pid):
        assert pid == 123
        device, process = next(phase_samples)
        return bench.Sample(device_bytes=device, process_bytes=process)

    sampler = bench.Sampler(sample, (bench.Sample(device_bytes=100, process_bytes=0),))
    left, right = multiprocessing.Pipe()

    def send_events():
        with right:
            for phase in bench.PHASES:
                with bench.worker_phase(right, phase):
                    pass
            right.send(bench.WorkerResult(completed=bench.WorkResult(load_ns=1, warmup_ns=2, repeats=())))

    thread = Thread(target=send_events, daemon=True)
    thread.start()
    with left:
        outcome = bench.monitor(left, 123, sampler, 2)
    thread.join(2)
    assert outcome.failure is None, outcome
    memory = sampler.finish()
    assert memory.problems == ()
    assert memory.peak_process_bytes == memory.peak_device_delta_bytes == 2900
    assert tuple(memory.phases) == bench.PHASES
    assert memory.phases["load"].samples == 2


@pytest.mark.parametrize(("process_peak", "pids", "expected"), (
    (bench.VRAM_CAP, (), "within_budget"),
    (bench.VRAM_CAP + 1, (), "over_budget"),
    (bench.VRAM_CAP, (67,), "unavailable"),
))
def test_fit_is_sampled_not_release_evidence(process_peak, pids, expected):
    suite = bench.load_suite(1)
    workload = Solo(role="embedding", profile_id="bge-small")
    candidates = bench.selected_candidates(workload, bench.load_candidates())
    plan = bench.Plan(workload=workload, candidates=candidates, provenance=suite.provenance, repeats=1,
                      smoke_questions_per_book_and_kind=1, gpu_uuid="GPU-test")
    runtime = bench.RuntimeIdentity(python="fake", host="fake", total_ram_bytes=1, logical_cpus=1,
                                    packages={}, llama_shared_libraries={}, benchmark_sha256="fake",
                                    component_sha256={}, cuda_environment={})
    sampler = bench.Sampler(lambda _: bench.Sample(device_bytes=50 + process_peak,
                                                   process_bytes=process_peak, other_compute_pids=pids),
                            (bench.Sample(device_bytes=50, process_bytes=0),))
    for phase in bench.PHASES:
        sampler.observe(phase, 123)
    execution = bench.Execution(device=bench.Device(uuid="GPU-test", name=bench.REFERENCE_GPU, driver="fake",
                                                    total_vram_bytes=8_000_000_000, cuda_compute_capability=(8, 9)),
                                memory=sampler.finish(), result=bench.WorkerResult(
                                    completed=bench.WorkResult(load_ns=0, warmup_ns=0, repeats=())))
    report = bench.make_report(plan, runtime, execution)
    assert report.sampled_fit == expected
    assert report.status == "preliminary"
    failed = execution.model_copy(update={"result": bench.WorkerResult(
        failure=bench.Failure(kind="runtime", detail="could not force CUDA placement"))})
    assert bench.make_report(plan, runtime, failed).sampled_fit == "unavailable"


def test_workload_runs_group_simultaneously_and_reuses_residents(monkeypatch):
    suite = bench.load_suite(1)
    group = AnswerGroup(embedding_profile_id="bge-small", reranker_profile_id="jina-tiny",
                        answer_profile_id="qwen35-08b", support_check=False)
    candidates = bench.selected_candidates(group, bench.load_candidates())
    files = tuple(bench.VerifiedArtifact(artifact=a, local_path=Path("/fakes") / a.path)
                  for c in candidates for a in c.model.artifacts)
    active = []
    events = []
    model_ids = [c.profile.id for c in candidates]
    monkeypatch.setattr(_cuda, "preload_cuda12", lambda: None)
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(llama_cpp=SimpleNamespace(_lib=ctypes.CDLL(None))))

    class Backend:
        def __init__(self, runtime, settings):
            assert tuple(settings) == tuple(model_ids)

        def load(self, profile, verified, uuid):
            assert tuple(f.artifact.path for f in verified) == profile.artifact_paths
            assert uuid == "GPU-test"
            active.append(profile.id)
            events.append(("load", profile.id))

            def close():
                assert active.pop() == profile.id
                events.append(("close", profile.id))

            return SimpleNamespace(profile_id=profile.id, roles=tuple(r.role for r in profile.roles), close=close)

    class Models:
        def __init__(self, catalog, selection, manager, **_):
            self.manager = manager

        @contextmanager
        def ask(self):
            with self.manager.ask() as view:
                assert active == model_ids
                yield SimpleNamespace(embedding=view.handle("embedding"))

    @contextmanager
    def phase(conn, name):
        assert active == ([] if name == "load" else model_ids)
        events.append(("phase", name))
        yield
        assert active == model_ids

    @contextmanager
    def open_index(path, embedding):
        assert active == model_ids and path.name == "group-index"
        yield object()

    def answer_pass(suite, index, group_model, questions):
        assert active == model_ids
        events.append(("query_count", len(questions)))
        return tuple(bench.question_result(q, (), suite.chapters, Answer(summary="", claims=(), status="not_found"))
                     for q in questions)

    monkeypatch.setattr(bench, "LlamaCppBackend", Backend)
    monkeypatch.setattr(bench, "RuntimeModelSet", Models)
    monkeypatch.setattr(bench, "worker_phase", phase)
    monkeypatch.setattr(bench, "initialize_index_runtime", lambda path: None)
    monkeypatch.setattr(bench, "build_index", lambda suite, model, path: events.append(("index", path.name)))
    monkeypatch.setattr(bench, "open_index", open_index)
    monkeypatch.setattr(bench, "answer_pass", answer_pass)
    result = bench.run_workload(group, candidates, files, suite, "GPU-test", Path("/fakes"), 2, None)
    assert [r.quality.aggregate.questions for r in result.repeats] == [6, 6]
    assert events == [
        ("phase", "load"), *(("load", p) for p in model_ids),
        ("phase", "warmup"), ("index", "group-index"), ("query_count", 2),
        ("phase", "run"), ("query_count", 6), ("query_count", 6),
        *(("close", p) for p in reversed(model_ids)),
    ]
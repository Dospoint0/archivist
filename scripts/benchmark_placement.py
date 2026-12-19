"""Research only. Compare resident, CPU retrieval and GPU switching on matched asks.

Index: profiles, inputs, EmbeddingSlot, Placement, benchmark, run, main.
"""
import argparse
import json
import multiprocessing
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter as now

from archivist.runtime import LlamaCppHandle
from archivist.search import LlamaRanker
from scripts import benchmark_gguf as bench
from scripts import evidence_gpu as gpu
from scripts.benchmark_expanded_answers import LARGE_MODEL, LARGE_SHA
from scripts.benchmark_notes import dataset
from scripts.evidence_trace import run_draft

ARMS = ("resident", "cpu", "switch")


def profiles(arm):
    """In arm. Out matching settings and pinned artifacts, keeping 2B budgets for 4B."""
    candidates = bench.load_candidates()
    embed = candidates["qwen3-embedding-ctx1024-in480"]
    rank = candidates["jina-tiny"]
    small = candidates["qwen35-2b"]
    if arm == "resident":
        return embed, rank, small
    name = LARGE_MODEL.name
    artifact = bench.Artifact(
        path=f"gguf/{name}", size_bytes=2740937888, sha256=f"sha256:{LARGE_SHA}",
        url="https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/"
            f"e87f176479d0855a907a41277aca2f8ee7a09523/{name}",
    )
    model = small.model.model_copy(update=dict(id=LARGE_MODEL.stem, label=name, artifacts=(artifact,),
                                              roles=("answer",), license_url="https://huggingface.co/Qwen/Qwen3.5-4B"))
    profile = small.profile.model_copy(update=dict(id="qwen35-4b", model_id=model.id,
                                                  roles=small.profile.roles[:1], artifact_paths=(artifact.path,)))
    settings = small.settings.model_copy(update=dict(model_path=artifact.path))
    return embed, rank, bench.Candidate(profile=profile, model=model, settings=settings)


def inputs():
    """In local fixtures. Yield isolated documents and questions, withholding reference answers."""
    suite = bench.load_suite(2)
    yield "books", suite.documents, [(q.id, q.question) for q in suite.questions]
    docs, questions, _ = dataset()
    notes = [bench.IndexDocument(file=f, text=t, kind="note") for f, t in docs.items()]
    yield "notes", notes, [(q["id"], q["question"]) for q in questions]


class EmbeddingSlot:
    """Keep the index open across swaps of the same embedding profile."""

    def embed_query(self, question):
        """In search text. Resolve the live adapter even when the index cached this callback."""
        return self.current.embed_query(question)

    def embed(self, texts):
        """In document batch. Route retained index transforms to the active handle."""
        return self.current.embed(texts)

    def __getattr__(self, name):
        """In index request. Out attribute of the current embedding adapter."""
        return getattr(self.current, name)


class Placement:
    def __init__(self, arm, uuid):
        """In arm and GPU. Verify pinned artifacts once before timing and prepare lifetime scopes."""
        self.arm, self.uuid = arm, uuid
        group = profiles(arm)
        self.embed, self.rank, self.answer = group
        self.files = {c.profile.id: bench.verify_model_files(bench.model_store(), c.model.artifacts) for c in group}
        self.backend = bench.LlamaCppBackend(bench.RUNTIME_ID, {c.profile.id: c.settings for c in group})
        self.embedding = EmbeddingSlot()
        self.retrieval = ExitStack()
        self.generation = ExitStack()

    def load(self, candidate, scope):
        """In candidate and lifetime. Out managed handle, disabling GPU operations for CPU retrievers."""
        profile, s = candidate.profile, candidate.settings
        files = self.files[profile.id]
        if self.arm == "cpu" and scope is self.retrieval:
            import llama_cpp
            llama = llama_cpp.Llama(
                model_path=str(files[0].local_path), n_gpu_layers=0, offload_kqv=False, op_offload=False,
                embedding=True, pooling_type=s.pooling_type, n_ctx=s.n_ctx, n_batch=s.n_batch,
                n_ubatch=s.n_ubatch, flash_attn=s.flash_attn, n_threads=4, n_threads_batch=4, verbose=False,
            )
            handle = LlamaCppHandle(profile.id, tuple(r.role for r in profile.roles), llama)
        else:
            handle = self.backend.load(profile, files, self.uuid)
        scope.callback(handle.close)
        return handle

    def retrieve_ready(self):
        """In verified profiles. Install fresh embedding and rank handles for the next search."""
        e = self.embed
        self.embedding.current = bench.LlamaEmbedding(self.load(e, self.retrieval), e.profile,
                                                      query_prefix=e.query_prefix, document_prefix=e.document_prefix)
        self.ranker = LlamaRanker(self.load(self.rank, self.retrieval).llama,
                                  input_limit=self.rank.profile.roles[0].limit.max_input)

    def answer_ready(self):
        """In verified profile. Install the answer adapter with the original extractive limits."""
        handle = self.load(self.answer, self.generation)
        self.writer = bench.LlamaTextModel(handle, self.answer.profile, "answer")

    def ask(self, question, index, sources):
        """In one query. Out trace including both switch directions, leaving retrieval ready."""
        start = now()
        found = bench.search(question, index, self.ranker, top_k=bench.RETRIEVAL_K)
        searched = now()
        if self.arm == "switch":
            self.retrieval.close()
            self.answer_ready()
        ready = now()
        models = bench.AskModels(self.embedding, self.ranker, self.writer)
        trace = {}
        run_draft(question, index, models, sources, trace, found=found)
        answered = now()
        if self.arm == "switch":
            self.generation.close()
            self.retrieve_ready()
        end = now()
        trace.update(search=searched-start, to_answer=ready-searched, draft=answered-ready,
                     response=answered-start, restore=end-answered, cycle=end-start)
        return trace


def benchmark(arm, uuid, scratch, output):
    """In isolated worker. Write flushed traces, excluding model initialization and indexing from asks."""
    from archivist._cuda import preload_cuda12
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    preload_cuda12()
    placement = Placement(arm, uuid)
    with placement.retrieval, placement.generation, output.open("x") as out:
        start = now()
        placement.retrieve_ready()
        if arm != "switch":
            placement.answer_ready()
        print(arm, "loaded", now()-start, flush=True)
        bench.initialize_index_runtime(scratch / "torchinductor")
        for name, docs, jobs in inputs():
            path = scratch / name
            sources = {d.file: d.text for d in docs}
            start = now()
            bench.rebuild_index(path, placement.embedding, docs, expected_marker=None)
            print(arm, name, "indexed", now()-start, flush=True)
            with bench.open_index(path, placement.embedding) as index:
                for qid, question in jobs:
                    row = placement.ask(question, index, sources)
                    print(json.dumps(dict(id=qid, suite=name, **row)), file=out, flush=True)
                    print(arm, qid, row["outcome"], round(row["cycle"], 3), flush=True)


def run(arm, directory, nvml, *, worker_fn=benchmark, workload=None):
    """In chosen arm, optional workload and idle device. Monitor child through teardown and abort on contention or cap breach."""
    if any((directory / f"{arm}{suffix}").exists() for suffix in (".jsonl", "-memory.json")):
        raise FileExistsError(f"choose a fresh output directory for {arm}")
    sampler = gpu.idle(nvml)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        args = arm if workload is None else workload, nvml.device.uuid, Path(tmp).resolve(), directory / f"{arm}.jsonl"
        worker = multiprocessing.get_context("spawn").Process(target=worker_fn, args=args)
        worker.start()
        try:
            while worker.is_alive():
                sampler.observe("run", worker.pid)
                gpu.guard(sampler)
                worker.join(bench.SAMPLE_SECONDS)
            if worker.exitcode:
                raise RuntimeError(f"{arm} exited {worker.exitcode}")
        finally:
            if worker.is_alive():
                worker.kill()
            worker.join()
            memory = sampler.finish()
            (directory / f"{arm}-memory.json").write_text(memory.model_dump_json())
            print(arm, "peak", memory.attributable_observed_peak, flush=True)


def main():
    """In fresh output directory and arm. Serialize trials under the existing GPU lock."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    with bench.gpu_lock(), gpu.device() as nvml:
        run(args.arm, args.directory, nvml)


if __name__ == "__main__":
    main()

"""Synthetic catalog input; no entries below are real evidence or download manifests."""

from types import SimpleNamespace

import pytest

from archivist import catalog as cat


CAP = 4_000_000_000
REFERENCE = "NVIDIA GeForce RTX 4070 Laptop GPU"
INGEST = ("audio", "image", "extraction", "summarizer", "embedding")


def equal(given, expected, actual):
    assert actual == expected, f"input={given!r}; expected={expected!r}; actual={actual!r}"


def changed(record, **updates):
    """Revalidate replace operations; don't feed unchecked model_copy data to selection."""
    return type(record)(**(dict(record) | updates))


def invalid(record_type, **data):
    from pydantic import ValidationError

    try:
        actual = record_type(**data)
    except ValidationError:
        return
    except Exception as error:
        actual = error
    equal((record_type.__name__, data), "ValidationError", actual)


def artifact(path, size):
    return cat.Artifact(
        path=path,
        url=f"https://huggingface.co/example/test/resolve/{'a' * 40}/{path}",
        size_bytes=size,
        sha256="sha256:" + "b" * 64,
    )


def model(id_, *roles, size=100_000_000):
    return cat.ModelDescriptor(
        id=id_, label=id_, roles=roles,
        backend="pywhispercpp" if roles == ("audio",) else "llama_cpp",
        license_id="MIT", license_url="https://opensource.org/license/mit",
        artifacts=(artifact(f"{id_}.gguf", size),),
    )


def profile(id_, descriptor, *roles, ram=1_000_000_000, compute=(8, 0)):
    return cat.Profile(
        id=id_, model_id=descriptor.id, runtime_id="synthetic-build",
        roles=tuple(
            cat.RoleLimit(
                role=role,
                limit=cat.InputLimit(
                    unit="milliseconds" if role == "audio" else "tokens",
                    max_input=30_000 if role == "audio" else 512,
                    prefix_headroom_tokens=64 if role == "embedding" else 0,
                    max_output_tokens=64 if role in {"answer", "image", "extraction", "summarizer"} else None,
                ),
            )
            for role in roles
        ),
        artifact_paths=tuple(a.path for a in descriptor.artifacts),
        min_system_ram_bytes=ram, min_cuda_compute=compute,
    )


def rule(metric_id, direction="higher", floor=None):
    return cat.MetricRule(metric_id=metric_id, direction=direction, accepted_floor=floor)


@pytest.fixture
def policy():
    return cat.EvaluationPolicy(
        solo_suite_ids=tuple((role, f"{role}-suite") for role in INGEST),
        answer_suite_id="ask-suite",
        solo_metrics=tuple(
            (role, rule("wer", "lower") if role == "audio" else rule(
                "recall" if role == "extraction" else "accuracy",
                floor=0.8 if role == "extraction" else None,
            ))
            for role in INGEST
        ),
        answer_metric=rule("grounded-accuracy"),
        fit_harness_id="synthetic-harness", reference_device_name=REFERENCE,
        sourcing_metric=rule("sourcing"), required_sourcing_gain=0.125,
    )


def solo(role, id_):
    return cat.Solo(role=role, profile_id=id_)


def group(*, embedding="embed", reranker="rank", answer="answer", check=False):
    return cat.AnswerGroup(
        embedding_profile_id=embedding, reranker_profile_id=reranker,
        answer_profile_id=answer, support_check=check,
    )


def measured(workload, *, value=0.875, elapsed=100, peak=1_600_000_000, sourcing=None):
    if isinstance(workload, cat.Solo):
        suite = f"{workload.role}-suite"
        metric = {"audio": "wer", "extraction": "recall"}.get(workload.role, "accuracy")
    else:
        suite, metric = "ask-suite", "grounded-accuracy"
    return cat.Benchmark(
        workload=workload, suite_id=suite, quality=cat.QualityScore(metric_id=metric, value=value),
        elapsed_ms=elapsed, fit=cat.FitEvidence(
            device_name=REFERENCE, driver_version="555.42", harness_id="synthetic-harness",
            peak_vram_bytes=peak, fully_on_gpu=True,
        ), sourcing_quality=None if sourcing is None else cat.QualityScore(
            metric_id="sourcing", value=sourcing,
        ),
    )


def gpu(id_="GPU-z", *, total=8_000_000_000, free=CAP, compute=(8, 9)):
    return cat.NvidiaDevice(
        uuid=id_, name="Synthetic target GPU", total_vram_bytes=total,
        free_vram_bytes=free, compute_capability=compute,
    )


def hardware(*gpus, ram=8_000_000_000):
    return cat.HardwareInfo(
        nvidia_status="visible", nvidia_detail=None, driver_version="567.01",
        gpus=gpus, total_ram_bytes=ram, logical_cpus=12,
    )


@pytest.fixture
def scenario(policy):
    audio = model("audio-model", "audio")
    image = model("image-model", "image")
    answer = model("answer-model", "answer", "extraction", "summarizer", size=2_500_000_000)
    embedding = model("embed-model", "embedding")
    reranker = model("reranker-model", "reranker")
    profiles = (
        profile("audio", audio, "audio"), profile("image", image, "image"),
        profile("extract", answer, "extraction"), profile("summarize", answer, "summarizer"),
        profile("embed", embedding, "embedding"), profile("rank", reranker, "reranker"),
        profile("answer", answer, "answer"),
    )
    ingest = tuple(
        measured(solo(role, id_), value=0.25 if role == "audio" else 0.875)
        for role, id_ in zip(INGEST, ("audio", "image", "extract", "summarize", "embed"), strict=True)
    )
    ask = measured(group(), peak=CAP)
    catalog = cat.Catalog(
        models=(audio, image, answer, embedding, reranker), profiles=profiles,
        benchmarks=(*ingest, ask), policy=policy,
    )
    return SimpleNamespace(
        catalog=catalog, hardware=hardware(gpu()), ask=ask,
        by_id={p.id: p for p in profiles},
    )

"""CAT-3 selection on synthetic evidence; no model, GPU, or probe is needed."""

import pytest

from archivist.catalog import (
    AnswerGroup,
    Artifact,
    Benchmark,
    Catalog,
    EvaluationPolicy,
    FitEvidence,
    HardwareInfo,
    InputLimit,
    MetricRule,
    ModelDescriptor,
    NvidiaDevice,
    Profile,
    QualityScore,
    Role,
    RoleLimit,
    Solo,
    Workload,
    rank_models,
    select_models,
)

CAP = 4_000_000_000
INGEST_ROLES: tuple[Role, ...] = ("audio", "image", "extraction", "summarizer", "embedding")
GROUP = AnswerGroup(
    embedding_profile_id="emb", reranker_profile_id="rank", answer_profile_id="ans",
    support_check=False,
)
FIT = FitEvidence(
    device_name="NVIDIA GeForce RTX 4070 Laptop GPU", driver_version="reference-driver",
    harness_id="fit-v1", peak_vram_bytes=CAP, fully_on_gpu=True,
)
POLICY = EvaluationPolicy(
    solo_suite_ids=tuple((role, f"{role}-suite") for role in INGEST_ROLES),
    answer_suite_id="ask-suite",
    solo_metrics=tuple((role, MetricRule(
        metric_id=f"{role}-metric", direction="lower" if role == "audio" else "higher",
        accepted_floor=0.3 if role == "audio" else 0.7,
    )) for role in INGEST_ROLES),
    answer_metric=MetricRule(metric_id="ask-metric", direction="higher", accepted_floor=0.8),
    fit_harness_id=FIT.harness_id,
    reference_device_name=FIT.device_name,
    sourcing_metric=MetricRule(metric_id="sourcing", direction="higher", accepted_floor=None),
    required_sourcing_gain=0.1,
)


def _variant(
    model_id: str, *roles: tuple[Role, str], size: int = 10,
    compute: tuple[int, int] | None = None, ram: int = 0,
) -> tuple[ModelDescriptor, tuple[Profile, ...]]:
    artifact = Artifact(
        path=f"{model_id}.gguf",
        url=f"https://huggingface.co/example/test/resolve/{'a' * 40}/{model_id}.gguf",
        size_bytes=size, sha256=f"sha256:{'b' * 64}",
    )
    model = ModelDescriptor(
        id=model_id, label=model_id, roles=tuple(role for role, _ in roles),
        backend="pywhispercpp" if roles[0][0] == "audio" else "llama_cpp",
        license_id="MIT", license_url="https://opensource.org/license/mit",
        artifacts=(artifact,),
    )
    profiles = tuple(Profile(
        id=profile_id, model_id=model_id, runtime_id="synthetic-runtime",
        roles=(RoleLimit(role=role, limit=InputLimit(
            unit="milliseconds" if role == "audio" else "tokens", max_input=128,
            prefix_headroom_tokens=16 if role == "embedding" else 0,
            max_output_tokens=32 if role in {"answer", "extraction", "image", "summarizer"} else None,
        )),),
        artifact_paths=(artifact.path,), min_system_ram_bytes=ram, min_cuda_compute=compute,
    ) for role, profile_id in roles)
    return model, profiles


def _catalog(*rows: Benchmark, extra=(), policy=POLICY, audio_compute=None) -> Catalog:
    variants = (
        _variant("text", ("answer", "ans"), ("extraction", "ext"), ("summarizer", "sum"),
                 size=50),
        _variant("tiny-text", ("extraction", "ext-tiny"), size=5),
        _variant("big-text", ("extraction", "ext-big"), ("summarizer", "sum-big"),
                 ("answer", "ans-big"), size=CAP + 1),
        _variant("audio", ("audio", "aud"), compute=audio_compute),
        _variant("aud-alt", ("audio", "aud-alt")),
        _variant("vision", ("image", "img")),
        _variant("embed", ("embedding", "emb")),
        _variant("embed-alt", ("embedding", "emb-alt")),
        _variant("rerank", ("reranker", "rank")),
        *extra,
    )
    return Catalog(
        models=tuple(model for model, _ in variants),
        profiles=tuple(profile for _, profiles in variants for profile in profiles),
        benchmarks=rows, policy=policy,
    )


def _row(
    workload: Workload, score: float = 0.9, *, ms: int = 10,
    fit: FitEvidence = FIT, sourcing: float | None = None,
) -> Benchmark:
    scope = workload.role if isinstance(workload, Solo) else "ask"
    return Benchmark(
        workload=workload, suite_id=f"{scope}-suite",
        quality=QualityScore(metric_id=f"{scope}-metric", value=score),
        elapsed_ms=ms, fit=fit, sourcing_quality=(
            None if sourcing is None else QualityScore(metric_id="sourcing", value=sourcing)
        ),
    )


def _solo(role: Role, profile_id: str, score: float = 0.9, **kwargs) -> Benchmark:
    return _row(Solo(role=role, profile_id=profile_id), score, **kwargs)


def _gpu(uuid="gpu", *, free=CAP, total=CAP, compute=(8, 6)) -> NvidiaDevice:
    return NvidiaDevice(
        uuid=uuid, name="Target GPU, not the benchmark GPU", free_vram_bytes=free,
        total_vram_bytes=total, compute_capability=compute,
    )


def _hardware(*gpus: NvidiaDevice, ram: int = 8_000_000_000) -> HardwareInfo:
    return HardwareInfo(
        nvidia_status="visible", nvidia_detail=None, driver_version="target-driver",
        gpus=gpus or (_gpu(),), total_ram_bytes=ram, logical_cpus=None,
    )


def _ingest(*, peak=50) -> tuple[Benchmark, ...]:
    fit = FIT.model_copy(update={"peak_vram_bytes": peak})
    return (
        _solo("audio", "aud", 0.1, fit=fit), _solo("image", "img", fit=fit),
        _solo("extraction", "ext", fit=fit), _solo("summarizer", "sum", fit=fit),
        _solo("embedding", "emb", fit=fit),
    )


@pytest.mark.parametrize(("status", "code"), [
    ("unavailable", "probe_unavailable"), ("no_device", "unsupported_hardware"),
])
def test_hardware_failures_are_distinct(status, code):
    hardware = HardwareInfo(
        nvidia_status=status, nvidia_detail="permission denied" if status == "unavailable" else None,
        driver_version=None, gpus=(), total_ram_bytes=16, logical_cpus=None,
    )
    ranking = rank_models(_catalog(), hardware, scope="ask")
    result = select_models(_catalog(), hardware)
    assert not ranking.options and result.selection is None
    assert ranking.issues == result.issues
    assert [issue.code for issue in ranking.issues] == [code]


@pytest.mark.parametrize("change", [
    {"suite_id": "foreign-suite"},
    {"quality": QualityScore(metric_id="foreign-metric", value=1.0)},
    {"quality": QualityScore(metric_id="ask-metric", value=0.79)},
    {"fit": FIT.model_copy(update={"harness_id": "foreign-harness"})},
    {"fit": FIT.model_copy(update={"device_name": "RTX 3050 Laptop GPU"})},
])
def test_wrong_suite_metric_quality_harness_or_reference_is_not_passing_evidence(change):
    catalog = _catalog(_row(GROUP).model_copy(update=change))
    ranking = rank_models(catalog, _hardware(), scope="ask")
    assert not ranking.options
    assert [issue.code for issue in ranking.issues] == ["no_evidence"]


@pytest.mark.parametrize("fit", [
    FIT.model_copy(update={"peak_vram_bytes": CAP + 1}),
    FIT.model_copy(update={"peak_vram_bytes": 0}),
    FIT.model_copy(update={"fully_on_gpu": False}),
])
def test_group_requires_positive_measured_full_gpu_peak_within_decimal_cap(fit):
    catalog = _catalog(_row(GROUP, fit=fit), *_ingest(peak=1))
    ranking = rank_models(catalog, _hardware(_gpu(total=2 * CAP, free=2 * CAP)), scope="ask")
    assert not ranking.options
    assert [issue.code for issue in ranking.issues] == ["no_compatible_fit"]


def test_solo_evidence_cannot_prove_group_and_group_peak_need_not_equal_sum_of_solos():
    solo = (
        *_ingest(peak=CAP), _solo("reranker", "rank"), _solo("answer", "ans"),
    )
    assert [issue.code for issue in select_models(_catalog(*solo), _hardware()).issues] == [
        "no_evidence",
    ]
    result = select_models(_catalog(*solo, _row(GROUP)), _hardware())
    assert result.selection is not None
    assert result.selection.ask == GROUP
    assert result.issues == ()


def test_group_checks_free_vram_ram_and_compute_for_every_profile_on_one_gpu():
    exact = GROUP.model_copy(update={"reranker_profile_id": "rank-demanding"})
    catalog = _catalog(_row(exact), extra=(
        _variant("demanding", ("reranker", "rank-demanding"), compute=(8, 7), ram=100),
    ))
    gpus = (
        _gpu("low-free", free=CAP - 1, compute=(9, 0)),
        _gpu("low-total", free=CAP - 1, total=CAP - 1, compute=(9, 0)),
        _gpu("low-compute", compute=(8, 6)),
        _gpu("unknown-compute", compute=None),
    )
    for hardware in (_hardware(*gpus), _hardware(_gpu(compute=(8, 7)), ram=99)):
        ranking = rank_models(catalog, hardware, scope="ask")
        assert not ranking.options
        assert [issue.code for issue in ranking.issues] == ["no_compatible_fit"]
    ranking = rank_models(catalog, _hardware(*gpus, _gpu("compatible", compute=(8, 7)), ram=100),
                          scope="ask")
    assert [option.gpu_uuid for option in ranking.options] == ["compatible"]


def test_lower_wer_then_elapsed_then_profile_then_gpu_uuid_order():
    best = _solo("audio", "aud", 0.1, ms=90)
    fast = _solo("audio", "aud-alt", 0.2, ms=10)
    slow_alt = _solo("audio", "aud-alt", 0.2, ms=20)
    slow = _solo("audio", "aud", 0.2, ms=20)
    below_floor = _solo("audio", "aud", 0.31, ms=1)
    ranking = rank_models(_catalog(slow_alt, below_floor, fast, slow, best),
                          _hardware(_gpu("z"), _gpu("a")), scope="audio")
    assert [(item.benchmark, item.gpu_uuid) for item in ranking.options] == [
        (row, uuid) for row in (best, fast, slow, slow_alt) for uuid in ("a", "z")
    ]
    assert ranking.issues == ()


def test_role_rules_enforce_wer_direction_and_minimum_extraction_recall():
    rules = dict(POLICY.solo_metrics)
    rules["audio"] = rules["audio"].model_copy(update={"direction": "higher"})
    policy = POLICY.model_copy(update={"solo_metrics": tuple(rules.items())})
    catalog = _catalog(_solo("audio", "aud"), _solo("extraction", "ext", 0.79), policy=policy)
    for scope in ("audio", "extraction"):
        assert [issue.code for issue in rank_models(catalog, _hardware(), scope=scope).issues] == [
            "no_evidence",
        ]


def test_support_check_needs_matched_positive_gain_and_own_fit():
    on_group = GROUP.model_copy(update={"support_check": True})
    on = _row(on_group, 0.95, sourcing=0.7)
    off = _row(GROUP, sourcing=0.6, fit=FIT.model_copy(update={"peak_vram_bytes": CAP + 1}))
    # Check-off need not be selectable; threshold equality and cap equality both pass.
    result = select_models(_catalog(on, off, *_ingest()), _hardware())
    assert result.selection is not None and result.selection.ask == on_group
    for mismatched_off in (
        None,
        off.model_copy(update={"sourcing_quality": None}),
        off.model_copy(update={"sourcing_quality": QualityScore(metric_id="other", value=0.6)}),
        off.model_copy(update={"sourcing_quality": QualityScore(metric_id="sourcing", value=0.65)}),
        off.model_copy(update={"sourcing_quality": QualityScore(metric_id="sourcing", value=0.7)}),
        off.model_copy(update={"sourcing_quality": QualityScore(metric_id="sourcing", value=0.8)}),
        off.model_copy(update={"fit": FIT.model_copy(update={"driver_version": "other"})}),
        off.model_copy(update={"workload": GROUP.model_copy(update={"embedding_profile_id": "emb-alt"})}),
        off.model_copy(update={"suite_id": "other"}),
    ):
        rows = (on,) if mismatched_off is None else (on, mismatched_off)
        rank = rank_models(_catalog(*rows), _hardware(), scope="ask")
        assert all(option.benchmark != on for option in rank.options), mismatched_off
    measured_off = off.model_copy(update={"fit": FIT})
    too_big_on = on.model_copy(update={"fit": off.fit})
    assert [option.benchmark for option in rank_models(
        _catalog(too_big_on, measured_off), _hardware(), scope="ask",
    ).options] == [measured_off]


def test_lower_sourcing_metric_and_check_off_tie_before_gpu_uuid():
    policy = POLICY.model_copy(update={"sourcing_metric": MetricRule(
        metric_id="sourcing", direction="lower", accepted_floor=0.5,
    )})
    off = _row(GROUP, sourcing=0.6)
    on = _row(GROUP.model_copy(update={"support_check": True}), sourcing=0.5)
    ranking = rank_models(_catalog(on, off, policy=policy),
                          _hardware(_gpu("z"), _gpu("a")), scope="ask")
    assert [(item.benchmark, item.gpu_uuid) for item in ranking.options] == [
        (off, "a"), (off, "z"), (on, "a"), (on, "z"),
    ]


@pytest.mark.parametrize(("tiny_score", "extraction"), [(0.90, "ext-tiny"), (0.89, "ext")])
def test_selection_uses_answer_model_for_summary_and_allows_smaller_extractor_only_at_parity(
    tiny_score, extraction,
):
    catalog = _catalog(
        *_ingest(), _row(GROUP), _solo("extraction", "ext-tiny", tiny_score, ms=1),
        _solo("extraction", "ext-big", 1.0, ms=1), _solo("summarizer", "sum-big", 1.0, ms=1),
    )
    result = select_models(catalog, _hardware())
    assert result.selection is not None and result.issues == ()
    assert [(choice.role, choice.profile_id) for choice in result.selection.ingest] == [
        ("audio", "aud"), ("image", "img"), ("extraction", extraction),
        ("summarizer", "sum"), ("embedding", "emb"),
    ]


def test_d37_needs_comparable_baseline_but_it_need_not_fit_target():
    rows = tuple(row for row in _ingest() if row.workload.role != "extraction")
    tiny = _solo("extraction", "ext-tiny", 0.9)
    baseline = _solo("extraction", "ext", fit=FIT.model_copy(update={"peak_vram_bytes": CAP + 1}))
    for bad_baseline in ((), (baseline.model_copy(update={"suite_id": "other"}),)):
        result = select_models(_catalog(*rows, _row(GROUP), tiny, *bad_baseline), _hardware())
        assert result.selection is None
        assert {(issue.code, issue.role) for issue in result.issues} == {
            ("no_complete_plan", None), ("no_evidence", "extraction"),
        }
    result = select_models(_catalog(*rows, _row(GROUP), tiny, baseline), _hardware())
    assert result.selection is not None
    assert result.selection.ingest[2].profile_id == "ext-tiny"


def test_group_needs_indexing_evidence_for_exact_embedding_profile():
    rows = tuple(row for row in _ingest() if row.workload.role != "embedding")
    catalog = _catalog(*rows, _row(GROUP), _solo("embedding", "emb-alt"))
    assert rank_models(catalog, _hardware(), scope="ask").options
    result = select_models(catalog, _hardware())
    assert result.selection is None
    assert {(issue.code, issue.role) for issue in result.issues} == {
        ("no_complete_plan", None), ("no_evidence", "embedding"),
    }


def test_select_skips_better_ask_rows_that_cannot_complete_on_their_gpu():
    top = _row(GROUP, 0.99)
    missing_summary = _row(GROUP.model_copy(update={"answer_profile_id": "ans-big"}), 0.98,
                           fit=FIT.model_copy(update={"peak_vram_bytes": 100}))
    fallback = _row(GROUP.model_copy(update={"embedding_profile_id": "emb-alt"}), 0.91,
                    fit=missing_summary.fit)
    emb_alt = _solo("embedding", "emb-alt", fit=missing_summary.fit)
    gpus = _hardware(_gpu("ram-room", compute=(8, 0)), _gpu("compute-room", free=100))
    catalog = _catalog(*_ingest(), top, missing_summary, fallback, emb_alt, audio_compute=(8, 6))
    selection = select_models(catalog, gpus)
    assert selection.selection is not None
    assert selection.selection.ask == fallback.workload
    assert selection.selection.gpu_uuid == "compute-room"
    assert selection.selection.ingest[-1].profile_id == "emb-alt"
    assert selection.issues == ()
    absent = select_models(_catalog(*_ingest(), top, audio_compute=(8, 6)), gpus)
    assert absent.selection is None
    assert {(issue.code, issue.role) for issue in absent.issues} == {
        ("no_complete_plan", None), ("no_compatible_fit", "audio"),
    }


def test_ask_ties_break_on_elapsed_then_profile_ids_then_gpu_uuid():
    best = _row(GROUP, 0.95, ms=50)
    fast = _row(GROUP.model_copy(update={"embedding_profile_id": "emb-alt"}), 0.9, ms=5)
    by_id = _row(GROUP.model_copy(update={"answer_profile_id": "ans-big"}), 0.9, ms=10)
    tied = _row(GROUP, 0.9, ms=10)
    ranking = rank_models(_catalog(tied, by_id, fast, best),
                          _hardware(_gpu("b"), _gpu("a")), scope="ask")
    # ("emb", "rank", "ans") < ("emb", "rank", "ans-big") lexicographically.
    assert [(item.benchmark, item.gpu_uuid) for item in ranking.options] == [
        (row, uuid) for row in (best, fast, tied, by_id) for uuid in ("a", "b")
    ]


def test_plan_never_splits_ask_and_ingest_across_gpus():
    group = GROUP.model_copy(update={"reranker_profile_id": "rank-demanding"})
    demanding = _variant("demanding", ("reranker", "rank-demanding"), compute=(8, 7))
    catalog = _catalog(_row(group, fit=FIT.model_copy(update={"peak_vram_bytes": 100})),
                       *_ingest(peak=CAP), extra=(demanding,))
    ask_only = _gpu("ask-only", free=100, compute=(8, 7))  # ingest peaks exceed its free VRAM
    ingest_only = _gpu("ingest-only", compute=(8, 6))  # the group needs compute 8.7
    hardware = _hardware(ask_only, ingest_only)
    assert [o.gpu_uuid for o in rank_models(catalog, hardware, scope="ask").options] == [
        "ask-only",
    ]
    assert [o.gpu_uuid for o in rank_models(catalog, hardware, scope="audio").options] == [
        "ingest-only",
    ]
    result = select_models(catalog, hardware)
    assert result.selection is None
    assert {(i.code, i.role) for i in result.issues} == {
        ("no_complete_plan", None), *((("no_compatible_fit", role) for role in INGEST_ROLES)),
    }
    result = select_models(catalog, _hardware(ask_only, ingest_only, _gpu("both", compute=(8, 7))))
    assert result.selection is not None and result.selection.gpu_uuid == "both"


def test_summarizer_must_use_answer_model_even_if_another_model_scores_better():
    rows = tuple(row for row in _ingest() if row.workload.role != "summarizer")
    catalog = _catalog(*rows, _row(GROUP), _solo("summarizer", "sum-big", 1.0))
    assert [o.benchmark.workload.profile_id for o in
            rank_models(catalog, _hardware(), scope="summarizer").options] == ["sum-big"]
    result = select_models(catalog, _hardware())
    assert result.selection is None
    assert {(issue.code, issue.role) for issue in result.issues} == {
        ("no_complete_plan", None), ("no_evidence", "summarizer"),
    }
    # Measured answer-model summary evidence that does not fit is a fit issue.
    too_big = _solo("summarizer", "sum", fit=FIT.model_copy(update={"fully_on_gpu": False}))
    result = select_models(_catalog(*rows, _row(GROUP), too_big), _hardware())
    assert {(issue.code, issue.role) for issue in result.issues} == {
        ("no_complete_plan", None), ("no_compatible_fit", "summarizer"),
    }


def test_select_reports_ask_fit_and_missing_evidence_separately():
    over_cap = FIT.model_copy(update={"peak_vram_bytes": CAP + 1})
    catalog = _catalog(*_ingest(), _row(GROUP, fit=over_cap))
    result = select_models(catalog, _hardware(_gpu(free=2 * CAP, total=2 * CAP)))
    assert result.selection is None
    assert [(issue.code, issue.role) for issue in result.issues] == [
        ("no_compatible_fit", "answer"),
    ]
    result = select_models(_catalog(*_ingest()), _hardware())
    assert [(issue.code, issue.role) for issue in result.issues] == [("no_evidence", "answer")]


def test_complete_selection_shape_and_purity(monkeypatch):
    import builtins
    import os
    import socket
    import subprocess

    def forbidden(*args, **kwargs):
        raise AssertionError(f"selection performed I/O: {args!r}")

    catalog = _catalog(*_ingest(), _row(GROUP))
    hardware = _hardware()
    for target, name in ((builtins, "open"), (socket, "socket"), (subprocess, "Popen"),
                         (os, "getenv"), (os, "listdir"), (os, "stat")):
        monkeypatch.setattr(target, name, forbidden)
    result = select_models(catalog, hardware)
    rankings = [rank_models(catalog, hardware, scope=scope) for scope in (*INGEST_ROLES, "ask")]
    monkeypatch.undo()
    assert result.issues == () and result.selection is not None
    assert result.selection.gpu_uuid == "gpu"
    assert result.selection.ask == GROUP
    assert [(c.role, c.profile_id) for c in result.selection.ingest] == [
        ("audio", "aud"), ("image", "img"), ("extraction", "ext"), ("summarizer", "sum"),
        ("embedding", "emb"),
    ]
    assert all(ranking.options and not ranking.issues for ranking in rankings)


@pytest.mark.parametrize("scope", ["answer", "reranker", "bogus"])
def test_rank_scope_rejects_group_member_roles_and_unknown_scopes(scope):
    catalog = _catalog(_solo("reranker", "rank"), _solo("answer", "ans"), _row(GROUP))
    with pytest.raises(ValueError, match="rank scope"):
        rank_models(catalog, _hardware(), scope=scope)

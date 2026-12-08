"""CAT-3: comparable evidence, fit gates and pure model selection on synthetic typed data.

Every record here is synthetic; nothing is real benchmark evidence.
"""

import socket
import subprocess

import pytest

from archivist import catalog as cat

from .conftest import (
    CAP, INGEST, changed, equal, gpu, group, hardware, measured, model, profile, rule, solo,
)


BASE_PLAN = (
    "GPU-z",
    (("audio", "audio"), ("image", "image"), ("extraction", "extract"),
     ("summarizer", "summarize"), ("embedding", "embed")),
    ("embed", "rank", "answer", False),
)


# ---------------------------------------------------------------- helpers

def key(workload):
    if isinstance(workload, cat.Solo):
        return workload.profile_id
    return (workload.embedding_profile_id, workload.reranker_profile_id,
            workload.answer_profile_id, workload.support_check)


def ranked(rankings):
    """Readable summary of Rankings: ((gpu_uuid, workload key), ...)."""
    return tuple((option.gpu_uuid, key(option.benchmark.workload)) for option in rankings.options)


def plan(result):
    """Readable summary of a SelectionResult's selection, or None."""
    chosen = result.selection
    if chosen is None:
        return None
    return (chosen.gpu_uuid, tuple((c.role, c.profile_id) for c in chosen.ingest), key(chosen.ask))


def codes(result):
    return {issue.code for issue in result.issues}


def issue_pairs(result):
    return {(issue.code, issue.role) for issue in result.issues}


def rebuild(catalog, *, models=(), profiles=(), add=(), drop=(), replace=(), policy=None):
    """New validated Catalog: drop benchmarks by workload, replace profiles by id, add rows."""
    replaced = {p.id: p for p in replace}
    benchmarks = tuple(b for b in catalog.benchmarks if b.workload not in drop) + tuple(add)
    return cat.Catalog(
        models=catalog.models + tuple(models),
        profiles=tuple(replaced.get(p.id, p) for p in catalog.profiles) + tuple(profiles),
        benchmarks=benchmarks,
        policy=catalog.policy if policy is None else policy,
    )


def swap(catalog, workload, benchmark):
    return rebuild(catalog, drop=(workload,), add=(benchmark,))


def refit(benchmark, **fit_updates):
    return changed(benchmark, fit=changed(benchmark.fit, **fit_updates))


def find(catalog, workload):
    return next(b for b in catalog.benchmarks if b.workload == workload)


def select(catalog, hw):
    result = cat.select_models(catalog, hw)
    equal(("select_models type", catalog, hw), True, isinstance(result, cat.SelectionResult))
    return result


def rank(catalog, hw, scope):
    result = cat.rank_models(catalog, hw, scope=scope)
    equal(("rank_models type", scope, catalog, hw), True, isinstance(result, cat.Rankings))
    return result


def expect_no_plan(context, result, *, code=None, role="any", any_of=None):
    """Selection must be None, with typed issues carrying the expected code (and role)."""
    equal(context, None, plan(result))
    equal(context, True, len(result.issues) > 0 and all(
        isinstance(issue, cat.SelectionIssue) for issue in result.issues))
    if code is not None:
        if role == "any":
            equal(context, True, code in codes(result) or ("issues", result.issues))
        else:
            equal(context, True, (code, role) in issue_pairs(result) or ("issues", result.issues))
    if any_of is not None:
        equal((context, "one of", any_of), True, bool(codes(result) & set(any_of)) or ("issues", result.issues))


@pytest.fixture
def base(scenario):
    return scenario.catalog


@pytest.fixture
def hw(scenario):
    return scenario.hardware


# ---------------------------------------------------------------- baseline

def test_baseline_selects_complete_plan_in_ingest_order(base, hw):
    result = select(base, hw)
    equal(("baseline", base, hw), BASE_PLAN, plan(result))
    chosen = result.selection
    equal("selection types", (True, True, True), (
        isinstance(chosen, cat.Selection),
        isinstance(chosen.ask, cat.AnswerGroup),
        all(isinstance(c, cat.RoleChoice) for c in chosen.ingest),
    ))
    equal("ingest role order", INGEST, tuple(c.role for c in chosen.ingest))


def test_selection_is_pure_and_repeatable(base, hw, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError(f"selection must not use network/subprocess: {args!r}")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    before = (base.model_dump(), hw.model_dump())
    first, second = select(base, hw), select(base, hw)
    equal("repeat select_models", first, second)
    equal("inputs unchanged", before, (base.model_dump(), hw.model_dump()))
    equal("repeat rank_models", rank(base, hw, "ask"), rank(base, hw, "ask"))


@pytest.mark.parametrize("scope", ["answer", "reranker", "bogus"])
def test_rank_scope_excludes_group_member_roles(base, hw, scope):
    try:
        actual = cat.rank_models(base, hw, scope=scope)
    except (ValueError, TypeError):
        return
    equal(("rank_models scope", scope), "ValueError/ValidationError for invalid RankScope", actual)


# ---------------------------------------------------------------- comparable evidence

NONCOMPARABLE = {
    "suite": lambda b: changed(b, suite_id="card-leaderboard"),
    "metric": lambda b: changed(b, quality=cat.QualityScore(metric_id="cer", value=b.quality.value)),
    "harness": lambda b: refit(b, harness_id="vendor-estimate"),
    "device": lambda b: refit(b, device_name="NVIDIA GeForce RTX 3050 Laptop GPU"),
}


def _audio_rival(scenario, transform):
    """A second audio profile whose evidence is better but noncomparable."""
    rival_model = model("audio-rival", "audio")
    rival_profile = profile("audio-rival", rival_model, "audio")
    row = transform(measured(solo("audio", "audio-rival"), value=0.0625, elapsed=10))
    return rebuild(scenario.catalog, models=(rival_model,), profiles=(rival_profile,), add=(row,))


@pytest.mark.parametrize("field", sorted(NONCOMPARABLE))
def test_noncomparable_rival_never_competes(scenario, hw, field):
    catalog = _audio_rival(scenario, NONCOMPARABLE[field])
    context = ("audio rival with noncomparable", field, find(catalog, solo("audio", "audio-rival")))
    equal(context, (("GPU-z", "audio"),), ranked(rank(catalog, hw, "audio")))
    equal(context, BASE_PLAN, plan(select(catalog, hw)))


def test_comparable_rival_with_better_wer_wins(scenario, hw):
    catalog = _audio_rival(scenario, lambda b: b)
    equal("comparable rival, wer 0.0625 vs 0.25", (("GPU-z", "audio-rival"), ("GPU-z", "audio")),
          ranked(rank(catalog, hw, "audio")))
    expected = (BASE_PLAN[0], (("audio", "audio-rival"),) + BASE_PLAN[1][1:], BASE_PLAN[2])
    equal("comparable rival selection", expected, plan(select(catalog, hw)))


@pytest.mark.parametrize("field", sorted(NONCOMPARABLE))
def test_only_noncomparable_evidence_is_no_evidence(base, hw, field):
    row = NONCOMPARABLE[field](find(base, solo("audio", "audio")))
    catalog = swap(base, solo("audio", "audio"), row)
    context = ("only audio evidence is noncomparable", field, row)
    equal(context, (), ranked(rank(catalog, hw, "audio")))
    expect_no_plan(context, select(catalog, hw), code="no_evidence", role="audio")


@pytest.mark.parametrize("field", sorted(NONCOMPARABLE))
def test_noncomparable_group_run_is_not_ask_evidence(base, hw, field):
    row = NONCOMPARABLE[field](find(base, group()))
    catalog = swap(base, group(), row)
    context = ("only group run is noncomparable", field, row)
    equal(context, (), ranked(rank(catalog, hw, "ask")))
    expect_no_plan(context, select(catalog, hw), code="no_evidence")


def test_extraction_below_accepted_floor_is_not_passing(base, hw):
    row = changed(find(base, solo("extraction", "extract")),
                  quality=cat.QualityScore(metric_id="recall", value=0.75))
    catalog = swap(base, solo("extraction", "extract"), row)
    context = ("extraction recall 0.75 under floor 0.8", row)
    equal(context, (), ranked(rank(catalog, hw, "extraction")))
    expect_no_plan(context, select(catalog, hw))


def test_audio_above_lower_is_better_ceiling_is_not_passing(base, hw):
    policy = changed(base.policy, solo_metrics=tuple(
        (role, rule("wer", "lower", 0.2) if role == "audio" else metric)
        for role, metric in base.policy.solo_metrics))
    catalog = rebuild(base, policy=policy)
    context = ("audio wer 0.25 above max 0.2", policy)
    equal(context, (), ranked(rank(catalog, hw, "audio")))
    expect_no_plan(context, select(catalog, hw))


def test_not_fully_on_gpu_is_not_passing_evidence(base, hw):
    row = refit(find(base, solo("audio", "audio")), fully_on_gpu=False)
    catalog = swap(base, solo("audio", "audio"), row)
    context = ("audio partially offloaded", row)
    equal(context, (), ranked(rank(catalog, hw, "audio")))
    expect_no_plan(context, select(catalog, hw), any_of=("no_evidence", "no_compatible_fit"))


def test_group_not_fully_on_gpu_is_not_passing_evidence(base, hw):
    row = refit(find(base, group()), fully_on_gpu=False)
    catalog = swap(base, group(), row)
    context = ("ask group partially offloaded", row)
    equal(context, (), ranked(rank(catalog, hw, "ask")))
    expect_no_plan(context, select(catalog, hw), any_of=("no_evidence", "no_compatible_fit"))


# ---------------------------------------------------------------- fit gates

@pytest.mark.parametrize("peak,fits", [(CAP - 1, True), (CAP, True), (CAP + 1, False)])
def test_inclusive_decimal_4gb_cap_for_solo(base, peak, fits):
    hw = hardware(gpu(total=8_000_000_000, free=8_000_000_000))
    row = refit(find(base, solo("audio", "audio")), peak_vram_bytes=peak)
    catalog = swap(base, solo("audio", "audio"), row)
    context = ("audio peak", peak, "cap", CAP, "free/total 8e9")
    equal(context, (("GPU-z", "audio"),) if fits else (), ranked(rank(catalog, hw, "audio")))
    if fits:
        equal(context, BASE_PLAN, plan(select(catalog, hw)))
    else:
        expect_no_plan(context, select(catalog, hw), code="no_compatible_fit", role="audio")


@pytest.mark.parametrize("peak,fits", [(CAP, True), (CAP + 1, False)])
def test_inclusive_decimal_4gb_cap_for_group(base, peak, fits):
    hw = hardware(gpu(total=8_000_000_000, free=8_000_000_000))
    catalog = swap(base, group(), measured(group(), peak=peak))
    context = ("ask group peak", peak, "cap", CAP, "free/total 8e9")
    equal(context, (("GPU-z", BASE_PLAN[2]),) if fits else (), ranked(rank(catalog, hw, "ask")))
    if fits:
        equal(context, BASE_PLAN, plan(select(catalog, hw)))
    else:
        expect_no_plan(context, select(catalog, hw), code="no_compatible_fit")


@pytest.mark.parametrize("total,free,fits", [
    (8_000_000_000, CAP, True),          # free exactly the group peak
    (8_000_000_000, CAP - 1, False),     # free one byte short
    (CAP, CAP, True),                    # total exactly the peak
    (CAP - 1, CAP - 1, False),           # total one byte short
])
def test_free_and_total_vram_must_cover_measured_peak(base, total, free, fits):
    hw = hardware(gpu(total=total, free=free))
    context = ("group peak", CAP, "gpu total/free", total, free)
    equal(context, (("GPU-z", BASE_PLAN[2]),) if fits else (), ranked(rank(base, hw, "ask")))
    if fits:
        equal(context, BASE_PLAN, plan(select(base, hw)))
    else:
        expect_no_plan(context, select(base, hw), code="no_compatible_fit")


def test_free_vram_is_checked_per_solo_workload(base):
    hw = hardware(gpu(total=8_000_000_000, free=1_599_999_999))
    context = ("solo peaks 1.6e9 > free", hw)
    equal(context, (), ranked(rank(base, hw, "image")))
    expect_no_plan(context, select(base, hw), code="no_compatible_fit")


@pytest.mark.parametrize("ram,fits", [(8_000_000_000, True), (8_000_000_001, False)])
def test_system_ram_requirement(scenario, ram, fits):
    audio = changed(scenario.by_id["audio"], min_system_ram_bytes=ram)
    catalog = rebuild(scenario.catalog, replace=(audio,))
    hw = scenario.hardware
    context = ("audio min_system_ram_bytes", ram, "host RAM", hw.total_ram_bytes)
    equal(context, (("GPU-z", "audio"),) if fits else (), ranked(rank(catalog, hw, "audio")))
    if fits:
        equal(context, BASE_PLAN, plan(select(catalog, hw)))
    else:
        expect_no_plan(context, select(catalog, hw), code="no_compatible_fit", role="audio")


def test_cuda_compute_requirement(base):
    hw = hardware(gpu(compute=(7, 5)))
    context = ("profiles need compute (8, 0); gpu has (7, 5)", hw)
    equal(context, (), ranked(rank(base, hw, "audio")))
    expect_no_plan(context, select(base, hw), code="no_compatible_fit")


def test_no_fit_split_across_two_gpus(base):
    hw = hardware(gpu("GPU-a", total=8_000_000_000, free=2_000_000_000),
                  gpu("GPU-z", total=8_000_000_000, free=2_000_000_000))
    context = ("group peak 4e9 vs two GPUs with 2e9 free each", hw)
    equal(context, (), ranked(rank(base, hw, "ask")))
    expect_no_plan(context, select(base, hw), code="no_compatible_fit")


# ---------------------------------------------------------------- hardware status

@pytest.mark.parametrize("status,code", [
    ("no_device", "unsupported_hardware"), ("unavailable", "probe_unavailable"),
])
def test_hardware_status_is_reported_as_typed_issue(base, status, code):
    hw = cat.HardwareInfo(
        nvidia_status=status, nvidia_detail="synthetic diagnostic", driver_version=None,
        gpus=(), total_ram_bytes=8_000_000_000, logical_cpus=8,
    )
    context = ("hardware", status)
    expect_no_plan(context, select(base, hw), code=code)
    rankings = rank(base, hw, "audio")
    equal(context, (), ranked(rankings))
    equal(context, True, code in {i.code for i in rankings.issues} or ("issues", rankings.issues))


def test_empty_evidence_is_no_evidence_not_failure(base, hw):
    catalog = rebuild(base, drop=tuple(b.workload for b in base.benchmarks))
    context = ("catalog without benchmarks",)
    expect_no_plan(context, select(catalog, hw), code="no_evidence")
    equal(context, (), ranked(rank(catalog, hw, "ask")))
    equal(context, (), ranked(rank(catalog, hw, "embedding")))


@pytest.mark.parametrize("role,profile_id", [
    ("audio", "audio"), ("image", "image"), ("extraction", "extract"),
    ("summarizer", "summarize"), ("embedding", "embed"),
])
def test_missing_ingest_evidence_means_no_half_plan(base, hw, role, profile_id):
    catalog = rebuild(base, drop=(solo(role, profile_id),))
    context = ("drop solo evidence", role, profile_id)
    expect_no_plan(context, select(catalog, hw), code="no_evidence", role=role)


# ---------------------------------------------------------------- ask group gate (D76)

def _with_member_solo_runs(base, *, embed_peak, member_peak, keep_group):
    roles = INGEST + ("reranker", "answer")
    policy = changed(
        base.policy,
        solo_suite_ids=tuple((r, f"{r}-suite") for r in roles),
        solo_metrics=base.policy.solo_metrics + (
            ("reranker", rule("accuracy")), ("answer", rule("accuracy"))),
    )
    embed = refit(find(base, solo("embedding", "embed")), peak_vram_bytes=embed_peak)
    return rebuild(
        base, policy=policy,
        drop=(solo("embedding", "embed"),) + (() if keep_group else (group(),)),
        add=(embed,
             measured(solo("reranker", "rank"), peak=member_peak),
             measured(solo("answer", "answer"), peak=member_peak)),
    )


def test_standalone_peaks_under_budget_do_not_make_a_group(base, hw):
    catalog = _with_member_solo_runs(base, embed_peak=600_000_000, member_peak=1_000_000_000,
                                     keep_group=False)
    context = ("standalone peaks 0.6e9 + 1e9 + 1e9 < 4e9; no simultaneous group run",)
    equal(context, (), ranked(rank(catalog, hw, "ask")))
    expect_no_plan(context, select(catalog, hw), code="no_evidence")


def test_large_standalone_sum_does_not_rule_out_passing_group_run(base):
    hw = hardware(gpu(total=8_000_000_000, free=8_000_000_000))
    catalog = _with_member_solo_runs(base, embed_peak=3_000_000_000, member_peak=3_000_000_000,
                                     keep_group=True)
    catalog = swap(catalog, group(), measured(group(), peak=3_900_000_000))
    context = ("standalone peaks 3e9 x3 but simultaneous group run 3.9e9",)
    equal(context, (("GPU-z", BASE_PLAN[2]),), ranked(rank(catalog, hw, "ask")))
    equal(context, BASE_PLAN, plan(select(catalog, hw)))


def test_group_run_must_match_exact_workload(scenario, hw):
    other_model = model("rank-b-model", "reranker")
    other = profile("rank-b", other_model, "reranker")
    catalog = rebuild(scenario.catalog, models=(other_model,), profiles=(other,),
                      drop=(group(),), add=(measured(group(reranker="rank-b"), peak=CAP),))
    context = ("only group run uses reranker rank-b",)
    equal(context, (("GPU-z", ("embed", "rank-b", "answer", False)),), ranked(rank(catalog, hw, "ask")))
    equal(context, (BASE_PLAN[0], BASE_PLAN[1], ("embed", "rank-b", "answer", False)),
          plan(select(catalog, hw)))


def test_shared_embedding_needs_solo_indexing_and_group_run(base, hw):
    catalog = rebuild(base, drop=(solo("embedding", "embed"),))
    context = ("group run present, embedding solo indexing run absent",)
    expect_no_plan(context, select(catalog, hw), code="no_evidence", role="embedding")


def test_ingest_embedding_is_the_groups_embedding(scenario, hw):
    better_model = model("embed-b-model", "embedding")
    better = profile("embed-b", better_model, "embedding")
    catalog = rebuild(scenario.catalog, models=(better_model,), profiles=(better,),
                      add=(measured(solo("embedding", "embed-b"), value=0.99, elapsed=1),))
    context = ("embed-b has better solo indexing evidence but no group run",)
    equal(context, BASE_PLAN, plan(select(catalog, hw)))


# ---------------------------------------------------------------- D77 support check

def _paired(base, *, off_sourcing, on_sourcing, on_value=0.875, off_peak=3_000_000_000,
            on_peak=3_500_000_000, include_off=True, on_metric="sourcing", off_suite="ask-suite"):
    off = measured(group(), peak=off_peak, sourcing=off_sourcing)
    off = changed(off, suite_id=off_suite)
    on = measured(group(check=True), value=on_value, peak=on_peak, sourcing=on_sourcing)
    if on_sourcing is not None and on_metric != "sourcing":
        on = changed(on, sourcing_quality=cat.QualityScore(metric_id=on_metric, value=on_sourcing))
    return rebuild(base, drop=(group(),), add=((off,) if include_off else ()) + (on,))


ON = ("embed", "rank", "answer", True)
OFF = ("embed", "rank", "answer", False)


@pytest.mark.parametrize("label,options,on_eligible", [
    ("gain equals threshold 0.125", dict(off_sourcing=0.5, on_sourcing=0.625), True),
    ("gain above threshold", dict(off_sourcing=0.5, on_sourcing=0.75), True),
    ("gain below threshold", dict(off_sourcing=0.5, on_sourcing=0.5625), False),
    ("equality", dict(off_sourcing=0.5, on_sourcing=0.5), False),
    ("regression", dict(off_sourcing=0.5, on_sourcing=0.375), False),
    ("check-on lacks sourcing", dict(off_sourcing=0.5, on_sourcing=None), False),
    ("check-off lacks sourcing", dict(off_sourcing=None, on_sourcing=0.75), False),
    ("check-on uses another sourcing metric",
     dict(off_sourcing=0.5, on_sourcing=0.75, on_metric="other"), False),
    ("check-on fails its own fit gate",
     dict(off_sourcing=0.5, on_sourcing=0.75, on_peak=CAP + 1), False),
])
def test_d77_paired_gain_rule(base, hw, label, options, on_eligible):
    catalog = _paired(base, on_value=0.9, **options)
    context = ("D77", label, options, "required gain", base.policy.required_sourcing_gain)
    order = ranked(rank(catalog, hw, "ask"))
    expected_order = (("GPU-z", ON), ("GPU-z", OFF)) if on_eligible else (("GPU-z", OFF),)
    equal(context, expected_order, order)
    equal(context, (BASE_PLAN[0], BASE_PLAN[1], ON if on_eligible else OFF), plan(select(catalog, hw)))


def test_d77_equality_is_off_even_with_zero_threshold(base, hw):
    policy = changed(base.policy, required_sourcing_gain=0.0)
    catalog = rebuild(_paired(base, off_sourcing=0.5, on_sourcing=0.5, on_value=0.9), policy=policy)
    context = ("D77 equal sourcing, required gain 0.0",)
    equal(context, (("GPU-z", OFF),), ranked(rank(catalog, hw, "ask")))
    equal(context, (BASE_PLAN[0], BASE_PLAN[1], OFF), plan(select(catalog, hw)))


def test_d77_without_check_off_evidence_is_off(base, hw):
    catalog = _paired(base, off_sourcing=0.5, on_sourcing=0.75, include_off=False)
    context = ("D77 check-on row with no matching check-off row",)
    equal(context, (), ranked(rank(catalog, hw, "ask")))
    expect_no_plan(context, select(catalog, hw), code="no_evidence")


def test_d77_check_off_from_another_suite_does_not_pair(base, hw):
    catalog = _paired(base, off_sourcing=0.5, on_sourcing=0.75, off_suite="other-suite")
    context = ("D77 check-off row from a different suite",)
    equal(context, (), ranked(rank(catalog, hw, "ask")))
    expect_no_plan(context, select(catalog, hw), code="no_evidence")


def test_d77_pairs_with_check_off_even_if_that_run_does_not_fit(base, hw):
    catalog = _paired(base, off_sourcing=0.5, on_sourcing=0.75, off_peak=CAP + 1, on_peak=CAP)
    context = ("D77 check-off peak over cap, check-on fits with sourcing gain 0.25",)
    equal(context, (("GPU-z", ON),), ranked(rank(catalog, hw, "ask")))
    equal(context, (BASE_PLAN[0], BASE_PLAN[1], ON), plan(select(catalog, hw)))


def test_d77_exact_tie_ranks_check_off_first(base, hw):
    catalog = _paired(base, off_sourcing=0.5, on_sourcing=0.75, on_value=0.875,
                      off_peak=3_000_000_000, on_peak=3_000_000_000)
    context = ("D77 eligible check-on ties check-off on quality and elapsed",)
    equal(context, (("GPU-z", OFF), ("GPU-z", ON)), ranked(rank(catalog, hw, "ask")))
    equal(context, (BASE_PLAN[0], BASE_PLAN[1], OFF), plan(select(catalog, hw)))


# ---------------------------------------------------------------- D37 extraction / S-5 summarizer

def _small_extractor(scenario, *, value, elapsed=50, keep_answer_run=True):
    small_model = model("small-model", "extraction", size=500_000_000)
    small = profile("small-extract", small_model, "extraction")
    return rebuild(
        scenario.catalog, models=(small_model,), profiles=(small,),
        drop=() if keep_answer_run else (solo("extraction", "extract"),),
        add=(measured(solo("extraction", "small-extract"), value=value, elapsed=elapsed),),
    )


@pytest.mark.parametrize("value,expected", [
    (0.9, "small-extract"),       # better than answer-model run (0.875)
    (0.875, "small-extract"),     # measured parity, faster
    (0.85, "extract"),            # above D93 floor and faster, but below parity
])
def test_d37_smaller_extractor_needs_parity_with_answer_model(scenario, hw, value, expected):
    catalog = _small_extractor(scenario, value=value)
    context = ("small extractor recall", value, "elapsed 50; answer-model recall 0.875 elapsed 100")
    result = select(catalog, hw)
    expected_plan = (BASE_PLAN[0], tuple(
        (role, expected if role == "extraction" else pid) for role, pid in BASE_PLAN[1]), BASE_PLAN[2])
    equal(context, expected_plan, plan(result))


def test_d37_no_blind_fallback_without_answer_model_extraction_run(scenario, hw):
    catalog = _small_extractor(scenario, value=0.95, keep_answer_run=False)
    context = ("small extractor 0.95, answer-model extraction run absent",)
    expect_no_plan(context, select(catalog, hw), code="no_evidence", role="extraction")


def test_summarizer_must_use_the_answer_model(scenario, hw):
    other_model = model("other-summary-model", "summarizer")
    other = profile("other-summarize", other_model, "summarizer")
    catalog = rebuild(scenario.catalog, models=(other_model,), profiles=(other,),
                      add=(measured(solo("summarizer", "other-summarize"), value=0.99, elapsed=1),))
    context = ("better summarizer on a different model",)
    equal(context, BASE_PLAN, plan(select(catalog, hw)))
    without = rebuild(catalog, drop=(solo("summarizer", "summarize"),))
    expect_no_plan(("only non-answer-model summarizer evidence",), select(without, hw),
                   code="no_evidence", role="summarizer")


# ---------------------------------------------------------------- ranking and tie-breaks

def test_image_ranking_quality_then_elapsed_then_profile_id(scenario, hw):
    extra_models, extra_profiles, rows = [], [], []
    for id_, value, elapsed in (("image-b", 0.9, 500), ("image-c", 0.875, 50), ("image-a", 0.875, 100)):
        descriptor = model(f"{id_}-model", "image")
        extra_models.append(descriptor)
        extra_profiles.append(profile(id_, descriptor, "image"))
        rows.append(measured(solo("image", id_), value=value, elapsed=elapsed))
    catalog = rebuild(scenario.catalog, models=extra_models, profiles=extra_profiles, add=rows)
    context = ("image (0.875,100) image-a (0.875,100) image-b (0.9,500) image-c (0.875,50)",)
    equal(context, tuple(("GPU-z", p) for p in ("image-b", "image-c", "image", "image-a")),
          ranked(rank(catalog, hw, "image")))
    result = select(catalog, hw)
    expected = (BASE_PLAN[0], tuple(
        (role, "image-b" if role == "image" else pid) for role, pid in BASE_PLAN[1]), BASE_PLAN[2])
    equal(context, expected, plan(result))


def test_audio_ranking_lower_wer_first(scenario, hw):
    descriptor = model("audio-b-model", "audio")
    catalog = rebuild(scenario.catalog, models=(descriptor,),
                      profiles=(profile("audio-b", descriptor, "audio"),),
                      add=(measured(solo("audio", "audio-b"), value=0.125, elapsed=900),))
    context = ("audio wer 0.25 elapsed 100 vs audio-b wer 0.125 elapsed 900",)
    equal(context, (("GPU-z", "audio-b"), ("GPU-z", "audio")), ranked(rank(catalog, hw, "audio")))


def test_gpu_uuid_is_last_tie_break_and_selection_uses_first(base):
    hw = hardware(gpu("GPU-z"), gpu("GPU-a"))
    context = ("two identical GPUs given in order GPU-z, GPU-a",)
    equal(context, (("GPU-a", "audio"), ("GPU-z", "audio")), ranked(rank(base, hw, "audio")))
    equal(context, (("GPU-a", OFF), ("GPU-z", OFF)), ranked(rank(base, hw, "ask")))
    equal(context, ("GPU-a",) + BASE_PLAN[1:], plan(select(base, hw)))


def _answer_variant(scenario):
    descriptor = next(m for m in scenario.catalog.models if m.id == "answer-model")
    return profile("answer-b", descriptor, "answer")


@pytest.mark.parametrize("b_value,b_elapsed,first", [
    (0.875, 100, "answer"),     # exact tie: lexicographic profile IDs
    (0.9, 100, "answer-b"),     # better quality
    (0.875, 50, "answer-b"),    # equal quality, faster
])
def test_ask_ranking_order(scenario, hw, b_value, b_elapsed, first):
    catalog = rebuild(scenario.catalog, profiles=(_answer_variant(scenario),),
                      add=(measured(group(answer="answer-b"), value=b_value, elapsed=b_elapsed, peak=CAP),))
    second = "answer-b" if first == "answer" else "answer"
    context = ("group answer (0.875,100) vs answer-b", b_value, b_elapsed)
    equal(context, (("GPU-z", ("embed", "rank", first, False)), ("GPU-z", ("embed", "rank", second, False))),
          ranked(rank(catalog, hw, "ask")))
    equal(context, (BASE_PLAN[0], BASE_PLAN[1], ("embed", "rank", first, False)), plan(select(catalog, hw)))


def test_group_whose_embedding_lacks_solo_run_is_skipped(scenario, hw):
    embed_model = model("embed-b-model", "embedding")
    embed_b = profile("embed-b", embed_model, "embedding")
    catalog = rebuild(scenario.catalog, models=(embed_model,), profiles=(embed_b,),
                      add=(measured(group(embedding="embed-b"), value=0.99, peak=CAP),))
    context = ("better group uses embed-b, which has no solo indexing run",)
    equal(context, BASE_PLAN, plan(select(catalog, hw)))


def test_first_ranked_group_without_complete_ingest_plan_is_skipped(scenario, hw):
    other_model = model("answer2-model", "answer", "extraction", "summarizer")
    answer2 = profile("answer2", other_model, "answer")
    catalog = rebuild(scenario.catalog, models=(other_model,), profiles=(answer2,),
                      add=(measured(group(answer="answer2"), value=0.99, peak=CAP),))
    top = ("embed", "rank", "answer2", False)
    context = ("top group's answer2-model has no extraction/summarizer evidence",)
    equal(context, (("GPU-z", top), ("GPU-z", OFF)), ranked(rank(catalog, hw, "ask")))
    equal(context, BASE_PLAN, plan(select(catalog, hw)))
    only = rebuild(catalog, drop=(group(),))
    expect_no_plan(("only the incomplete group remains",), select(only, hw), any_of=(
        "no_evidence", "no_complete_plan"))


def test_plan_must_live_on_one_gpu(scenario):
    audio = changed(scenario.by_id["audio"], min_cuda_compute=(9, 0))
    catalog = rebuild(scenario.catalog, replace=(audio,))
    split = hardware(gpu("GPU-a", total=8_000_000_000, free=2_000_000_000, compute=(9, 0)),
                     gpu("GPU-z", total=8_000_000_000, free=CAP, compute=(8, 9)))
    context = ("audio fits only GPU-a (compute 9.0), ask group fits only GPU-z (free 4e9)", split)
    equal(context, (("GPU-a", "audio"),), ranked(rank(catalog, split, "audio")))
    equal(context, (("GPU-z", OFF),), ranked(rank(catalog, split, "ask")))
    expect_no_plan(context, select(catalog, split), any_of=("no_complete_plan", "no_compatible_fit"))
    together = hardware(gpu("GPU-a", total=8_000_000_000, free=2_000_000_000, compute=(9, 0)),
                        gpu("GPU-z", total=8_000_000_000, free=CAP, compute=(9, 0)))
    equal(("GPU-z now compute 9.0", together), BASE_PLAN, plan(select(catalog, together)))

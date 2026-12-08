"""CAT-1: packaged catalog integrity and typed model boundaries."""

import pytest

from archivist import catalog as cat

from .conftest import artifact, changed, equal, group, invalid, measured, solo


def test_packaged_catalog_has_resolvable_unique_references():
    data = cat.load_catalog()
    equal("load_catalog()", True, isinstance(data, cat.Catalog))
    equal("catalog collections", (tuple, tuple, tuple), tuple(
        type(rows) for rows in (data.models, data.profiles, data.benchmarks)
    ))
    models = {row.id: row for row in data.models}
    profiles = {row.id: row for row in data.profiles}
    equal(tuple(row.id for row in data.models), len(data.models), len(models))
    equal(tuple(row.id for row in data.profiles), len(data.profiles), len(profiles))
    for row in data.profiles:
        equal(row, True, row.model_id in models)
        descriptor = models[row.model_id]
        equal(row, set(), {limit.role for limit in row.roles} - set(descriptor.roles))
        equal(row, set(), set(row.artifact_paths) - {a.path for a in descriptor.artifacts})
    for row in data.benchmarks:
        work = row.workload
        references = ((work.role, work.profile_id),) if isinstance(work, cat.Solo) else (
            ("embedding", work.embedding_profile_id), ("reranker", work.reranker_profile_id),
            ("answer", work.answer_profile_id),
        )
        for role, profile_id in references:
            equal(row, True, profile_id in profiles)
            equal(row, True, role in {limit.role for limit in profiles[profile_id].roles})


def test_catalog_records_are_frozen_and_tuples_are_not_coerced(scenario):
    descriptor = scenario.catalog.models[0]
    try:
        descriptor.label = "changed"
    except (ValueError, TypeError):
        equal(descriptor.id, descriptor.id, descriptor.label)
    else:
        equal(descriptor.id, "frozen-field validation failure", descriptor.label)
    invalid(cat.Catalog, **(dict(scenario.catalog) | {"models": list(scenario.catalog.models)}))
    invalid(cat.ModelDescriptor, **(dict(descriptor) | {"unexpected_key": True}))


@pytest.mark.parametrize("field,value", [
    ("size_bytes", "10"), ("size_bytes", True), ("size_bytes", 0),
    ("path", "../external.gguf"), ("path", "/external.gguf"), ("sha256", "sha256:bad"),
])
def test_artifact_rejects_invalid_manifest_fields(field, value):
    invalid(cat.Artifact, **(dict(artifact("valid.gguf", 10)) | {field: value}))


@pytest.mark.parametrize("case", [
    "duplicate_model", "duplicate_profile", "dangling_model", "undeclared_role",
    "missing_artifact", "conflicting_artifact", "dangling_solo", "wrong_group_role",
])
def test_catalog_rejects_inconsistent_relationships(scenario, case):
    base = scenario.catalog
    if case == "duplicate_model":
        updates = {"models": (*base.models, base.models[0])}
    elif case == "duplicate_profile":
        updates = {"profiles": (*base.profiles, base.profiles[0])}
    elif case == "dangling_model":
        updates = {"profiles": (changed(base.profiles[0], model_id="missing"), *base.profiles[1:])}
    elif case == "undeclared_role":
        updates = {"profiles": (changed(base.profiles[0], roles=scenario.by_id["image"].roles), *base.profiles[1:])}
    elif case == "missing_artifact":
        updates = {"profiles": (changed(base.profiles[0], artifact_paths=("missing.gguf",)), *base.profiles[1:])}
    elif case == "conflicting_artifact":
        original = base.models[0].artifacts[0]
        other = changed(base.models[1], artifacts=(changed(original, size_bytes=original.size_bytes + 1),))
        updates = {"models": (base.models[0], other, *base.models[2:]), "profiles": (
            base.profiles[0], changed(base.profiles[1], artifact_paths=(original.path,)), *base.profiles[2:],
        )}
    elif case == "dangling_solo":
        updates = {"benchmarks": (*base.benchmarks, measured(solo("audio", "missing")))}
    else:
        updates = {"benchmarks": (*base.benchmarks, measured(group(embedding="image")))}
    invalid(cat.Catalog, **(dict(base) | updates))


@pytest.mark.parametrize("invalid_score", [float("nan"), float("inf"), float("-inf"), "0.5"])
def test_scores_are_strict_and_finite(invalid_score):
    invalid(cat.QualityScore, metric_id="accuracy", value=invalid_score)


def test_token_budget_reserves_only_embedding_prefix(scenario):
    profile = scenario.by_id["embed"]
    equal(profile, 448, cat.chunk_token_budget(profile))
    limit = changed(profile.roles[0].limit, max_input=513, prefix_headroom_tokens=512)
    narrow = changed(profile, roles=(changed(profile.roles[0], limit=limit),))
    equal(narrow, 1, cat.chunk_token_budget(narrow))


@pytest.mark.parametrize("id_", ["audio", "answer"])
def test_token_budget_rejects_non_embedding_profile(scenario, id_):
    profile = scenario.by_id[id_]
    try:
        actual = cat.chunk_token_budget(profile)
    except ValueError:
        return
    except Exception as error:
        actual = error
    equal(profile, "ValueError (not an embedding profile)", actual)


@pytest.mark.parametrize("role,unit,maximum,headroom,output", [
    ("embedding", "tokens", 32, 0, None), ("embedding", "tokens", 32, 32, None),
    ("image", "tokens", 32, 1, 12), ("answer", "tokens", 32, 0, 0),
    ("audio", "tokens", 32, 0, None), ("embedding", "milliseconds", 32, 5, None),
])
def test_limits_reject_inconsistent_role_settings(role, unit, maximum, headroom, output):
    def record(*, role, **limit):
        return cat.RoleLimit(role=role, limit=cat.InputLimit(**limit))

    invalid(record, role=role, unit=unit, max_input=maximum,
            prefix_headroom_tokens=headroom, max_output_tokens=output)

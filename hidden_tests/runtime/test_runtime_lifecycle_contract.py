"""Black-box CAT-4 tests: only public catalog records and runtime entry points."""

from concurrent.futures import Future
from hashlib import sha256
from pathlib import Path
from threading import Event, Thread

import pytest
from archivist.catalog import (
    AnswerGroup,
    Artifact,
    Catalog,
    EvaluationPolicy,
    InputLimit,
    MetricRule,
    ModelDescriptor,
    Profile,
    RoleChoice,
    RoleLimit,
    Selection,
)
from archivist.runtime import ModelRuntimeError, RuntimeManager, VerifiedArtifact


def expect(case, expected, actual):
    assert actual == expected, f"input={case!r}; expected={expected!r}; actual={actual!r}"


def raises(case, expected, call):
    try:
        result = call()
    except Exception as exc:
        assert isinstance(exc, expected), (
            f"input={case!r}; expected={expected.__name__}; actual={exc!r}"
        )
        return exc
    pytest.fail(f"input={case!r}; expected={expected.__name__}; actual=returned {result!r}")


def borrow(context):
    with context() as view:
        return view


class FakeHandle:
    def __init__(self, backend, profile):
        self.backend = backend
        self.loaded_id = profile.id
        self.profile_id = backend.identities.get(profile.id, profile.id)
        self.roles = backend.roles.get(profile.id, tuple(entry.role for entry in profile.roles))

    def close(self):
        self.backend.events.append(("close", self.loaded_id))
        if self.loaded_id in self.backend.close_errors:
            raise OSError(f"fake close failed for {self.loaded_id}")


class FakeBackend:
    def __init__(self):
        self.events = []
        self.calls = []
        self.identities = {}
        self.roles = {}
        self.close_errors = set()
        self.load_errors = {}

    def load(self, profile, files, gpu_uuid):
        self.events.append(("load", profile.id))
        self.calls.append((profile, files, gpu_uuid))
        if profile.id in self.load_errors:
            raise self.load_errors[profile.id]
        return FakeHandle(self, profile)


def make_setup(*, shared_ask=False):
    def artifact(path):
        mock_bytes = path.encode()
        return Artifact(
            path=path,
            url=f"https://huggingface.co/example/model/resolve/{'a' * 40}/{path}",
            size_bytes=len(mock_bytes),
            sha256=f"sha256:{sha256(mock_bytes).hexdigest()}",
        )

    def model(id_, roles, paths, backend="llama_cpp"):
        return ModelDescriptor(
            id=id_, label=id_, roles=roles, backend=backend,
            license_id="MIT", license_url="https://opensource.org/license/mit",
            artifacts=tuple(artifact(path) for path in paths),
        )

    def profile(model_, id_, roles):
        limits = tuple(
            RoleLimit(role=role, limit=InputLimit(
                unit="milliseconds" if role == "audio" else "tokens",
                max_input=512,
                prefix_headroom_tokens=32 if role == "embedding" else 0,
                max_output_tokens=64 if role in {"extraction", "summarizer", "answer", "image"} else None,
            ))
            for role in roles
        )
        return Profile(
            id=id_, model_id=model_.id, runtime_id=f"fake-{model_.backend}", roles=limits,
            artifact_paths=tuple(item.path for item in model_.artifacts),
            min_system_ram_bytes=0, min_cuda_compute=None,
        )

    a = model("audio-weight", ("audio",), ("speech.bin",), "pywhispercpp")
    i = model("image-weight", ("image",), ("z-image.gguf", "a-projector.gguf"))
    e = model("embed-weight", ("embedding",), ("embed.gguf",))
    r = model("rank-weight", ("reranker",), ("rank.gguf",))
    general_roles = ("extraction", "summarizer", "answer")
    if shared_ask:
        general_roles += ("reranker",)
    g = model("general-weight", general_roles, ("general.gguf",))
    pool = (a, i, e, g) if shared_ask else (a, i, e, r, g)
    # Two profiles for one weight catch reuse by model ID rather than profile ID.
    profiles = (
        profile(a, "audio", a.roles), profile(i, "image", i.roles),
        profile(e, "embed", e.roles), profile(g, "general", g.roles),
        profile(g, "serve", ("reranker", "answer") if shared_ask else ("answer",)),
    )
    if not shared_ask:
        profiles += (profile(r, "rank", r.roles),)
    solo_roles = ("audio", "image", "extraction", "summarizer", "embedding")
    policy = EvaluationPolicy(
        solo_suite_ids=tuple((role, f"fake-{role}-suite") for role in solo_roles),
        answer_suite_id="fake-answer-suite",
        solo_metrics=tuple((role, MetricRule(
            metric_id="wer" if role == "audio" else "recall" if role == "extraction" else f"{role}-score",
            direction="lower" if role == "audio" else "higher",
            accepted_floor=0.8 if role == "extraction" else None,
        )) for role in solo_roles),
        answer_metric=MetricRule(metric_id="answer-score", direction="higher", accepted_floor=None),
        fit_harness_id="fake-fit",
        reference_device_name="NVIDIA GeForce RTX 4070 Laptop GPU",
        sourcing_metric=MetricRule(metric_id="sourcing-score", direction="higher", accepted_floor=None),
        required_sourcing_gain=0.01,
    )
    catalog = Catalog(models=pool, profiles=profiles, benchmarks=(), policy=policy)
    selection = Selection(
        gpu_uuid="GPU-fake-catalog-test",
        ingest=tuple(RoleChoice(role=role, profile_id=id_) for role, id_ in zip(
            solo_roles, ("audio", "image", "general", "general", "embed"), strict=True,
        )),
        ask=AnswerGroup(
            embedding_profile_id="embed", reranker_profile_id="serve" if shared_ask else "rank",
            answer_profile_id="serve", support_check=False,
        ),
    )
    # Deliberately nonexistent: with a fake backend the manager must not stat these.
    not_on_disk = Path(__file__).resolve().parents[2] / "tests" / "tmp" / "runtime-fake-absent"
    files = tuple(
        VerifiedArtifact(artifact=item, local_path=not_on_disk / item.path)
        for model_ in reversed(pool) for item in reversed(model_.artifacts)
    )
    return catalog, selection, FakeBackend(), files


def test_lifecycle_reuses_profiles_and_replaces_sets_without_overlap():
    catalog, sel, backend, files = make_setup()
    manager = RuntimeManager(catalog, sel, backend, files)
    expect("construct manager with nonexistent paths", [], backend.events)
    with manager.ingest("image") as image:
        expect("ingest image view roles", ("image",), image.roles)
        image_handle = image.handle("image")
        raises("request audio from image view", ModelRuntimeError, lambda: image.handle("audio"))
        expect("image handle identity", "image", image_handle.profile_id)
    raises("use expired image view", ModelRuntimeError, lambda: image.handle("image"))
    with manager.ingest("image") as again:
        expect("repeat image borrow", True, again.handle("image") is image_handle)
    image_profile = next(profile for profile in catalog.profiles if profile.id == "image")
    by_path = {file.artifact.path: file for file in files}
    expect("image args: profile, manifest order (not sorted), selected GPU", [(
        image_profile, (by_path["z-image.gguf"], by_path["a-projector.gguf"]), sel.gpu_uuid,
    )], backend.calls)
    with manager.ingest("extraction") as extraction:
        general = extraction.handle("extraction")
    with manager.ingest("summarizer") as summary:
        expect("another role with same profile", True, summary.handle("summarizer") is general)
        raises("profile roles do not widen view", ModelRuntimeError, lambda: summary.handle("extraction"))
    with manager.ask() as ask:
        roles = ("embedding", "reranker", "answer")
        expect("ask view roles", set(roles), set(ask.roles))
        expect("all ask profiles loaded before view", [
            ("load", "image"), ("close", "image"), ("load", "general"), ("close", "general"),
            ("load", "embed"), ("load", "rank"), ("load", "serve"),
        ], backend.events)
        handles = tuple(ask.handle(role) for role in roles)
        expect("answer profile distinct from ingest on same weight", "serve", handles[2].profile_id)
    with manager.ask() as again:
        expect("follow-up reuses all ask handles", handles, tuple(again.handle(role) for role in roles))
    with manager.ingest("embedding") as ingest_embed:
        expect("ask->ingest replaces even overlapping embedding", False, ingest_embed.handle("embedding") is handles[0])
    with manager.ask():
        pass
    manager.close()
    manager.close()
    expect("load/close ordering and double close", [
        ("load", "image"), ("close", "image"), ("load", "general"), ("close", "general"),
        ("load", "embed"), ("load", "rank"), ("load", "serve"),
        ("close", "serve"), ("close", "rank"), ("close", "embed"), ("load", "embed"),
        ("close", "embed"), ("load", "embed"), ("load", "rank"), ("load", "serve"),
        ("close", "serve"), ("close", "rank"), ("close", "embed"),
    ], backend.events)
    raises("ask after close", ModelRuntimeError, lambda: borrow(manager.ask))
    raises("ingest after close", ModelRuntimeError, lambda: borrow(lambda: manager.ingest("audio")))


def test_ask_loads_a_multi_role_profile_only_once():
    catalog, selection, backend, files = make_setup(shared_ask=True)
    manager = RuntimeManager(catalog, selection, backend, files)
    with manager.ask() as ask:
        expect("shared rank and answer profile", True, ask.handle("reranker") is ask.handle("answer"))
    manager.close()
    expect("shared ask profile loads/closes once", [
        ("load", "embed"), ("load", "serve"), ("close", "serve"), ("close", "embed"),
    ], backend.events)


@pytest.mark.parametrize("fault", ["missing-profile", "role-mismatch", "missing-file", "duplicate-file", "wrong-artifact"])
def test_invalid_runtime_inputs_fail_before_any_load(fault):
    catalog, selection, backend, files = make_setup()
    if fault in {"missing-profile", "role-mismatch"}:
        expected = ValueError
        bad = RoleChoice(role="audio", profile_id="not-in-catalog" if fault == "missing-profile" else "image")
        selection = Selection(gpu_uuid=selection.gpu_uuid, ingest=(bad, *selection.ingest[1:]), ask=selection.ask)
    else:
        expected = ModelRuntimeError
        target = next(file for file in files if file.artifact.path == "a-projector.gguf")
        if fault == "missing-file":
            files = tuple(file for file in files if file is not target)
        elif fault == "duplicate-file":
            files += (target,)
        else:
            artifact = Artifact(path=target.artifact.path, url=target.artifact.url,
                                size_bytes=target.artifact.size_bytes + 1, sha256=target.artifact.sha256)
            replacement = VerifiedArtifact(artifact=artifact, local_path=target.local_path)
            files = tuple(replacement if file is target else file for file in files)
    raises(fault, expected, lambda: RuntimeManager(catalog, selection, backend, files))
    expect(fault, [], backend.events)


@pytest.mark.parametrize("invalid", ["id", "missing-served-role", "extra-role"])
def test_rejects_and_closes_bad_handles_without_yielding(invalid):
    catalog, selection, backend, files = make_setup(shared_ask=True)
    manager = RuntimeManager(catalog, selection, backend, files)
    if invalid == "id":
        backend.identities["serve"] = "different-profile"
    elif invalid == "missing-served-role":
        backend.roles["serve"] = ("reranker",)
    else:
        backend.roles["serve"] = ("reranker", "answer", "audio")
    raises(invalid, ModelRuntimeError, lambda: borrow(manager.ask))
    expect(invalid, [
        ("load", "embed"), ("load", "serve"), ("close", "serve"), ("close", "embed"),
    ], backend.events)
    backend.identities.clear()
    backend.roles.clear()
    with manager.ask() as recovered:
        expect(f"recover after {invalid}", "serve", recovered.handle("answer").profile_id)
    expect(f"recover after {invalid}", [("load", "embed"), ("load", "serve")], backend.events[4:])
    manager.close()


def test_body_error_keeps_resident_and_load_error_cleans_partial_ask_for_retry():
    catalog, selection, backend, files = make_setup()
    manager = RuntimeManager(catalog, selection, backend, files)
    body_error = LookupError("inference in the caller failed")

    def caller():
        with manager.ingest("audio"):
            raise body_error

    expect("with-body exception propagates unchanged", body_error, raises("caller", LookupError, caller))
    with manager.ingest("audio"):
        pass
    raises("non-ingest reranker borrow", ModelRuntimeError, lambda: borrow(lambda: manager.ingest("reranker")))
    expect("with-body ERROR and unsupported ingest leave residents alone", [("load", "audio")], backend.events)
    load_error = OSError("synthetic third-load failure")
    backend.load_errors["serve"] = load_error
    observed = raises("third ask load fails", ModelRuntimeError, lambda: borrow(manager.ask))
    expect("typed wrapping of backend exception", load_error, observed.__cause__ or observed.__context__)
    expect("failed ask has no residents, cleans reverse load order", [
        ("load", "audio"), ("close", "audio"), ("load", "embed"), ("load", "rank"),
        ("load", "serve"), ("close", "rank"), ("close", "embed"),
    ], backend.events)
    backend.load_errors.clear()
    with manager.ask() as ask:
        expect("retry after clean rollback", "serve", ask.handle("answer").profile_id)
    expect("retry loads complete group afresh", [("load", "embed"), ("load", "rank"), ("load", "serve")], backend.events[7:])
    manager.close()


@pytest.mark.parametrize("failure_phase", ["rollback", "transition", "close"])
def test_cleanup_failure_attempts_entire_set_and_poisons_manager(failure_phase):
    catalog, selection, backend, files = make_setup()
    manager = RuntimeManager(catalog, selection, backend, files)
    if failure_phase == "rollback":
        backend.load_errors["serve"] = OSError("synthetic load failure")
        backend.close_errors.add("rank")
        operation = lambda: borrow(manager.ask)
        cleanup = [("close", "rank"), ("close", "embed")]
    else:
        borrow(manager.ask)
        backend.close_errors.add("serve")
        operation = (lambda: borrow(lambda: manager.ingest("audio"))) if failure_phase == "transition" else manager.close
        cleanup = [("close", "serve"), ("close", "rank"), ("close", "embed")]
    raises(failure_phase, ModelRuntimeError, operation)
    expected = [("load", "embed"), ("load", "rank"), ("load", "serve"), *cleanup]
    expect(failure_phase, expected, backend.events)
    raises(f"ask after {failure_phase} cleanup error", ModelRuntimeError, lambda: borrow(manager.ask))
    raises(f"ingest after {failure_phase} cleanup error", ModelRuntimeError, lambda: borrow(lambda: manager.ingest("audio")))
    expect(f"no load after {failure_phase} cleanup error", expected, backend.events)
    if failure_phase == "close":
        manager.close()
        expect("second close after failing shutdown", expected, backend.events)


def launch(call):
    result = Future()

    def run():
        try:
            result.set_result(call())
        except BaseException as exc:
            result.set_exception(exc)

    Thread(target=run, daemon=True).start()
    return result


def finish(case, result):
    try:
        return result.result(timeout=5)
    except Exception as exc:
        pytest.fail(f"input={case!r}; expected=worker finished without error; actual={exc!r}")


def test_nested_borrow_and_close_raise_without_deadlocking_or_changing_state():
    catalog, selection, backend, files = make_setup()
    manager = RuntimeManager(catalog, selection, backend, files)

    def single_thread():
        with manager.ingest("audio") as view:
            resident = view.handle("audio")
            raises("nested same role", ModelRuntimeError, lambda: borrow(lambda: manager.ingest("audio")))
            raises("nested different mode", ModelRuntimeError, lambda: borrow(manager.ask))
            raises("close from borrower", ModelRuntimeError, manager.close)
            expect("outer remains usable", resident, view.handle("audio"))
            expect("rejected nested operations have no lifecycle effects", [("load", "audio")], backend.events)
        manager.close()

    finish("same-thread nested borrow and close", launch(single_thread))


@pytest.mark.parametrize("second", ["same-profile", "different-mode"])
def test_other_thread_blocks_for_entire_view_borrow(second):
    catalog, selection, backend, files = make_setup()
    manager = RuntimeManager(catalog, selection, backend, files)
    attempting = Event()
    entered = Event()

    def concurrent_borrow():
        attempting.set()
        context = manager.ingest("audio") if second == "same-profile" else manager.ask()
        with context as view:
            entered.set()
            return view.handle("audio" if second == "same-profile" else "answer")

    with manager.ingest("audio") as active:
        original = active.handle("audio")
        future = launch(concurrent_borrow)
        expect(second, True, attempting.wait(timeout=5))
        expect(f"{second} while first borrow is active", False, entered.wait(timeout=0.2))
        expect(f"{second} hasn't touched residents while blocked", [("load", "audio")], backend.events)
    observed = finish(second, future)
    expect(f"{second} eventually gets a view", True, entered.is_set())
    if second == "same-profile":
        expect("serialized same profile reuses handle", original, observed)
    else:
        expect("serialized mode transition", [
            ("load", "audio"), ("close", "audio"), ("load", "embed"), ("load", "rank"), ("load", "serve"),
        ], backend.events)
    manager.close()

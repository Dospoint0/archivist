"""CPU-only regression coverage for the fixed CLI preset and reviewer ordering.

Index: test_complete_preset_and_admission, test_matches_benchmark_route,
test_exact_wide_prompt, test_excerpt_source_copy_and_partial.
"""
from contextlib import contextmanager
from dataclasses import replace

import pytest

from archivist import evidence, model_assembly
from archivist.catalog import load_catalog, select_models
from archivist.cli import _render
from scripts.reader_replay import scaled_prompt
from scripts.score_review import routes
from test_catalog_selection import CAP, _gpu, _hardware
from test_engine import FakeModels, synced


def test_complete_preset_and_admission(tmp_path, monkeypatch):
    """In simulated host data. Require all artifacts and deny inadequate VRAM or edited metadata."""
    catalog = load_catalog()
    monkeypatch.delenv("ARCHIVIST_MODELS_DIR", raising=False)
    monkeypatch.setattr(model_assembly, "probe_hardware", _hardware)
    resolved = model_assembly._resolve(tmp_path, None)
    assert len(resolved.artifacts) == 25
    assert sum(a.path.startswith("intern/") for a in resolved.artifacts) == 5
    assert sum(a.size_bytes for a in resolved.artifacts) == 10_000_972_490
    assert sum(a.path.startswith("readers/") for a in resolved.artifacts) == 10
    assert resolved.ask_peak == CAP
    assert resolved.selection.ask.answer_profile_id == "qwen35-4b"
    assert {i.role: i.profile_id for i in resolved.selection.ingest} == {
        "audio": "whisper-small", "image": "qwen35-08b-vision", "extraction": "qwen35-2b",
        "summarizer": "qwen35-2b", "embedding": "qwen3-embedding-ctx1024-in480",
    }
    assert {p.profile.id for p in resolved.profiles if p.profile.runtime_id != "ct2-fp16"
            and p.executable.execution.settings.cpu_retrieval} == {"qwen3-embedding-ctx1024-in480", "jina-tiny"}
    assert select_models(catalog, _hardware(_gpu(free=CAP - 1))).selection is None
    changed = catalog.model_copy(update={"profiles": catalog.profiles[::-1]})
    assert select_models(changed, _hardware()).selection is None


@pytest.mark.parametrize("tiny,primary,ids,yes", [
    (0, 1, [], False), (1, 0, [], False), (1, 1, [], True), (2, 2, [], False),
    (1, 2, [1, 2], True), (1, 2, [1], True), (1, 2, [], False), (1, 2, [2], False),
])
def test_matches_benchmark_route(monkeypatch, tiny, primary, ids, yes):
    """In frozen proposals. Compare the exact ordered calls to the research policy."""
    readers = dict(tiny=tiny, deberta=primary, mini=0)
    checks = {model: {1: yes, 2: yes} for model in ("qwen", "jev", "intern")}
    target, calls = next((n, seq) for name, n, seq in routes(readers, dict(tiny=ids, deberta=[]), checks)
                         if name == "intern_all_check")
    seen = []

    def wide(llama, question, texts, hint):
        assert hint == "[1] hint"
        seen.append(("qwen", 0))
        return ids

    class Review:
        @contextmanager
        def wide(self):
            yield None

        def margin(self, state):
            seen.append(("intern", int(state.splitlines()[1])))
            return int(yes)

    monkeypatch.setattr(evidence, "_shortlist", wide)
    assert evidence._choose(Review(), "?", ("1", "2"), (tiny, "hint"), primary) == target
    assert seen == calls


@pytest.mark.parametrize("text,finish,expected", [
    ("[1,2]", "stop", [1, 2]), ("2", "length", []), ("1,1", "stop", []),
    ("1 and 2", "stop", []), ("3", "stop", []), ("0", "stop", []),
])
def test_exact_wide_prompt(text, finish, expected):
    """In canned Qwen replies. Check the scaled prompt and reject invalid or truncated IDs."""
    class Llama:
        def tokenize(self, *args, **kwargs):
            return [1]

        def create_completion(self, prompt, **kwargs):
            assert prompt == scaled_prompt(dict(rows=[dict(text="one"), dict(text="two")],
                                                hint="[2] two", question="?"))
            return {"choices": [dict(text=text, finish_reason=finish)]}

    assert evidence._shortlist(Llama(), "?", ("one", "two"), "[2] two") == expected


def test_excerpt_source_copy_and_partial(tmp_path, monkeypatch):
    """In repeated questions. Require one source copy and keep partial and absent outcomes distinct."""
    models = FakeModels()
    original = models.ask
    seen = []

    def select(question, texts):
        seen.append(texts[0])
        return 0 if question == "missing" else 1

    @contextmanager
    def ask():
        with original() as group:
            yield replace(group, select=select)

    monkeypatch.setattr(models, "ask", ask)
    engine, root = synced(tmp_path, models)
    answer = engine.ask(root, "lantern\nlantern\nmissing")
    assert answer.status == "partial" and len(answer.claims) == 1
    assert answer.summary == answer.claims[0].quote == answer.claims[0].text == seen[0]
    assert _render(answer).count(seen[0]) == 1
    assert engine.ask(root, "missing").status == "not_found"


@pytest.mark.parametrize("failure", ["none", "load", "review", "close"])
def test_exclusive_swap(failure):
    from types import SimpleNamespace
    from archivist.runtime import ModelRuntimeError

    events = []

    class Handle:
        def __init__(self, name):
            events.append(name)
            self.llama = name
            if name == "wide" and failure == "load":
                raise ValueError("load")

        def close(self):
            events.append("close " + self.llama)
            if self.llama == "wide" and failure == "close":
                raise ValueError("close")

    profile = SimpleNamespace(id="answer", roles=())
    review = evidence.ReviewHandle(profile, lambda: Handle("intern"), lambda: Handle("wide"), ())

    def call():
        with review.wide() as llama:
            assert llama == "wide"
            if failure == "review":
                raise ValueError("review")

    if failure == "none":
        call()
    else:
        with pytest.raises(ValueError, match=failure):
            call()
    expected = ["intern", "close intern", "wide"]
    if failure != "load":
        expected.append("close wide")
    if failure == "close":
        with pytest.raises(ModelRuntimeError):
            review.close()
    else:
        review.close()
        expected.extend(["intern", "close intern"])
    assert events == expected
    with pytest.raises(ModelRuntimeError):
        call()


@pytest.mark.parametrize("marker", ["<decision>", "<|im_start|>"])
def test_reserved_input(marker):
    selector = evidence.EvidenceSelector(())
    assert selector.select(None, marker, ("note",)) == 0
    assert selector.select(None, "?", (marker,)) == 0


def test_transient_intern_restore_can_retry():
    from types import SimpleNamespace
    from archivist.runtime import ModelRuntimeError

    attempts = []

    def load():
        attempts.append(1)
        if len(attempts) == 2:
            raise ModelRuntimeError("transient")
        return SimpleNamespace(close=lambda: None)

    review = evidence.ReviewHandle(SimpleNamespace(id="answer", roles=()), load,
                                   lambda: SimpleNamespace(llama="wide", close=lambda: None), ())
    with pytest.raises(ModelRuntimeError, match="transient"):
        with review.wide():
            pass
    with review.wide() as llama:
        assert llama == "wide"
    review.close()
    assert len(attempts) == 4

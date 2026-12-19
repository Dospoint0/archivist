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
    assert len(resolved.artifacts) == 20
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
                         if name == "qwen_all_check")
    seen = []

    def wide(llama, question, texts, hint):
        assert hint == "[1] hint"
        seen.append(("qwen", 0))
        return ids

    def decide(llama, prompt):
        seen.append(("qwen", int(prompt.splitlines()[1])))
        return int(yes)

    monkeypatch.setattr(evidence, "_shortlist", wide)
    monkeypatch.setattr(evidence, "_margin", decide)
    assert evidence._choose(None, "?", ("1", "2"), (tiny, "hint"), primary) == target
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

"""Engine tests with fake components (no models, no txtai)."""

from __future__ import annotations

import json
import os

import pytest

from _engine_fakes import (
    STORES,
    FakeAnswer,
    FakeModels,
    FakeVision,
    components,
    make_vault,
    tree,
)
from archivist.engine import Components, Engine, extractive_check, read_settings
from archivist.errors import ArchivistError
from archivist.types import Citation, Claim, Location


@pytest.fixture(autouse=True)
def _clear_stores():
    STORES.clear()
    yield
    STORES.clear()


def user_files(root):
    return {k: v for k, v in tree(root).items() if not k.startswith(".archivist")}


def make(tmp_path, models=None, **kwargs):
    models = models or FakeModels()
    return Engine(components(models, **kwargs), data_dir=tmp_path / "data"), models


# --- status --------------------------------------------------------------------------------


def test_status_is_read_only_and_loads_nothing(tmp_path):
    root = make_vault(tmp_path / "vault")
    (root / "_mine.md").write_text("my own underscore note\n", encoding="utf-8")
    before = tree(root)
    calls = []
    engine = Engine(lambda: calls.append(1), data_dir=tmp_path / "data")
    status = engine.status(root)
    assert status.scan.stale is True
    assert "campaign/session1.md" in status.scan.new
    assert status.underscore_names == ("_mine.md",)
    assert status.pending_aliases == ()
    assert calls == [], "status must not build components"
    assert tree(root) == before, "status wrote into the notes folder"
    assert not (tmp_path / "data").exists(), "status wrote app data"


# --- sync ---------------------------------------------------------------------------------


def test_full_sync_batches_models_and_keeps_user_files(tmp_path):
    root = make_vault(tmp_path / "vault")
    before = user_files(root)
    engine, models = make(tmp_path)
    report = engine.sync(root)

    assert report.errors == ()
    assert report.created == (
        "campaign/map.png", "campaign/notes.txt", "campaign/recording.wav",
        "campaign/session1.md", "lore.pdf",
    )
    # D41: one batch per model, in order; summarizer shared by entities and folders.
    assert models.borrows == ["audio", "image", "extraction", "summarizer", "embedding"]
    after = user_files(root)
    for path, data in before.items():
        assert after[path] == data, f"user file changed: {path}"
    for companion in ("campaign/session1.md.md", "campaign/map.png.md",
                      "campaign/recording.wav.md", "lore.pdf.md"):
        assert companion in after, f"missing companion {companion}"
    pdf = (root / "lore.pdf.md").read_text(encoding="utf-8")
    assert "## Page 2" in pdf and "Grimble the innkeeper" in pdf, pdf  # scanned page filled
    audio = (root / "campaign/recording.wav.md").read_text(encoding="utf-8")
    assert "language: en" in audio and "[00:00:01] The dragon Smaug" in audio, audio
    grimble = (root / "_Grimble.md").read_text(encoding="utf-8")
    assert "**Status:** A short summary of these notes." in grimble, grimble
    assert "session1" in grimble and "lore.pdf" in grimble, grimble
    assert engine.status(root).scan.stale is False

    indexed = {doc.file: doc for doc, _ in STORES[str(engine.vault_dir(root) / "index")].values()}
    assert "campaign/session1.md.md" not in indexed  # link-only companion (S-11)
    assert "campaign/_aliases.md" not in indexed
    assert indexed["campaign/session1.md"].kind == "note"
    assert indexed["campaign/session1.md"].targets == ("_Grimble.md",)
    assert indexed["lore.pdf.md"].marker_kind == "page"
    assert indexed["lore.pdf.md"].source_file == "lore.pdf"
    assert indexed["campaign/recording.wav.md"].marker_kind == "timestamp"
    assert indexed["_Grimble.md"].kind == "entity"
    assert indexed["vault.md"].kind == "folder_summary"
    assert indexed["campaign/session1.md"].folder_summary == "A short summary of these notes."


def test_second_sync_without_changes_loads_no_model(tmp_path):
    root = make_vault(tmp_path / "vault")
    engine, _ = make(tmp_path)
    engine.sync(root)
    calls = []
    fresh = Engine(lambda: calls.append(1), data_dir=tmp_path / "data")
    report = fresh.sync(root)
    assert report.errors == () and report.created == () and report.updated == ()
    assert calls == []


def test_changed_and_deleted_notes(tmp_path):
    root = make_vault(tmp_path / "vault")
    engine, models = make(tmp_path)
    engine.sync(root)
    note = root / "campaign" / "session1.md"
    note.write_text("# Tavern\n\nNobody gave any quest today at all.\n", encoding="utf-8")
    (root / "lore.pdf").unlink()
    models.borrows.clear()
    report = engine.sync(root)
    assert report.errors == ()
    assert report.updated == ("campaign/session1.md",)
    assert report.deleted == ("lore.pdf",)
    assert models.borrows == ["extraction", "summarizer", "embedding"]
    assert not (root / "lore.pdf.md").exists(), "orphaned companion kept"
    grimble = root / "_Grimble.md"
    page = next((p for p in root.rglob("_Grimble.md")), None)
    # Grimble is still mentioned by the image companion only.
    assert page is not None and "map.png" in page.read_text(encoding="utf-8")
    assert not grimble.exists() or page == grimble
    assert not (root / "_Fairnilee.md").exists(), "page without mentions kept (D102)"
    status = engine.status(root)
    assert status.scan.stale is False, status.scan


def test_conversion_failure_is_reported_and_not_committed(tmp_path):
    root = make_vault(tmp_path / "vault")
    engine, _ = make(tmp_path, FakeModels(vision=FakeVision(fail_on=(1,))))
    report = engine.sync(root)
    assert [(i.path, i.step) for i in report.errors] == [("campaign/map.png", "convert")]
    assert "campaign/map.png" not in report.created
    assert "campaign/session1.md" in report.created
    assert not (root / "campaign" / "map.png.md").exists()
    assert engine.status(root).scan.new == ("campaign/map.png",)


def test_extraction_failure_keeps_note_uncommitted(tmp_path):
    models = FakeModels()

    def complete_json(system, user, *, schema, max_tokens):
        if "quest" in json.loads(user)["text"]:
            return "not json"
        return '{"entities": []}'

    models.extraction_model.complete_json = complete_json
    root = make_vault(tmp_path / "vault")
    engine, _ = make(tmp_path, models)
    report = engine.sync(root)
    assert ("campaign/session1.md", "extract") in [(i.path, i.step) for i in report.errors]
    assert "campaign/session1.md" not in report.created
    assert engine.status(root).scan.new == ("campaign/session1.md",)


def test_index_failure_commits_nothing(tmp_path):
    root = make_vault(tmp_path / "vault")
    engine, _ = make(tmp_path, fail_update=True)
    report = engine.sync(root)
    assert [i.step for i in report.errors] == ["index"]
    assert report.created == ()
    assert len(engine.status(root).scan.new) == 5


def test_runtime_failure_propagates_and_commits_nothing(tmp_path):
    root = make_vault(tmp_path / "vault")
    engine, _ = make(tmp_path, FakeModels(broken={"embedding"}))
    with pytest.raises(RuntimeError, match="embedding"):
        engine.sync(root)
    assert len(engine.status(root).scan.new) == 5
    # Generated files written before the failure stay recorded in the manifest.
    manifest = json.loads((root / ".archivist" / "manifest.json").read_text(encoding="utf-8"))
    assert "lore.pdf.md" in manifest["files"]


def test_include_hidden_is_stored_and_used(tmp_path):
    root = tmp_path / "vault"
    root.mkdir()
    (root / ".hidden").mkdir()
    (root / ".hidden" / "secret.md").write_text("Smaug hides here in the dark.\n", encoding="utf-8")
    (root / "plain.md").write_text("Plain note about nothing in particular.\n", encoding="utf-8")
    engine, _ = make(tmp_path)
    assert engine.sync(root).created == ("plain.md",)
    assert not (root / ".archivist" / "settings.json").exists()
    report = engine.sync(root, include_hidden=True)
    assert report.created == (".hidden/secret.md",)
    assert read_settings(root) is True
    assert json.loads((root / ".archivist" / "settings.json").read_text()) == {
        "version": 1, "include_hidden": True,
    }
    assert engine.sync(root).errors == ()  # stored setting reused
    assert engine.status(root).scan.stale is False


def test_settings_refuse_symlinked_archivist_folder(tmp_path):
    root = tmp_path / "vault"
    root.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    os.symlink(elsewhere, root / ".archivist")
    engine, _ = make(tmp_path)
    with pytest.raises(ArchivistError):
        engine.sync(root, include_hidden=True)
    assert list(elsewhere.iterdir()) == []


def test_underscore_and_has_synced(tmp_path):
    root = make_vault(tmp_path / "vault")
    engine, _ = make(tmp_path)
    assert engine.has_synced(root) is False
    engine.sync(root)
    assert engine.has_synced(root) is True


def test_missing_converter_companion_is_recreated(tmp_path):
    root = make_vault(tmp_path / "vault")
    engine, models = make(tmp_path)
    engine.sync(root)
    (root / "campaign" / "map.png.md").unlink()
    models.borrows.clear()
    report = engine.sync(root)
    assert report.errors == ()
    assert "campaign/map.png.md" in report.repaired
    assert (root / "campaign" / "map.png.md").exists()
    assert models.borrows[0] == "image"


# --- ask -----------------------------------------------------------------------------------


def synced(tmp_path, models):
    root = make_vault(tmp_path / "vault")
    engine, _ = make(tmp_path, models)
    engine.sync(root)
    return engine, root


def claim_for(payload, needle, *, text=None):
    for row in payload["passages"]:
        for line in row["text"].split("\n"):
            if needle in line:
                quote = line.strip()
                return {"text": text or quote, "quote": quote, "passage": row["index"]}
    raise AssertionError(f"{needle!r} not in passages")


def test_ask_verified(tmp_path):
    engine, root = synced(tmp_path, FakeModels())
    answer = engine.ask(root, "Who gave the lantern quest?")
    assert answer.status == "verified", answer
    assert answer.summary == answer.claims[0].text
    assert "lantern" in answer.summary


def test_ask_without_index_or_blank_question_loads_nothing(tmp_path):
    root = make_vault(tmp_path / "vault")
    calls = []
    engine = Engine(lambda: calls.append(1), data_dir=tmp_path / "data")
    assert engine.ask(root, "Who?").status == "not_found"
    engine2, models = make(tmp_path)
    engine2.sync(root)
    models.borrows.clear()
    assert engine2.ask(root, "   ").status == "not_found"
    assert models.borrows == [] and calls == []


def test_ask_no_passages_is_not_found_without_drafting(tmp_path):
    models = FakeModels()
    engine, root = synced(tmp_path, models)
    answer = engine.ask(root, "xyzzy plugh?")
    assert answer.status == "not_found" and answer.claims == ()
    assert models.answer.calls == []


def test_ask_retry_keeps_only_second_attempt(tmp_path):
    first = lambda p: [  # noqa: E731
        claim_for(p, "lantern quest"),
        {**claim_for(p, "lantern quest"), "quote": "words that are not there"},
    ]
    second = lambda p: [claim_for(p, "blue lantern")]  # noqa: E731
    models = FakeModels(answer=FakeAnswer(script=[first, second]))
    engine, root = synced(tmp_path, models)
    answer = engine.ask(root, "Who has the lantern?")
    assert len(models.answer.calls) == 2
    retry = models.answer.calls[1]["failed_claims"]
    assert [c["quote"] for c in retry] == ["words that are not there"]
    assert answer.status == "verified", answer
    assert [c.text for c in answer.claims] == [second(models.answer.calls[1])[0]["text"]]


def test_ask_partial_after_retry(tmp_path):
    good = lambda p: claim_for(p, "lantern quest")  # noqa: E731
    bad = lambda p: {**claim_for(p, "lantern quest"), "quote": "never said this at all"}  # noqa: E731
    models = FakeModels(answer=FakeAnswer(script=[
        lambda p: [good(p), bad(p)], lambda p: [good(p), bad(p)],
    ]))
    engine, root = synced(tmp_path, models)
    answer = engine.ask(root, "Who gave the lantern quest?")
    assert answer.status == "partial" and len(answer.claims) == 1, answer
    assert answer.summary == answer.claims[0].text


def test_ask_no_claims_retries_then_not_found_with_closest_note(tmp_path):
    models = FakeModels(answer=FakeAnswer(script=[lambda p: [], lambda p: []]))
    engine, root = synced(tmp_path, models)
    answer = engine.ask(root, "Who gave the lantern quest?")
    assert len(models.answer.calls) == 2
    assert models.answer.calls[1]["failed_claims"] == []
    assert answer.status == "not_found" and answer.claims == ()
    assert answer.closest_note == "campaign/session1.md", answer


def test_extractive_check_rejects_paraphrase(tmp_path):
    paraphrase = lambda p: [claim_for(p, "lantern quest", text="Grimble handed out a quest.")]  # noqa: E731
    models = FakeModels(answer=FakeAnswer(script=[paraphrase, paraphrase]))
    engine, root = synced(tmp_path, models)
    answer = engine.ask(root, "Who gave the lantern quest?")
    assert answer.status == "not_found", answer


def test_support_check_used_when_group_enables_it(tmp_path):
    seen = []

    def support(claim, chunk):
        seen.append((claim.text, chunk))
        return True

    paraphrase = lambda p: [claim_for(p, "lantern quest", text="Grimble handed out a quest.")]  # noqa: E731
    models = FakeModels(answer=FakeAnswer(script=[paraphrase]), support_check=support)
    engine, root = synced(tmp_path, models)
    answer = engine.ask(root, "Who gave the lantern quest?")
    assert answer.status == "verified", answer
    assert seen and seen[0][0] == "Grimble handed out a quest."


def test_extractive_check_rules():
    source = Citation(file="a.md", location=Location())
    claim = Claim(text="  Grimble gave the quest. ", quote="Grimble gave the quest.", source=source)
    assert extractive_check(claim, "x Grimble gave the quest. y")
    assert not extractive_check(claim, "x grimble gave the quest. y")  # raw, not normalized
    other = claim.model_copy(update={"text": "Grimble gave a quest."})
    assert not extractive_check(other, "Grimble gave the quest.")


def test_follow_up_asks_reuse_index_and_close_releases(tmp_path):
    opened = []
    models = FakeModels()
    root = make_vault(tmp_path / "vault")
    engine = Engine(components(models, opened=opened), data_dir=tmp_path / "data")
    engine.sync(root)
    opened.clear()
    engine.ask(root, "Who gave the lantern quest?")
    engine.ask(root, "What about the dragon?")
    assert len(opened) == 1, "follow-up ask reopened the index"
    engine.close()
    assert opened[0].closed and models.closed
    engine.close()  # idempotent
    with pytest.raises(ArchivistError):
        engine.ask(root, "again?")


def test_components_validation():
    with pytest.raises(ValueError):
        Components(models=FakeModels(), scan_dpi=0)

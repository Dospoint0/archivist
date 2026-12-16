"""Engine tests with fake components (no models, no txtai)."""

from __future__ import annotations

import json
import os
import shutil
from contextlib import contextmanager
from datetime import UTC, datetime

import pytest

from _engine_fakes import (
    STORES,
    FakeAnswer,
    FakeIndex,
    FakeModels,
    FakeVision,
    components,
    make_vault,
    tree,
    write_png,
)
from archivist import engine as engine_module
from archivist.engine import Components, Engine, extractive_check, read_settings
from archivist.errors import ArchivistError, IndexCompatibilityError
from archivist.runtime import ModelRuntimeError
from archivist.scan import ScanError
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


def test_first_index_fault_can_retry_when_injected_open_created_the_directory(tmp_path):
    root = tmp_path / "vault"
    root.mkdir()
    (root / "note.md").write_text("The yellow house needs a new roof.")
    fail = True

    class OpeningIndex(FakeIndex):
        def update(self, changed, deleted):
            if fail:
                raise ModelRuntimeError("embedding runtime stopped")
            super().update(changed, deleted)

    def open_index(directory, profile):
        directory.mkdir(parents=True, exist_ok=True)
        return OpeningIndex(directory, profile)

    def new_engine():
        return Engine(Components(models=FakeModels(), scan_dpi=72, open_index=open_index),
                      data_dir=tmp_path / "data")

    with new_engine() as engine:
        with pytest.raises(ModelRuntimeError, match="embedding runtime stopped"):
            engine.sync(root)
        assert (engine.vault_dir(root) / "index").is_dir()
        assert not engine.has_synced(root)
    fail = False
    with new_engine() as engine:
        report = engine.sync(root)
        assert report.errors == ()
        assert report.created == ("note.md",)
        assert not engine.status(root).scan.stale


def test_runtime_failure_propagates_and_commits_nothing(tmp_path):
    root = make_vault(tmp_path / "vault")
    engine, _ = make(tmp_path, FakeModels(broken={"embedding"}))
    with pytest.raises(RuntimeError, match="embedding"):
        engine.sync(root)
    assert len(engine.status(root).scan.new) == 5
    # Generated files written before the failure stay recorded in the manifest.
    manifest = json.loads((root / ".archivist" / "manifest.json").read_text(encoding="utf-8"))
    assert "lore.pdf.md" in manifest["files"]


@pytest.mark.parametrize("role", ["summarizer", "embedding"])
def test_context_enter_error_aborts_even_if_it_is_an_archivist_error(tmp_path, role):
    root = tmp_path / "vault"
    root.mkdir()
    (root / "note.md").write_text("Plain note with no entity names.")
    models = FakeModels()

    @contextmanager
    def broken():
        raise ArchivistError(f"cannot enter {role}")
        yield  # pragma: no cover

    setattr(models, role, broken)
    engine, _ = make(tmp_path, models)
    with pytest.raises(ArchivistError, match=f"cannot enter {role}"):
        engine.sync(root)
    assert not engine.has_synced(root)


@pytest.mark.parametrize("method", ["count_messages", "complete_json"])
def test_summarizer_preserves_runtime_error(tmp_path, method):
    root = make_vault(tmp_path / "vault")
    models = FakeModels()

    def broken(*args, **kwargs):
        raise ModelRuntimeError("summary runtime failed")

    setattr(models.summary_model, method, broken)
    engine, _ = make(tmp_path, models)
    with pytest.raises(ModelRuntimeError, match="summary runtime failed"):
        engine.sync(root)
    assert not engine.has_synced(root)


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


def test_clean_sync_retries_index_after_generated_only_repair(tmp_path):
    root = tmp_path / "vault"
    root.mkdir()
    (root / "note.md").write_text("The great yellow house needs more bricks.")
    data = tmp_path / "data"
    first = Engine(components(), data_dir=data, now=lambda: datetime(2025, 1, 1, tzinfo=UTC))
    assert first.sync(root).errors == ()
    (root / "vault.md").unlink()
    failed = Engine(components(fail_update=True), data_dir=data,
                    now=lambda: datetime(2025, 1, 2, tzinfo=UTC))
    report = failed.sync(root)
    assert report.repaired == ("vault.md",)
    assert [issue.step for issue in report.errors] == ["index"]
    assert first.status(root).scan.stale
    assert first.status(root).scan.new == first.status(root).scan.missing == ()
    assert first.sync(root).errors == ()
    assert not first.status(root).scan.stale
    index_dir = first.vault_dir(root) / "index"
    summary, _ = STORES[str(index_dir)]["vault.md"]
    assert "2025-01-02" in summary.text


def test_clean_sync_repopulates_missing_index(tmp_path):
    root = make_vault(tmp_path / "vault")
    engine, models = make(tmp_path)
    assert engine.sync(root).errors == ()
    index_dir = engine.vault_dir(root) / "index"
    expected = set(STORES.pop(str(index_dir)))
    assert index_dir.parent == engine.vault_dir(root) and index_dir.name == "index"
    shutil.rmtree(index_dir)
    assert engine.status(root).scan.stale
    models.borrows.clear()
    assert engine.sync(root).errors == ()
    assert set(STORES[str(index_dir)]) == expected
    assert models.borrows == ["embedding"]
    assert not engine.status(root).scan.stale


def test_incompatible_index_kept_if_rebuild_fails_and_bad_record_is_retried(tmp_path):
    root = make_vault(tmp_path / "vault")
    marker = None
    incompatible = False
    failed = False

    class ManagedFake(FakeIndex):
        def update(self, changed, deleted):
            nonlocal marker
            super().update(changed, deleted)
            marker = "publication-1"

    def open_index(folder, profile):
        if incompatible:
            raise IndexCompatibilityError("incompatible index")
        return ManagedFake(folder, profile)

    def rebuild(folder, profile, docs, *, expected_marker):
        nonlocal marker
        assert expected_marker == marker
        if failed:
            raise ArchivistError("rebuild intentionally failed")
        with_index = FakeIndex(folder, profile)
        with_index.update(docs, tuple(with_index.docs))
        with_index.close()
        marker = "publication-2"

    engine = Engine(Components(
        models=FakeModels(), scan_dpi=72, open_index=open_index,
        index_marker=lambda folder: marker, rebuild_index=rebuild,
    ), data_dir=tmp_path / "data")
    assert engine.sync(root).errors == ()
    index_dir = engine.vault_dir(root) / "index"
    before = STORES[str(index_dir)].copy()
    live = index_dir / "last-publication"
    live.write_text("previous index bytes")
    incompatible = failed = True
    (root / "extra.md").write_text("A new note with some extra information.")
    assert [i.step for i in engine.sync(root).errors] == ["index"]
    assert live.read_text() == "previous index bytes"
    assert marker == "publication-1" and STORES[str(index_dir)] == before
    record = index_dir.parent / "indexed.json"
    record.write_text("[]")
    failed = False
    assert engine.sync(root).created == ("extra.md",)
    assert marker == "publication-2"
    assert "extra.md" in STORES[str(index_dir)]
    assert json.loads(record.read_text())["marker"] == marker


def test_cross_engine_publication_invalidates_cached_index(tmp_path):
    root = make_vault(tmp_path / "vault")
    marker = 0
    opened = []

    class ManagedFake(FakeIndex):
        def update(self, changed, deleted):
            nonlocal marker
            super().update(changed, deleted)
            marker += 1

    def open_index(folder, profile):
        opened.append(ManagedFake(folder, profile))
        return opened[-1]

    def new_engine():
        return Engine(Components(
            models=FakeModels(), scan_dpi=72, open_index=open_index,
            index_marker=lambda path: str(marker) if marker else None,
        ), data_dir=tmp_path / "data")

    with new_engine() as writer, new_engine() as reader:
        assert writer.sync(root).errors == ()
        reader.ask(root, "Who gave the lantern quest?")
        cached = opened[-1]
        (root / "campaign" / "session1.md").unlink()
        assert writer.sync(root).errors == ()
        reader.ask(root, "Who gave the lantern quest?")
        assert cached.closed and opened[-1] is not cached


def test_sync_reads_physical_names_and_indexes_logical_paths(tmp_path):
    root = tmp_path / "vault"
    folder = root / "Cafe\u0301"
    folder.mkdir(parents=True)
    (folder / "re\u0301sume\u0301.md").write_text("Grimble gave the party a quest.")
    write_png(folder / "map.png")
    engine, _ = make(tmp_path)

    report = engine.sync(root)
    assert report.errors == ()
    assert report.created == ("Café/map.png", "Café/résumé.md")
    assert (folder / "map.png.md").is_file()
    assert {"Café/résumé.md", "Café/map.png.md"} <= STORES[str(engine.vault_dir(root) / "index")].keys()


@pytest.mark.parametrize("replace_parent", [False, True])
def test_sync_does_not_reopen_replaced_path_through_a_symlink(tmp_path, monkeypatch, replace_parent):
    root = tmp_path / "vault"
    folder = root / "sub"
    folder.mkdir(parents=True)
    note = folder / "test.md"
    note.write_text("This is ordinary input.")
    outside = tmp_path / "other"
    outside.mkdir()
    secret = outside / "test.md"
    secret.write_text("Grimble is outside the vault.")
    snapshot = engine_module.writers.snapshot
    switched = False

    def switching_snapshot(*args, **kwargs):
        nonlocal switched
        result = snapshot(*args, **kwargs)
        if not switched:
            switched = True
            if replace_parent:
                note.unlink()
                folder.rmdir()
                folder.symlink_to(outside, target_is_directory=True)
            else:
                note.unlink()
                note.symlink_to(secret)
        return result

    monkeypatch.setattr(engine_module.writers, "snapshot", switching_snapshot)
    engine, models = make(tmp_path)
    report = engine.sync(root)
    assert report.created == ()
    assert any(issue.path == "sub/test.md" and issue.step == "read" for issue in report.errors)
    assert models.extraction_model.calls == []
    assert list(outside.iterdir()) == [secret]


def test_manifest_is_not_written_when_vault_root_is_replaced(tmp_path, monkeypatch):
    root = tmp_path / "vault"
    root.mkdir()
    (root / "note.md").write_text("There is no entity in this note.")
    outside = tmp_path / "other"
    outside.mkdir()
    moved = tmp_path / "old-vault"

    def replace_root(*args, **kwargs):
        assert root.parent == tmp_path and root.name == "vault" and not moved.exists()
        root.rename(moved)
        root.symlink_to(outside, target_is_directory=True)
        raise ArchivistError("test replaced the root")

    monkeypatch.setattr(engine_module.writers, "write", replace_root)
    engine, _ = make(tmp_path)
    with pytest.raises(ArchivistError, match="notes folder changed"):
        engine.sync(root)
    assert list(outside.iterdir()) == []
    assert not (moved / ".archivist").exists()


def test_read_errors_do_not_turn_into_source_or_index_deletions(tmp_path, monkeypatch):
    root = make_vault(tmp_path / "vault")
    engine, _ = make(tmp_path)
    engine.sync(root)
    (root / "new.md").write_text("This new note should wait until scanning works.")
    before = tree(root)
    state = engine.state_path(root).read_bytes()
    docs = STORES[str(engine.vault_dir(root) / "index")].copy()
    scan = engine_module.scan

    def unreadable(*args, **kwargs):
        return scan(*args, **kwargs).model_copy(update={
            "errors": (ScanError(path="campaign", message="permission denied"),),
        })

    with monkeypatch.context() as patch:
        patch.setattr(engine_module, "scan", unreadable)
        report = engine.sync(root)
    assert [(issue.path, issue.step) for issue in report.errors] == [("campaign", "scan")]
    assert tree(root) == before
    assert engine.state_path(root).read_bytes() == state
    assert STORES[str(engine.vault_dir(root) / "index")] == docs
    assert engine.sync(root).created == ("new.md",)


def test_report_does_not_claim_newer_unprocessed_source(tmp_path):
    root = tmp_path / "vault"
    root.mkdir()
    note = root / "note.md"
    note.write_text("Original sentence describes a yellow house.")
    engine, models = make(tmp_path)
    complete = models.extraction_model.complete_json

    def edit_during_extraction(*args, **kwargs):
        note.write_text("This new sentence describes a green house.")
        return complete(*args, **kwargs)

    models.extraction_model.complete_json = edit_during_extraction
    report = engine.sync(root)
    assert report.created == ()
    assert any(issue.path == "note.md" and issue.step == "read" for issue in report.errors)
    assert engine.status(root).scan.new == ("note.md",)
    doc, _ = STORES[str(engine.vault_dir(root) / "index")]["note.md"]
    assert "yellow house" in doc.text and "green house" not in doc.text


def test_ancestor_summary_failure_leaves_nested_changes_and_deletions_pending(tmp_path):
    root = tmp_path / "vault"
    folder = root / "child"
    folder.mkdir(parents=True)
    note = folder / "update.md"
    gone = folder / "gone.md"
    note.write_text("An unremarkable note about a yellow house.")
    gone.write_text("A text note that will be removed.")
    engine, models = make(tmp_path)
    engine.sync(root)
    note.write_text("An unremarkable note about a green house.")
    gone.unlink()
    complete = models.summary_model.complete_json

    def fail_root_only(system, user, **kwargs):
        if json.loads(user).get("folder") == "":
            return "not JSON"
        return complete(system, user, **kwargs)

    models.summary_model.complete_json = fail_root_only
    report = engine.sync(root)
    assert (report.updated, report.deleted) == ((), ())
    assert [(issue.path, issue.step) for issue in report.errors] == [("", "summarize")]
    models.summary_model.complete_json = complete
    report = engine.sync(root)
    assert (report.updated, report.deleted) == (("child/update.md",), ("child/gone.md",))


def test_deleted_latest_mention_triggers_entity_summary(tmp_path):
    root = tmp_path / "vault"
    root.mkdir()
    (root / "2025-01-01.md").write_text("Grimble owns the shop.")
    latest = root / "2025-01-02.md"
    latest.write_text("Grimble sold the shop.")
    engine, models = make(tmp_path)
    complete = models.summary_model.complete_json

    def summarize_latest(system, user, **kwargs):
        facts = json.loads(user).get("facts")
        return json.dumps({"summary": facts[0]["text"]}) if facts else complete(system, user, **kwargs)

    models.summary_model.complete_json = summarize_latest
    assert engine.sync(root).errors == ()
    page = root / "_Grimble.md"
    assert "**Status:** Grimble sold the shop." in page.read_text()
    latest.unlink()
    assert engine.sync(root).deleted == ("2025-01-02.md",)
    assert "**Status:** Grimble owns the shop." in page.read_text()


# --- ask -----------------------------------------------------------------------------------


# --- D58 corrections -----------------------------------------------------------------------------


def replace_in(path, old, new):
    text = path.read_text(encoding="utf-8")
    assert old in text, text
    path.write_text(text.replace(old, new), encoding="utf-8")


def test_corrected_status_is_accepted_and_scan_becomes_clean(tmp_path):
    root = make_vault(tmp_path / "vault")
    engine, _ = make(tmp_path)
    engine.sync(root)
    page = root / "_Grimble.md"
    replace_in(page, "**Status:** A short summary of these notes.", "**Status:** Retired innkeeper.")
    edited = page.read_text(encoding="utf-8")
    assert engine.status(root).scan.stale is True
    report = engine.sync(root)
    assert report.errors == ()
    assert page.read_text(encoding="utf-8") == edited
    assert engine.status(root).scan.stale is False, "the accepted edit is acknowledged"


def test_deleted_mention_is_excluded_from_later_extraction(tmp_path):
    root = make_vault(tmp_path / "vault")
    engine, models = make(tmp_path)
    engine.sync(root)
    page = root / "_Grimble.md"
    text = page.read_text(encoding="utf-8")
    page.write_text(
        "\n".join(line for line in text.split("\n") if "lantern quest" not in line), encoding="utf-8",
    )
    assert engine.sync(root).errors == ()
    note = root / "campaign" / "session1.md"
    note.write_text(note.read_text(encoding="utf-8") + "\nSmaug watched.\n", encoding="utf-8")
    models.extraction_model.requests.clear()
    report = engine.sync(root)
    assert report.errors == ()
    assert report.updated == ("campaign/session1.md",)
    (request,) = models.extraction_model.requests
    assert request["exclude"], "the removal reaches extraction as a source-scoped exclusion (S-3)"
    page_text = page.read_text(encoding="utf-8")
    assert "lantern quest" not in page_text, page_text
    assert "lore.pdf" in page_text, "unrelated mentions stay"


def test_companion_edit_and_media_change_in_one_sync(tmp_path):
    root = make_vault(tmp_path / "vault")
    engine, models = make(tmp_path)
    engine.sync(root)
    companion = root / "campaign" / "map.png.md"
    replace_in(companion, "keeps a blue lantern.", "keeps a red lantern.")
    from PIL import Image

    Image.new("RGB", (32, 32), "black").save(root / "campaign" / "map.png")
    models.vision_model.text = "Grimble sold the blue lantern."
    report = engine.sync(root)
    assert report.errors == ()
    assert report.updated == ("campaign/map.png",)
    text = companion.read_text(encoding="utf-8")
    assert "Grimble sold the blue lantern." in text and "red lantern" not in text, (
        "S-8: a changed source regenerates the transcription"
    )
    assert engine.status(root).scan.stale is False


def test_untrusted_edit_is_kept_and_reported(tmp_path, monkeypatch):
    root = make_vault(tmp_path / "vault")
    engine, _ = make(tmp_path)
    engine.sync(root)
    from archivist.scan import Manifest

    manifest = Manifest.load(root)  # simulate a page written before D58 baselines existed
    entry = manifest.get("_Grimble.md")
    manifest.record(entry.model_copy(update={"correction": None}))
    manifest.save()
    page = root / "_Grimble.md"
    replace_in(page, "A short summary of these notes.", "Retired.")
    edited = page.read_text(encoding="utf-8")
    report = engine.sync(root)
    assert page.read_text(encoding="utf-8") == edited
    assert any(e.path == "_Grimble.md" and "baseline" in e.message for e in report.errors), report.errors


def test_blocked_companion_edit_keeps_unrelated_replacements(tmp_path):
    root = make_vault(tmp_path / "vault")
    engine, _ = make(tmp_path)
    engine.sync(root)
    summary = root / "campaign" / "campaign.md"
    replace_in(summary, "A short summary of these notes.", "My own campaign summary.")
    replace_in(root / "_Grimble.md", "**Status:** A short summary of these notes.", "**Status:** Retired.")
    assert engine.sync(root).errors == ()
    replace_in(root / "campaign" / "map.png.md", "[[_Grimble|Grimble]]", "[[_Grimble|Grimbo]]")
    report = engine.sync(root)
    assert [e.path for e in report.errors] == ["campaign/map.png.md"], report.errors
    assert "My own campaign summary." in summary.read_text(encoding="utf-8")
    assert "**Status:** Retired." in (root / "_Grimble.md").read_text(encoding="utf-8")
    engine.sync(root)
    assert "My own campaign summary." in summary.read_text(encoding="utf-8"), "replacement still stored"


def test_repair_only_edit_does_not_block_page_retirement(tmp_path):
    root = make_vault(tmp_path / "vault")
    engine, _ = make(tmp_path)
    engine.sync(root)
    page = root / "_Fairnilee.md"
    page.write_bytes(page.read_bytes().replace(b"\n", b"\r\n"))
    (root / "lore.pdf").unlink()
    report = engine.sync(root)
    assert (report.deleted, report.errors) == (("lore.pdf",), ())
    assert not page.exists()
    assert engine.status(root).scan.stale is False


def test_blocked_companion_and_media_change_report_one_issue(tmp_path):
    root = make_vault(tmp_path / "vault")
    engine, models = make(tmp_path)
    engine.sync(root)
    replace_in(root / "campaign" / "map.png.md", "[[_Grimble|Grimble]]", "[[_Grimble|Grimbo]]")
    from PIL import Image

    Image.new("RGB", (32, 32), "black").save(root / "campaign" / "map.png")
    report = engine.sync(root)
    assert [e.path for e in report.errors] == ["campaign/map.png.md"], report.errors
    assert "campaign/map.png" not in report.updated


def test_correction_race_at_publish_commits_no_source(tmp_path, monkeypatch):
    from archivist import writers

    root = make_vault(tmp_path / "vault")
    engine, _ = make(tmp_path)
    engine.sync(root)
    companion = root / "campaign" / "map.png.md"
    replace_in(companion, "blue lantern", "red lantern")
    note = root / "campaign" / "session1.md"
    note.write_text(note.read_text(encoding="utf-8") + "\nSmaug watched.\n", encoding="utf-8")
    real_write = writers.write

    def racing_write(*args, **kwargs):
        replace_in(companion, "red lantern", "green lantern")
        return real_write(*args, **kwargs)

    monkeypatch.setattr(writers, "write", racing_write)
    report = engine.sync(root)
    assert report.updated == (), report
    assert "Correction changed before publication" in " ".join(e.message for e in report.errors)
    monkeypatch.setattr(writers, "write", real_write)
    report = engine.sync(root)
    assert (report.updated, report.errors) == (("campaign/session1.md",), ())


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
    assert "retry_reason" not in models.answer.calls[0]
    assert models.answer.calls[1]["retry_reason"] == "previous draft had no claims"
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


def test_index_runtime_starts_with_app_cache_before_first_index_use(tmp_path, monkeypatch):
    import archivist.engine as engine_module
    import archivist.index as index_module

    calls = []
    monkeypatch.setattr(index_module, "initialize_index_runtime", lambda cache: calls.append(("init", cache)))
    monkeypatch.setattr(index_module, "open_index", lambda d, p: calls.append(("open", d)) or "index")
    monkeypatch.setattr(index_module, "rebuild_index", lambda d, p, docs, *, expected_marker: calls.append(("rebuild", d)))
    cache = tmp_path / "cache"
    components = Components(models=FakeModels(), scan_dpi=72, index_cache_dir=cache)
    assert calls == [], "constructing components loads nothing"
    assert components.index_marker is engine_module._txtai_marker
    assert components.open_index(tmp_path / "i", None) == "index"
    components.rebuild_index(tmp_path / "i", None, (), expected_marker=None)
    assert calls == [("init", cache), ("open", tmp_path / "i"), ("init", cache), ("rebuild", tmp_path / "i")]
    plain = Components(models=FakeModels(), scan_dpi=72)
    assert plain.open_index is engine_module._open_txtai_index


@pytest.mark.skipif(os.name != "posix", reason="literal backslash and drive-like names are POSIX-only")
def test_literal_windows_looking_names_commit_end_to_end(tmp_path):
    root = tmp_path / "vault"
    root.mkdir()
    for name in ("a\\b.md", "C:notes.md", "ok.md"):
        (root / name).write_text("Grimble met Smaug.\n", encoding="utf-8")
    (root / "D:").mkdir()
    (root / "D:" / "n.md").write_text("Grimble.\n", encoding="utf-8")
    engine, _ = make(tmp_path)
    report = engine.sync(root)
    assert report.errors == ()
    assert report.created == ("C:notes.md", "D:/n.md", "a\\b.md", "ok.md")
    assert engine.status(root).scan.stale is False
    page = root / "_Grimble.md"
    page.write_text(
        "\n".join(line for line in page.read_text(encoding="utf-8").split("\n") if "C%3Anotes" not in line),
        encoding="utf-8",
    )
    assert engine.sync(root).errors == (), "a correction scoped to a drive-like source is stored"
    (root / "a\\b.md").unlink()
    report = engine.sync(root)
    assert (report.deleted, report.errors) == (("a\\b.md",), ())
    assert engine.status(root).scan.stale is False

"""D58 persisted manifest metadata, independent of parsing or publishing."""

import json

import pytest
from pydantic import ValidationError

from archivist.errors import ArchivistError, ManifestError
from archivist.scan import (
    CorrectionRemoval,
    CorrectionReplacement,
    CorrectionState,
    Manifest,
    ManifestEntry,
    commit_state,
    hash_file,
    scan,
)

FINGERPRINT = "sha256:" + "a" * 64
ACCEPTED = "sha256:" + "b" * 64


def _write_manifest(root, entry, **root_fields):
    path = Manifest(root).path
    path.parent.mkdir(exist_ok=True)
    path.write_text(
        json.dumps({"version": 1, "files": {"_Grimble.md": entry}, **root_fields}),
        encoding="utf-8",
    )


def test_round_trip_full_correction_and_legacy_entry(tmp_path):
    _write_manifest(tmp_path, {"kind": "entity", "hash": ACCEPTED})
    manifest = Manifest.load(tmp_path)
    legacy = ManifestEntry(path="_Grimble.md", kind="entity", hash=ACCEPTED)
    assert manifest.entries() == (legacy,)
    assert legacy.correction is None

    correction = CorrectionState(
        baseline_body="## Mentions\n\n- Café ☕\n",
        source_fingerprint=FINGERPRINT,
        last_accepted_hash=ACCEPTED,
        user_managed_aliases=True,
        removals=(
            CorrectionRemoval(
                section="mentions",
                key="stable-mention-key",
                source="Sessions/Cafe\u0301.md",
                entity="Grimble",
                entity_type="place",
                alias="Café",
                quote="quoted text",
            ),
            CorrectionRemoval(section="aliases", key="stable-alias-key"),
        ),
        replacements=(
            CorrectionReplacement(
                section="status", text="  User text\n", source_fingerprint=FINGERPRINT
            ),
        ),
        identity="aliases:",
        title="Aliases ☕",
        header=(("model", "Writer"), ("aliases", ("Café", "Grim"))),
        mention_rules=(
            (
                "- Grimble mentioned in café",
                CorrectionRemoval(section="mentions", key="line", source="note.md"),
            ),
        ),
        alias_rules=(CorrectionRemoval(section="aliases", key="caf", alias="Café"),),
        companion_entities=True,
        alias_rows=(("Grimble", ("Grim", "Café")),),
    )
    assert correction.removals[0].source == "Sessions/Café.md"
    entry = ManifestEntry(
        path="_aliases.md",
        kind="aliases",
        hash=ACCEPTED,
        sources=("",),
        correction=correction,
    )
    manifest.record(entry)
    manifest.save()
    disk = json.loads(manifest.path.read_text(encoding="utf-8"))
    assert disk["version"] == 1
    assert "retired_corrections" not in disk
    assert "correction" not in disk["files"][legacy.path]
    assert disk["files"][entry.path]["correction"] == correction.model_dump(
        mode="json", exclude_none=True
    )
    assert Manifest.load(tmp_path).entries() == (legacy, entry)


def test_scan_uses_entry_hash_without_interpreting_correction(tmp_path):
    file = tmp_path / "_aliases.md"
    file.write_text("- Name: Accepted\n", encoding="utf-8")
    entry = ManifestEntry(
        path=file.name,
        kind="aliases",
        hash=hash_file(file),
        sources=("",),
        correction=CorrectionState(
            baseline_body="- Name: Old\n",
            last_accepted_hash=hash_file(file),
            user_managed_aliases=True,
        ),
    )
    manifest = Manifest(tmp_path, (entry,))
    manifest.save()
    state_path = tmp_path / ".archivist" / "state.json"
    commit_state(tmp_path, [], state_path=state_path)
    assert not scan(tmp_path, state_path=state_path).stale

    file.write_text("- Name: New edit\n", encoding="utf-8")
    assert scan(tmp_path, state_path=state_path).edited == (file.name,)
    assert Manifest.load(tmp_path).get(file.name) == entry


def test_retired_rules_round_trip_without_owning_a_path(tmp_path):
    (tmp_path / "note.md").write_text("ordinary note\n", encoding="utf-8")
    state = CorrectionState(
        baseline_body="## Mentions",
        removals=(CorrectionRemoval(section="mentions", key="rule", source="note.md"),),
    )
    other = CorrectionState(baseline_body="", alias_rows=())
    manifest = Manifest(tmp_path)
    manifest.retire_correction("note.md", state)
    manifest.retire_correction("entity:grimble", other)
    manifest.save()

    disk = json.loads(manifest.path.read_text(encoding="utf-8"))
    assert disk["files"] == {}
    assert disk["retired_corrections"]["entity:grimble"]["alias_rows"] == []
    manifest = Manifest.load(tmp_path)
    assert manifest.entries() == ()
    assert manifest.retired_corrections() == (("entity:grimble", other), ("note.md", state))
    result = scan(tmp_path, state_path=tmp_path / ".archivist" / "state.json")
    assert result.new == ("note.md",)
    assert not (result.edited or result.missing or result.orphaned)

    manifest.forget_retired_correction("note.md")
    manifest.forget_retired_correction("entity:grimble")
    manifest.forget_retired_correction("already absent")
    manifest.save()
    assert "retired_corrections" not in json.loads(manifest.path.read_text(encoding="utf-8"))
    assert Manifest.load(tmp_path).retired_corrections() == ()


def _correction(**fields):
    return {"correction": {"baseline_body": "", **fields}}


@pytest.mark.parametrize(
    "entry_fields",
    [
        {"unrelated": {}},
        {"correction": {}},
        {"correction": ["body"]},
        _correction(unrelated=True),
        _correction(user_managed_aliases=1),
        _correction(source_fingerprint="bogus"),
        _correction(last_accepted_hash="sha256:" + "A" * 64),
        _correction(removals=[["section", "key"]]),
        _correction(removals=[{"section": "s", "key": "k", "extra": 0}]),
        _correction(removals=[{"section": "s", "key": "k", "source": "../note.md"}]),
        _correction(replacements=[{"section": "s", "text": 42}]),
        _correction(
            replacements=[{"section": "s", "text": "x", "source_fingerprint": "bogus"}]
        ),
        _correction(title=["Title"]),
        _correction(header=[["aliases", ["valid", 7]]]),
        _correction(header=[["model", "Writer", "extra"]]),
        _correction(mention_rules=[["line", ["mentions", "key"]]]),
        _correction(mention_rules=[["line", {"section": "s", "key": "k", "extra": 0}]]),
        _correction(alias_rules=[{"section": "s", "key": "k", "source": "../note.md"}]),
        _correction(companion_entities="true"),
        _correction(alias_rows=[["Name", "must be a list"]]),
    ],
)
def test_invalid_metadata_rejected_by_rust(tmp_path, entry_fields):
    _write_manifest(tmp_path, {"kind": "entity", "hash": ACCEPTED, **entry_fields})
    with pytest.raises(ManifestError):
        Manifest.load(tmp_path)
    # Bypasses Python's Manifest and its Pydantic model entirely.
    with pytest.raises(ManifestError):
        scan(tmp_path, state_path=tmp_path / ".archivist" / "state.json")


@pytest.mark.parametrize(
    "root_fields",
    [
        {"unknown_root_key": {}},
        {"retired_corrections": None},
        {"retired_corrections": [["entity:a", {"baseline_body": ""}]]},
        {"retired_corrections": {"": {"baseline_body": ""}}},
        {"retired_corrections": {"entity:a": None}},
        {"retired_corrections": {"entity:a": {"baseline_body": "", "extra": 0}}},
    ],
)
def test_invalid_retired_metadata_rejected_by_rust(tmp_path, root_fields):
    _write_manifest(tmp_path, {"kind": "entity", "hash": ACCEPTED}, **root_fields)
    with pytest.raises(ManifestError):
        Manifest.load(tmp_path)
    with pytest.raises(ManifestError):
        scan(tmp_path, state_path=tmp_path / ".archivist" / "state.json")


def test_old_native_extension_reports_rebuild_required(tmp_path, monkeypatch):
    from archivist import _core

    manifest = Manifest(tmp_path)
    monkeypatch.setattr(_core, "_manifest_has_corrections", True)  # revision 1
    with pytest.raises(ArchivistError, match="native .* out of date; rebuild"):
        manifest.save()
    assert not manifest.path.exists()


def test_python_models_are_strict_and_frozen():
    with pytest.raises(ValidationError):
        CorrectionState(baseline_body="", removals=[])
    with pytest.raises(ValidationError):
        CorrectionState(baseline_body="", user_managed_aliases=1)
    with pytest.raises(ValidationError):
        CorrectionState(baseline_body="", identity=17)
    with pytest.raises(ValidationError):
        CorrectionState(baseline_body="", last_accepted_hash=ACCEPTED + "\n")
    with pytest.raises(ValidationError):
        CorrectionRemoval(section="mentions", key="key", source="../note.md")
    # Literal POSIX source names are keys, like ManifestEntry.sources.
    assert CorrectionRemoval(section="mentions", key="key", source="C:\\note.md").source == "C:\\note.md"
    with pytest.raises(ValidationError):
        CorrectionReplacement(section="summary", text="", extra=True)
    with pytest.raises(ValidationError):
        CorrectionState(baseline_body="").baseline_body = "mutated"

from datetime import UTC, datetime
from hashlib import sha256

import pytest

from archivist.corrections import apply_replacements, classify_edit, exclusions_for
from archivist.extraction import ExcludedAssociation
from archivist.facts import AliasRow
from archivist.generated import WARNING, render_generated
from archivist.scan import CorrectionRemoval, CorrectionState, ManifestKind

_FINGERPRINT = "sha256:" + "1" * 64
_CHANGED = "sha256:" + "2" * 64
_TIME = datetime(2026, 12, 13, tzinfo=UTC)
_FIRST = "- 2026-12-12 — the wrong Grimble — [[recording.m4a#00:03:12|audio]]"
_SECOND = "- 2026-12-13 — an unrelated fact — [[other|other]]"
_ENTITY = f"**Status:** Generated\n\n## Mentions\n\n{_FIRST}\n{_SECOND}"
_RULE = CorrectionRemoval(
    section="mentions", key="stable-mention-key", entity="Grimble",
    entity_type="place", quote="the wrong Grimble", source="recording.m4a.md",
)
_ALIAS_COMMENT = "<!-- You may edit this file to correct aliases. -->"


def _render(kind: ManifestKind, body: str, *, title: str = "Grimble", aliases=()) -> str:
    return render_generated(
        kind=kind, title=title, body=body, generated=_TIME, model="fake",
        source="recording.m4a" if kind == "companion" else None,
        source_hash=_FINGERPRINT if kind == "companion" else None,
        extra={"aliases": aliases} if aliases else {},
        comment=_ALIAS_COMMENT if kind == "aliases" else WARNING,
    )


def _state(body: str) -> CorrectionState:
    return CorrectionState(baseline_body=body, source_fingerprint=_FINGERPRINT)


def _entity_edit(text: str, *, baseline: str = _ENTITY):
    return classify_edit(
        "entity", _state(baseline), text.encode(), title="Grimble",
        trusted_mentions={_FIRST: _RULE},
    )


def test_exact_mention_removal_and_verbatim_status_are_independent():
    edited = _render("entity", _ENTITY).replace(_FIRST + "\n", "")
    edited = edited.replace("Generated", "  Uncertain — see [[source]]  ")
    result = _entity_edit(edited)
    assert result.issue is None
    assert result.observed_hash == "sha256:" + sha256(edited.encode()).hexdigest()
    assert result.removals == (_RULE,)
    assert not result.repairs
    state = _state(_ENTITY).model_copy(update={"replacements": result.replacements})
    values = {"status": "a fresh generation"}
    assert apply_replacements(state, values, source_fingerprint=_FINGERPRINT) == {
        "status": "  Uncertain — see [[source]]  "
    }
    assert apply_replacements(state, values, source_fingerprint=_CHANGED) == values
    assert apply_replacements(state, values, source_fingerprint=None) == values
    assert exclusions_for("recording.m4a.md", result.removals) == (
        ExcludedAssociation(entity="Grimble", type="place", quote="the wrong Grimble"),
    )
    assert exclusions_for("recording.m4a", result.removals) == ()
    assert exclusions_for("other.md", result.removals) == ()


@pytest.mark.parametrize("mutation", [
    lambda text: text.replace("## Mentions\n", "").replace(_FIRST + "\n", ""),
    lambda text: text.replace("## Mentions", "## Mentionz").replace(_FIRST + "\n", ""),
    lambda text: text.replace(_FIRST + "\n", "").replace("an unrelated", "a changed"),
    lambda text: text.replace(_FIRST + "\n", "").replace(_SECOND + "\n", ""),
    lambda text: text.replace(WARNING + "\n", "").replace(_FIRST + "\n", ""),
    lambda text: text.replace(_FIRST + "\n" + _SECOND, _SECOND + "\n" + _FIRST),
    lambda text: text.replace("model: fake", "model: fake\nmodel: second"),
    lambda text: text.replace("model: fake", "model: !!python/object:builtins.object {}"),
    lambda text: text.replace("model: fake", "model: *ref"),
    lambda text: text.replace("model: fake", "model: fake # keep this user text"),
])
def test_unclear_structure_or_untrusted_mentions_are_atomic(mutation):
    edited = mutation(_render("entity", _ENTITY)).replace("Generated", "new status")
    result = _entity_edit(edited)
    assert result.issue is not None, edited
    assert not (result.removals or result.replacements or result.repairs)


def test_duplicate_rendered_mention_is_not_identifiable():
    before = f"## Mentions\n\n{_FIRST}\n{_FIRST}"
    edited = _render("entity", f"## Mentions\n\n{_FIRST}")
    result = _entity_edit(edited, baseline=before)
    assert result.issue is not None
    assert not result.removals


@pytest.mark.parametrize("wrapper_edit, expected", [
    (lambda text: text.replace(WARNING + "\n", ""), "generated warning"),
    (lambda text: text.removeprefix("---\n"), "opening frontmatter delimiter"),
    (lambda text: text.replace("\n---\n", "\n", 1), "closing frontmatter delimiter"),
    (lambda text: text[text.index(WARNING):], "frontmatter"),
    (lambda text: text.replace("# Grimble\n", ""), "generated title"),
    (lambda text: text.replace("## Mentions\n", ""), "## Mentions"),
])
def test_recovers_missing_known_markers_without_losing_edit(wrapper_edit, expected):
    edited = wrapper_edit(_render("entity", _ENTITY)).replace("Generated", "new status")
    result = _entity_edit(edited)
    assert result.issue is None, result.issue
    assert expected in result.repairs
    assert tuple(item.text for item in result.replacements) == ("new status",)
    assert not result.removals


def test_status_can_be_cleared_or_added_but_not_reinterpreted_as_multiline():
    before = "## Mentions"
    added = _entity_edit(_render("entity", "**Status:** Present\n\n" + before), baseline=before)
    assert added.replacements[0].text == "Present"
    cleared = _entity_edit(_render("entity", before), baseline="**Status:** Present\n\n" + before)
    assert cleared.replacements[0].text == ""
    unclear = _entity_edit(_render("entity", "**Status:** Two\nlines\n\n" + before), baseline=before)
    assert unclear.issue is not None
    assert not unclear.replacements


def test_summary_preserves_multiline_markdown_and_exact_generated_tail():
    tail = "## Contents\n\n- [[Child|Child]]"
    before = "Original summary\n\n" + tail
    replacement = "Indents, punctuation, and spaces  \n\n  **literal**"
    edited = _render("folder_summary", replacement + "\n\n" + tail)
    result = classify_edit("folder_summary", _state(before), edited.encode(), title="Grimble")
    assert result.issue is None
    assert result.replacements[0].text == replacement
    assert result.replacements[0].section == "summary"
    assert not result.removals

    changed_links = edited.replace("[[Child|Child]]", "[[Different|Child]]")
    result = classify_edit("folder_summary", _state(before), changed_links.encode(), title="Grimble")
    assert result.issue is not None
    assert not result.replacements


@pytest.mark.parametrize("generated_entities", [True, False])
def test_transcription_uses_only_the_writers_trailing_entities_section(generated_entities):
    content = "## Entities\n\nNative transcription heading\n\n### Page 2\nOriginal"
    section = "\n\n## Entities\n\n- [[_Thing|Thing]]" if generated_entities else ""
    edited = _render("companion", content.replace("Original", "  corrected  ") + section)
    result = classify_edit(
        "companion", _state(content + section), edited.encode(), title="Grimble",
        transcription=True, companion_entities=generated_entities,
    )
    assert result.issue is None
    assert result.replacements[0].section == "transcription"
    assert result.replacements[0].text == content.replace("Original", "  corrected  ")


@pytest.mark.parametrize(("kind", "heading", "section"), [
    ("folder_summary", "## Contents", "summary"),
    ("companion", "## Entities", "transcription"),
])
def test_generated_markdown_fallback_bullets_are_fixed_text(kind: ManifestKind, heading: str, section: str):
    bullet = r"- [Name \_ with punctuation](<../Folder%5Bunsafe%5D/_Name.md>)"
    tail = f"\n\n{heading}\n\n{bullet}\n- [[Other|Other]]"
    state = _state("Original" + tail)

    def classify(edited: str):
        return classify_edit(
            kind, state, edited.encode(), title="Grimble",
            transcription=kind == "companion", companion_entities=kind == "companion",
        )

    edited = _render(kind, "  verbatim  " + tail)
    result = classify(edited)
    assert result.issue is None
    assert [(item.section, item.text) for item in result.replacements] == [(section, "  verbatim  ")]
    assert not result.removals

    # A target change, even to another well-formed fallback, is not a text edit.
    changed_target = edited.replace("%5Bunsafe%5D", "%5Belsewhere%5D")
    unresolved = classify(changed_target)
    assert unresolved.issue is not None
    assert not (unresolved.removals or unresolved.replacements)


def test_removed_markdown_fallback_mention_uses_only_the_trusted_rule():
    mention = r"- 2026-12-12 — wrong place — [Name](<Name%5B1%5D.md#At%20%5Bhome%5D>)"
    before = f"## Mentions\n\n{mention}"
    edited = _render("entity", "## Mentions").encode()
    unresolved = classify_edit("entity", _state(before), edited, title="Grimble")
    assert unresolved.issue is not None
    assert not unresolved.removals
    accepted = classify_edit(
        "entity", _state(before), edited, title="Grimble", trusted_mentions={mention: _RULE},
    )
    assert accepted.issue is None
    assert accepted.removals == (_RULE,)
    assert not exclusions_for("Name[1].md", accepted.removals)


def test_alias_move_is_authoritative_and_scoped_by_trusted_sources_only():
    before = "- Town: Grimble, Anywhere\n- NPC: Somebody"
    after = "- Town: Anywhere\n- NPC: Grimble"
    scoped = CorrectionRemoval(
        section="aliases", key="town:grimble", entity="Town", entity_type="place",
        alias="Grimble", source="source.md",
    )
    result = classify_edit(
        "aliases", _state(before), _render("aliases", after, title="Aliases").encode(),
        title="Aliases", trusted_aliases=(scoped,),
    )
    assert result.issue is None
    assert result.user_managed_aliases
    assert result.alias_rows == (
        AliasRow(name="Town", aliases=("Anywhere",)), AliasRow(name="NPC", aliases=("Grimble",)),
    )
    assert scoped in result.removals
    assert any(rule.entity == "NPC" and rule.alias == "Somebody" for rule in result.removals)
    assert exclusions_for("source.md", result.removals) == (
        ExcludedAssociation(entity="Town", alias="Grimble", type="place"),
    )
    assert not exclusions_for("other.md", result.removals)


def test_explicit_empty_alias_list_removes_last_pair():
    result = classify_edit(
        "aliases", _state("- Town: Grimble"),
        _render("aliases", "- Town:", title="Aliases").encode(), title="Aliases",
    )
    assert result.issue is None
    assert tuple(rule.alias for rule in result.removals) == ("Grimble",)


@pytest.mark.parametrize("body", ["- Town Anywhere", "- Town: Anywhere,", "- NPC: x\n- npc: y"])
def test_invalid_alias_rows_do_not_suppress_or_publish_any_aliases(body):
    state = _state("- Town: Grimble, Anywhere").model_copy(update={"user_managed_aliases": True})
    result = classify_edit(
        "aliases", state, _render("aliases", body, title="Aliases").encode(), title="Aliases",
    )
    assert result.issue is not None
    assert result.user_managed_aliases  # previously managed files remain protected
    assert result.alias_rows is None
    assert not result.removals


def test_entity_frontmatter_alias_deletion_requires_trusted_baseline_list():
    before = "## Mentions"
    edited = _render("entity", before, aliases=("Survives",))
    result = classify_edit(
        "entity", _state(before), edited.encode(), title="Grimble", entity_aliases=("Survives", "Old"),
    )
    assert result.issue is None
    assert tuple(rule.alias for rule in result.removals) == ("Old",)
    assert not exclusions_for("any.md", result.removals)


def test_missing_baseline_fingerprint_or_utf8_is_unresolved_without_candidates():
    for state, raw in [
        (None, _render("entity", _ENTITY).encode()),
        (_state(_ENTITY), b"\xff"),
        (CorrectionState(baseline_body=_ENTITY), _render("entity", _ENTITY.replace("Generated", "New")).encode()),
    ]:
        result = classify_edit("entity", state, raw, title="Grimble")
        assert result.issue is not None
        assert not (result.repairs or result.removals or result.replacements)

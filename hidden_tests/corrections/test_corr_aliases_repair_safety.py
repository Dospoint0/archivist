"""D58 phase 2: _aliases.md, transcriptions, structural repair, unsafe edits, races, v1 manifests.

Contract: docs/contracts/writers.md "Phase 2: correction reconciliation" and "Implemented API",
docs/contracts/generated.md "Correction-aware publication"; SPEC D58, D100, D101, S-3, S-8.
"""

from __future__ import annotations

import json

import pytest

from corrections_helpers import (
    DASH,
    MODEL,
    T2,
    T3,
    S,
    W,
    F,
    check,
    check_true,
    ent,
    fact,
    problems_mention,
    report_problems,
    result,
    sha_bytes,
    snapshot_bytes,
    strip_generated,
)

PAGE = "camp/_Grimble.md"
ALIASES = "camp/_aliases.md"
ROW = "- Grimble: Grim, Old G"
A_ALE = f"- 2026-01-01 {DASH} Grimble likes ale. {DASH} [[camp/a.md|a]]"
A_INN = f"- 2026-01-01 {DASH} Grimble runs the inn. {DASH} [[camp/a.md|a]]"
STATUS = {"entity:grimble": "Innkeeper"}


def a_result(aliases=("Grim", "Old G"), extra=()):
    facts = [
        fact("Grimble", "camp/a.md", "2026-01-01", "Grimble runs the inn.", position=0),
        fact("Grimble", "camp/a.md", "2026-01-01", "Grimble likes ale.", position=1),
        fact("Smaug", "camp/a.md", "2026-01-01", "Smaug sleeps.", position=2),
    ]
    for i, text in enumerate(extra):
        facts.append(fact("Grimble", "camp/a.md", "2026-01-01", text, position=3 + i))
    return result("camp/a.md", [ent("Grimble", aliases=aliases), ent("Smaug", "creature")], facts)


def grim_result(name="Grim"):
    return result("camp/c.md", [ent(name)], [fact(name, "camp/c.md", "2026-01-03", f"{name} fixed a cart.")])


def setup(cv):
    cv.put("camp/a.md", "Grimble runs the inn. Grimble likes ale. Smaug sleeps.\n")
    run = cv.csync(put=[a_result()], statuses=STATUS, summaries=[cv.summary("camp", "Camp summary.")])
    check("initial write has no problems", "setup", {"issues": (), "errors": (), "kept_edited": (), "repairs": ()},
          report_problems(run))
    text = cv.read(ALIASES)
    check_true("initial alias row", ROW, ROW in text.split("\n"), "row present", text)
    return run


def header_aliases(cv, rel):
    from writers_helpers import split_generated

    header, _ = split_generated(cv.read(rel))
    return tuple(header.get("aliases") or ())


def pending(run):
    return {(p.file, p.entity, p.alias) for p in run.report.pending_aliases}


# ----------------------------------------------------------------------------- aliases (D100, D101)
def test_deleted_alias_unmerges_and_never_returns(cv):
    setup(cv)
    cv.edit(ALIASES, ROW, "- Grimble: Old G")
    edited = cv.raw(ALIASES)
    run = cv.csync(statuses=STATUS, now=T2)
    check("no issue/error for an alias deletion", ALIASES, False,
          ALIASES in [i.path for i in run.read.issues] or ALIASES in [e.path for e in run.report.errors])
    check("edited _aliases.md never rewritten (D101)", ALIASES, edited, cv.raw(ALIASES))
    check("scan clean after acknowledging the edited aliases file", "scan", (), tuple(cv.scan().edited))
    check_true("deleted alias gone from the entity page", PAGE, "Grim" not in header_aliases(cv, PAGE),
               "no Grim alias", header_aliases(cv, PAGE))
    # extraction proposes the deleted alias again, plus a separate 'Grim' entity elsewhere
    cv.put("camp/a.md", "Grimble runs the inn. Grimble likes ale. Smaug sleeps. Grimble bought a boat.\n")
    cv.put("camp/c.md", "Grim fixed a cart.\n")
    run = cv.csync(put=[a_result(extra=("Grimble bought a boat.",)), grim_result()], statuses=STATUS, now=T3)
    check("edited _aliases.md still byte-identical", ALIASES, edited, cv.raw(ALIASES))
    check_true("deleted alias not re-added via extraction", PAGE, "Grim" not in header_aliases(cv, PAGE),
               "no Grim alias", header_aliases(cv, PAGE))
    page = cv.read(PAGE)
    check_true("Grim's fact not merged into Grimble", PAGE, "Grim fixed a cart." not in page, "not merged", page)
    check_true("Grim keeps its own page", "camp/_Grim.md", cv.exists("camp/_Grim.md"), "page exists",
               sorted(snapshot_bytes(cv.root)))
    check_true("deleted alias not proposed as pending (alias discovery)", "pending",
               (ALIASES, "Grimble", "Grim") not in pending(run), "no pending Grim", pending(run))


def test_reassigned_alias_moves_to_other_entity(cv):
    setup(cv)
    cv.edit(ALIASES, ROW + "\n", "- Grimble: Old G\n- Smaug: Grim\n")
    edited = cv.raw(ALIASES)
    cv.put("camp/c.md", "Grim fixed a cart.\n")
    run = cv.csync(put=[grim_result()], statuses=STATUS, now=T2)
    check("edited _aliases.md never rewritten", ALIASES, edited, cv.raw(ALIASES))
    check("no write errors", "reassign", (), run.report.errors)
    check_true("Grim no longer an alias of Grimble", PAGE, "Grim" not in header_aliases(cv, PAGE), "absent",
               header_aliases(cv, PAGE))
    smaug = cv.read("camp/_Smaug.md")
    check_true("Grim merged into Smaug (D100: moving reassigns)", "camp/_Smaug.md",
               "Grim fixed a cart." in smaug and "Grim" in header_aliases(cv, "camp/_Smaug.md"), "merged", smaug)
    check_true("Grim not merged into Grimble", PAGE, "Grim fixed a cart." not in cv.read(PAGE), "absent", cv.read(PAGE))
    # a later re-extraction claiming Grim for Grimble again must not re-join them
    cv.put("camp/a.md", "Grimble runs the inn. Grimble likes ale. Smaug sleeps. Grimble bought a boat.\n")
    cv.csync(put=[a_result(extra=("Grimble bought a boat.",))], statuses=STATUS, now=T3)
    check_true("reassigned alias stays with Smaug after re-extraction", PAGE,
               "Grim fixed a cart." not in cv.read(PAGE) and "Grim" not in header_aliases(cv, PAGE), "absent",
               cv.read(PAGE))
    check("edited _aliases.md still byte-identical", ALIASES, edited, cv.raw(ALIASES))


def test_edited_aliases_authoritative_pending_and_never_removed(cv):
    setup(cv)
    cv.edit(ALIASES, ROW, "- Grimble: Grim, Innkeep, Old G")
    edited = cv.raw(ALIASES)
    cv.put("camp/c.md", "Innkeep fixed a cart.\n")
    cv.put("camp/a.md", "Grimble runs the inn. Grimble likes ale. Smaug sleeps. Grimbo waved.\n")
    run = cv.csync(put=[a_result(aliases=("Grim", "Grimbo", "Old G")), grim_result("Innkeep")], statuses=STATUS, now=T2)
    check("edited _aliases.md not rewritten", ALIASES, edited, cv.raw(ALIASES))
    check_true("user-added alias merges (user rows outrank extraction)", PAGE, "Innkeep fixed a cart." in cv.read(PAGE),
               "merged", cv.read(PAGE))
    check_true("new extracted alias appears on the entity page (D101)", PAGE, "Grimbo" in header_aliases(cv, PAGE),
               "Grimbo on page", header_aliases(cv, PAGE))
    check_true("new extracted alias reported as pending (D101)", "pending",
               (ALIASES, "Grimble", "Grimbo") in pending(run), "pending Grimbo", pending(run))
    check("scan clean after acknowledging", "scan", (), tuple(cv.scan().edited))
    # sticky user-managed flag: another sync still does not rewrite it
    run = cv.csync(statuses=STATUS, now=T3)
    check("still not rewritten on the next sync", ALIASES, edited, cv.raw(ALIASES))
    check_true("still pending on the next sync", "pending", (ALIASES, "Grimble", "Grimbo") in pending(run),
               "pending Grimbo", pending(run))
    # all sources of the folder disappear: the user-managed aliases file is never removed
    (cv.root / "camp/a.md").unlink()
    (cv.root / "camp/c.md").unlink()
    cv.csync(drop=["camp/a.md", "camp/c.md"], statuses=STATUS, now=T3.replace(year=2028))
    check_true("user-managed _aliases.md never removed", ALIASES, cv.exists(ALIASES), "file kept",
               sorted(snapshot_bytes(cv.root)))
    check("user-managed _aliases.md still byte-identical", ALIASES, edited, cv.raw(ALIASES))


def test_fresh_edit_of_acknowledged_aliases_becomes_dirty(cv):
    setup(cv)
    cv.edit(ALIASES, ROW, "- Grimble: Old G")
    cv.csync(statuses=STATUS, now=T2)
    check("clean after acknowledgement", "scan", (), tuple(cv.scan().edited))
    cv.edit(ALIASES, "- Grimble: Old G", "- Grimble: Old G, Grim")
    check("a fresh edit is dirty again", "scan", (ALIASES,), tuple(cv.scan().edited))
    edited = cv.raw(ALIASES)
    cv.csync(statuses=STATUS, now=T3)
    check("re-edited _aliases.md not rewritten", ALIASES, edited, cv.raw(ALIASES))
    check_true("re-added alias governs merging again", PAGE, "Grim" in header_aliases(cv, PAGE), "Grim present",
               header_aliases(cv, PAGE))


# ----------------------------------------------------------------------------- transcription replacement
def media_info(cv, data: bytes, body: str):
    cv.put("camp/rec.wav", data)
    return W().CompanionInfo(path="camp/rec.wav.md", source="camp/rec.wav", source_hash=sha_bytes(data),
                             model="fake-whisper", body=body, title="rec.wav")


def test_transcription_replacement_kept_then_regenerated_on_media_change(cv):
    cv.put("camp/a.md", "Grimble runs the inn.\n")
    cv.put("camp/rec.wav", b"RIFF-one")
    comp = cv.converter_companion("camp/rec.wav", "[00:00:01] The dragon sleeps.", model="fake-whisper")
    check("converter companion path", "camp/rec.wav", "camp/rec.wav.md", comp)
    cv.csync(put=[result("camp/a.md", [ent("Grimble")], [fact("Grimble", "camp/a.md", "2026-01-01", "Grimble runs the inn.")])],
             now=T2)
    edited = cv.edit(comp, "The dragon sleeps.", "The dragon Smaug sleeps soundly.")
    run = cv.csync(now=T3)
    check("no problem for a transcription replacement", comp, False, problems_mention(comp, run))
    check("transcription replacement kept verbatim", comp, strip_generated(edited), strip_generated(cv.read(comp)))
    check("scan clean after acceptance", "scan", (), tuple(cv.scan().edited))
    # the media changes later: the (acknowledged, now unedited) companion is rewritten by the converter
    cv.put("camp/rec.wav", b"RIFF-two")
    cv.converter_companion("camp/rec.wav", "[00:00:01] A new recording.", model="fake-whisper")
    run = cv.csync(now=T3.replace(year=2028))
    text = cv.read(comp)
    check("no problem after the media changed", comp, False, problems_mention(comp, run))
    check_true("transcription regenerated after the media changed (S-8)", comp,
               "[00:00:01] A new recording." in text and "Smaug sleeps soundly" not in text, "new transcript", text)


def test_transcription_edit_and_media_change_in_same_sync(cv):
    cv.put("camp/rec.wav", b"RIFF-one")
    comp = cv.converter_companion("camp/rec.wav", "[00:00:01] The dragon sleeps.", model="fake-whisper")
    cv.csync(now=T2)
    cv.edit(comp, "The dragon sleeps.", "The dragon Smaug sleeps soundly.")
    # the converter must not write over the edited companion; it hands the conversion to plan(converted=...)
    w, s, f = W(), S(), F()
    manifest = s.Manifest.load(cv.root)
    store = f.FactStore.load(cv.store_path)
    read = w.read_corrections(cv.root, manifest, results=store.results(), state=store.writer_state)
    check_true("accepted edit authorizes the companion", comp, read.authorization(comp) is not None,
               "authorization", read.authorization(comp))
    info = media_info(cv, b"RIFF-two", "[00:00:01] A new recording.")
    snap = w.snapshot(cv.root, manifest)
    p = w.plan(snap, store.results(), model=MODEL, state=store.writer_state, corrections=read, converted=[info])
    report = w.write(cv.root, manifest, p, store=store, now=T3, corrections=read)
    manifest.save()
    store.save()
    check("no write errors", comp, (), report.errors)
    text = cv.read(comp)
    check_true("source changed: transcription regenerated from the new conversion (S-8)", comp,
               "[00:00:01] A new recording." in text and "Smaug sleeps soundly" not in text, "new transcript", text)
    from writers_helpers import split_generated

    header, _ = split_generated(text)
    check("companion header carries the new media hash", comp, sha_bytes(b"RIFF-two"), header.get("source_hash"))
    check("scan clean", "scan", (), tuple(cv.scan().edited))


# ----------------------------------------------------------------------------- structural repair
def test_deleted_mentions_heading_is_repaired_and_user_text_kept(cv):
    setup(cv)
    cv.edit(PAGE, "**Status:** Innkeeper", "**Status:** Smuggler")
    cv.edit(PAGE, "## Mentions\n\n", "")
    run = cv.csync(statuses=STATUS, now=T2)
    repaired = {r.path: r.sections for r in run.report.repairs}
    check_true("structural repair reported (S-8)", PAGE, PAGE in repaired, "WriteRepair for the page", run.report.repairs)
    text = cv.read(PAGE).split("\n")
    check_true("required heading rebuilt", PAGE, "## Mentions" in text, "## Mentions", text)
    check_true("user status kept through repair", PAGE, "**Status:** Smuggler" in text, "user status", text)
    for line in (A_INN, A_ALE):
        check_true("mention lines kept", line, line in text, "present", text)
    check_true("mentions follow the rebuilt heading", PAGE,
               text.index("## Mentions") < text.index(A_INN), "heading before mentions", text)
    check("manifest acknowledges the repaired bytes", PAGE, sha_bytes(cv.raw(PAGE)), cv.entry(PAGE).hash)
    check("scan clean after repair", "scan", (), tuple(cv.scan().edited))


def test_deleted_frontmatter_marker_is_repaired(cv):
    setup(cv)
    cv.edit(PAGE, "archivist: entity\n", "")
    cv.edit(PAGE, "**Status:** Innkeeper", "**Status:** Smuggler")
    run = cv.csync(statuses=STATUS, now=T2)
    check_true("structural repair reported for the header", PAGE, PAGE in [r.path for r in run.report.repairs],
               "WriteRepair", report_problems(run))
    from writers_helpers import split_generated

    header, body = split_generated(cv.read(PAGE))
    check("marker rebuilt from trusted data", PAGE, "entity", header.get("archivist"))
    check_true("user status kept", PAGE, "**Status:** Smuggler" in body, "kept", body)


# ----------------------------------------------------------------------------- unsafe edits
def strip_correction_metadata(cv):
    path = cv.root / ".archivist" / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for entry in data["files"].values():
        entry.pop("correction", None)
    data["version"] = 1
    path.write_text(json.dumps(data), encoding="utf-8")


def test_v1_manifest_without_correction_metadata_loads_and_syncs(cv):
    setup(cv)
    strip_correction_metadata(cv)
    entry = S().Manifest.load(cv.root).get(PAGE)
    check("v1 entry loads without correction metadata", PAGE, None, entry.correction)
    before = snapshot_bytes(cv.root)
    run = cv.csync(statuses=STATUS, summaries=[cv.summary("camp", "Camp summary.")], now=T2)
    check("unedited v1 vault syncs without problems", "v1", {"issues": (), "errors": (), "kept_edited": (), "repairs": ()},
          report_problems(run))
    after = snapshot_bytes(cv.root)
    changed = sorted(k for k in before if k != ".archivist/manifest.json" and before[k] != after.get(k))
    check("no generated file rewritten for an unedited v1 vault", "v1", [], changed)


def test_edit_with_missing_baseline_left_untouched_and_reported(cv):
    setup(cv)
    strip_correction_metadata(cv)
    cv.edit(PAGE, A_ALE + "\n", "")
    edited = cv.raw(PAGE)
    run = cv.csync(statuses=STATUS, now=T2)
    check("edited file with no baseline left byte-identical", PAGE, edited, cv.raw(PAGE))
    check_true("actionable issue reported", PAGE, problems_mention(PAGE, run), "issue/error naming the page",
               report_problems(run))
    check_true("edit not silently acknowledged", "scan", PAGE in cv.scan().edited, "still edited", cv.scan().edited)


def test_broken_mention_delimiter_left_untouched_and_reported(cv):
    setup(cv)
    cv.edit(PAGE, A_ALE, "- 2026-01-01 Grimble likes ale [[camp/a.md|a]]")
    edited = cv.raw(PAGE)
    run = cv.csync(statuses=STATUS, now=T2)
    check("ambiguous edit left byte-identical", PAGE, edited, cv.raw(PAGE))
    check_true("ambiguous edit reported", PAGE, problems_mention(PAGE, run), "issue naming the page", report_problems(run))
    check_true("ambiguous edit not acknowledged", "scan", PAGE in cv.scan().edited, "still edited", cv.scan().edited)
    store = F().FactStore.load(cv.store_path)
    manifest = S().Manifest.load(cv.root)
    read = W().read_corrections(cv.root, manifest, results=store.results(), state=store.writer_state)
    check("no exclusion inferred from a broken line", "camp/a.md", (), read.exclusions("camp/a.md"))


# ----------------------------------------------------------------------------- object identity and races
def test_write_with_different_correction_read_raises(cv):
    setup(cv)
    w, s, f = W(), S(), F()
    manifest = s.Manifest.load(cv.root)
    store = f.FactStore.load(cv.store_path)
    read1 = w.read_corrections(cv.root, manifest, results=store.results(), state=store.writer_state)
    cv.edit(PAGE, A_ALE + "\n", "")
    read2 = w.read_corrections(cv.root, manifest, results=store.results(), state=store.writer_state)
    snap = w.snapshot(cv.root, manifest)
    p = w.plan(snap, store.results(), model=MODEL, state=store.writer_state, statuses=STATUS, corrections=read1)
    before = snapshot_bytes(cv.root)
    from archivist.errors import ArchivistError

    with pytest.raises(ArchivistError):
        w.write(cv.root, manifest, p, store=store, now=T2, corrections=read2)
    check("nothing written when the correction object differs", "write", before, snapshot_bytes(cv.root))


def test_edit_changed_between_read_and_write_is_not_overwritten(cv):
    setup(cv)
    w, s, f = W(), S(), F()
    cv.edit(PAGE, A_ALE + "\n", "")
    manifest = s.Manifest.load(cv.root)
    store = f.FactStore.load(cv.store_path)
    read = w.read_corrections(cv.root, manifest, results=store.results(), state=store.writer_state)
    check("first edit observed", PAGE, [PAGE], [e.path for e in read.edits])
    snap = w.snapshot(cv.root, manifest)
    p = w.plan(snap, store.results(), model=MODEL, state=store.writer_state, statuses=STATUS, corrections=read)
    # the user edits again before publication
    cv.edit(PAGE, "**Status:** Innkeeper", "**Status:** Changed my mind")
    second = cv.raw(PAGE)
    report = w.write(cv.root, manifest, p, store=store, now=T2, corrections=read)
    manifest.save()
    store.save()
    check("re-edited file not overwritten", PAGE, second, cv.raw(PAGE))
    reported = PAGE in report.kept_edited or PAGE in [e.path for e in report.errors]
    check_true("race reported", PAGE, reported, "kept_edited or errors names the page", report)
    check_true("second edit not acknowledged", "scan", PAGE in cv.scan().edited, "still edited", cv.scan().edited)
    # the next sync classifies the latest edit and accepts it
    run = cv.csync(statuses=STATUS, now=T3)
    text = cv.read(PAGE).split("\n")
    check_true("next sync accepts both corrections", PAGE,
               "**Status:** Changed my mind" in text and A_ALE not in text, "both kept", report_problems(run))

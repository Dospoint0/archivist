"""D58 phase 2: deleted Mention lines and text replacements on entity pages and folder summaries.

Contract: docs/contracts/writers.md "Phase 2: correction reconciliation" and "Implemented API";
SPEC D58, D102, S-3, S-8.
"""

from __future__ import annotations

from corrections_helpers import (
    DASH,
    T2,
    T3,
    check,
    check_true,
    ent,
    fact,
    problems_mention,
    report_problems,
    result,
    sha_bytes,
    strip_generated,
)

PAGE = "camp/_Grimble.md"
SUMMARY = "camp/camp.md"
A_ALE = f"- 2026-01-01 {DASH} Grimble likes ale. {DASH} [[camp/a.md|a]]"
A_INN = f"- 2026-01-01 {DASH} Grimble runs the inn. {DASH} [[camp/a.md|a]]"
B_MAP = f"- 2026-01-02 {DASH} Grimble sold a map. {DASH} [[camp/b.md|b]]"
B_ALE = f"- 2026-01-02 {DASH} Grimble likes ale. {DASH} [[camp/b.md|b]]"
A_BOAT = f"- 2026-01-01 {DASH} Grimble bought a boat. {DASH} [[camp/a.md|a]]"
STATUS = {"entity:grimble": "Innkeeper"}


def a_result(extra=()):
    facts = [
        fact("Grimble", "camp/a.md", "2026-01-01", "Grimble runs the inn.", position=0),
        fact("Grimble", "camp/a.md", "2026-01-01", "Grimble likes ale.", position=1),
        fact("Smaug", "camp/a.md", "2026-01-01", "Smaug sleeps.", position=2),
    ]
    for i, text in enumerate(extra):
        facts.append(fact("Grimble", "camp/a.md", "2026-01-01", text, position=3 + i))
    return result("camp/a.md", [ent("Grimble", aliases=("Grim",)), ent("Smaug", "creature")], facts)


def b_result(extra=()):
    facts = [
        fact("Grimble", "camp/b.md", "2026-01-02", "Grimble sold a map.", position=0),
        fact("Grimble", "camp/b.md", "2026-01-02", "Grimble likes ale.", position=1),
    ]
    for i, text in enumerate(extra):
        facts.append(fact("Grimble", "camp/b.md", "2026-01-02", text, position=2 + i))
    return result("camp/b.md", [ent("Grimble")], facts)


def setup(cv):
    cv.put("camp/a.md", "Grimble runs the inn. Grimble likes ale. Smaug sleeps.\n")
    cv.put("camp/b.md", "Grimble sold a map. Grimble likes ale.\n")
    run = cv.csync(put=[a_result(), b_result()], statuses=STATUS,
                   summaries=[cv.summary("camp", "Camp summary.")])
    check("initial correction-aware write has no problems", "setup", {"issues": (), "errors": (), "kept_edited": (), "repairs": ()},
          report_problems(run))
    page = cv.read(PAGE)
    for line in (A_INN, A_ALE, B_MAP, B_ALE, "**Status:** Innkeeper"):
        check_true("initial entity page line", line, line in page.split("\n"), "line present", page)
    return run


def lines(text):
    return text.split("\n")


# ----------------------------------------------------------------------------- baseline
def test_initial_unedited_write_records_trusted_baseline(cv):
    setup(cv)
    for path in (PAGE, SUMMARY, "camp/a.md.md", "camp/_aliases.md"):
        entry = cv.entry(path)
        check_true("owned entry carries correction metadata after a correction-aware write", path,
                   entry is not None and entry.correction is not None, "entry.correction set", entry)
        check("last accepted hash is the written hash", path, sha_bytes(cv.raw(path)), entry.correction.last_accepted_hash)
        check("manifest hash is the written hash", path, sha_bytes(cv.raw(path)), entry.hash)
    check("scan sees no edited file after the first write", "scan", (), tuple(cv.scan().edited))


def test_unedited_resync_is_a_noop(cv):
    setup(cv)
    before = cv.raw(PAGE)
    run = cv.csync(statuses=STATUS, summaries=[cv.summary("camp", "Camp summary.")], now=T2)
    check("no edits observed", "resync", (), run.read.edits)
    check("unedited page untouched (P-40)", PAGE, before, cv.raw(PAGE))
    check("no repairs on an unedited vault", "resync", (), run.report.repairs)


# ----------------------------------------------------------------------------- deleted mention
def delete_a_ale(cv):
    return cv.edit(PAGE, A_ALE + "\n", "")


def test_deleted_mention_is_accepted_and_kept_verbatim(cv):
    setup(cv)
    edited = delete_a_ale(cv)
    check("scan reports the manual edit before sync", "scan", (PAGE,), tuple(cv.scan().edited))
    run = cv.csync(statuses=STATUS, summaries=[cv.summary("camp", "Camp summary.")], now=T2)
    check("the edit is observed", PAGE, [PAGE], [e.path for e in run.read.edits])
    check("no issue for a clean Mention deletion", PAGE, False, problems_mention(PAGE, run))
    check("edited page kept verbatim (apart from generated:)", PAGE, strip_generated(edited),
          strip_generated(cv.read(PAGE)))
    check("manifest acknowledges the edited bytes", PAGE, sha_bytes(cv.raw(PAGE)), cv.entry(PAGE).hash)
    check("scan no longer reports the page as edited", "scan", (), tuple(cv.scan().edited))
    # a further sync with the same stored facts must not bring the line back
    cv.csync(statuses=STATUS, summaries=[cv.summary("camp", "Camp summary.")], now=T3)
    check_true("deleted Mention stays deleted on the next sync", A_ALE, A_ALE not in lines(cv.read(PAGE)),
               "line absent", cv.read(PAGE))


def test_deleted_mention_becomes_source_scoped_exclusion(cv):
    setup(cv)
    delete_a_ale(cv)
    cv.csync(statuses=STATUS, now=T2)
    # A fresh read after acceptance: the removal is persistent, not tied to the edit observation.
    from corrections_helpers import S, W, F

    manifest = S().Manifest.load(cv.root)
    store = F().FactStore.load(cv.store_path)
    read = W().read_corrections(cv.root, manifest, results=store.results(), state=store.writer_state)
    excl = read.exclusions("camp/a.md")
    check_true("exclusion for the deleted Mention's source", "camp/a.md",
               any(x.entity.casefold() == "grimble" and (x.quote is None or x.quote == "Grimble likes ale.") for x in excl),
               "an ExcludedAssociation for Grimble / 'Grimble likes ale.'", excl)
    check_true("exclusion carries the trusted quote where identifiable", "camp/a.md",
               any(x.quote == "Grimble likes ale." for x in excl), "quote 'Grimble likes ale.'", excl)
    check("unrelated source gets no exclusion (same quote text in b.md)", "camp/b.md", (), read.exclusions("camp/b.md"))
    eff = {r.file: r for r in read.effective_results(store.results())}
    a_quotes = [f.quote for f in eff["camp/a.md"].facts if f.entity == "Grimble"]
    b_quotes = [f.quote for f in eff["camp/b.md"].facts if f.entity == "Grimble"]
    check_true("effective results drop the excluded stored fact", "camp/a.md", "Grimble likes ale." not in a_quotes,
               "quote removed", a_quotes)
    check_true("effective results keep the other a.md facts", "camp/a.md", "Grimble runs the inn." in a_quotes,
               "quote kept", a_quotes)
    check("unrelated b.md fact with identical text not suppressed", "camp/b.md",
          ["Grimble sold a map.", "Grimble likes ale."], b_quotes)
    smaug = [f.quote for f in eff["camp/a.md"].facts if f.entity == "Smaug"]
    check("unrelated entity in the same source not suppressed", "camp/a.md", ["Smaug sleeps."], smaug)
    stored = [f.quote for f in store.get("camp/a.md").facts if f.entity == "Grimble"]
    check_true("saved extraction record not mutated", "camp/a.md", "Grimble likes ale." in stored, "kept in store", stored)


def test_deleted_mention_never_returns_after_source_change(cv):
    setup(cv)
    delete_a_ale(cv)
    cv.csync(statuses=STATUS, now=T2)
    cv.put("camp/a.md", "Grimble runs the inn. Grimble likes ale. Smaug sleeps. Grimble bought a boat.\n")
    run = cv.csync(put=[a_result(extra=("Grimble bought a boat.",))], statuses=STATUS, now=T3)
    page = lines(cv.read(PAGE))
    check_true("re-extracted deleted association does not return (S-3)", A_ALE, A_ALE not in page, "line absent", page)
    for line in (A_INN, A_BOAT, B_MAP, B_ALE):
        check_true("other mentions regenerated / kept", line, line in page, "line present", page)
    check("no problems on regeneration", PAGE, False, problems_mention(PAGE, run))
    check("scan clean after regeneration", "scan", (), tuple(cv.scan().edited))


def test_deleted_mention_stays_out_when_another_source_changes(cv):
    setup(cv)
    delete_a_ale(cv)
    cv.csync(statuses=STATUS, now=T2)
    cv.put("camp/b.md", "Grimble sold a map. Grimble likes ale. Grimble sang.\n")
    cv.csync(put=[b_result(extra=("Grimble sang.",))], statuses=STATUS, now=T3)
    page = lines(cv.read(PAGE))
    check_true("unchanged source's stored fact stays suppressed", A_ALE, A_ALE not in page, "line absent", page)
    new_line = f"- 2026-01-02 {DASH} Grimble sang. {DASH} [[camp/b.md|b]]"
    for line in (A_INN, B_MAP, B_ALE, new_line):
        check_true("unrelated mentions present", line, line in page, "line present", page)


def test_deleted_mention_does_not_touch_unrelated_pages(cv):
    setup(cv)
    smaug_before = cv.read("camp/_Smaug.md")
    delete_a_ale(cv)
    cv.csync(statuses=STATUS, now=T2)
    check("unrelated entity page unchanged", "camp/_Smaug.md", smaug_before, cv.read("camp/_Smaug.md"))
    comp = cv.read("camp/a.md.md")
    check_true("companion of the source still links the entity", "camp/a.md.md", "[[camp/_Grimble|Grimble]]" in comp,
               "link present", comp)


# ----------------------------------------------------------------------------- status replacement
def test_status_replacement_kept_while_sources_unchanged_then_regenerated(cv):
    setup(cv)
    edited = cv.edit(PAGE, "**Status:** Innkeeper", "**Status:** Retired innkeeper, secretly a smuggler")
    run = cv.csync(statuses=STATUS, now=T2)
    check("no problem for a status replacement", PAGE, False, problems_mention(PAGE, run))
    check("status replacement kept verbatim", PAGE, strip_generated(edited), strip_generated(cv.read(PAGE)))
    check("scan clean after acceptance", "scan", (), tuple(cv.scan().edited))
    # another unchanged sync (the summarizer would not even run): still the user's text
    cv.csync(statuses=STATUS, now=T3)
    check_true("status replacement survives another sync", PAGE,
               "**Status:** Retired innkeeper, secretly a smuggler" in lines(cv.read(PAGE)), "user status", cv.read(PAGE))
    # the underlying source changes: regenerate the status
    cv.put("camp/a.md", "Grimble runs the inn. Grimble likes ale. Smaug sleeps. Grimble bought a boat.\n")
    cv.csync(put=[a_result(extra=("Grimble bought a boat.",))], statuses={"entity:grimble": "Boat owner"},
             now=T2.replace(year=2028))
    page = lines(cv.read(PAGE))
    check_true("status regenerated after the source changed (S-8)", PAGE, "**Status:** Boat owner" in page,
               "regenerated status", page)
    check_true("user status replaced on source change", PAGE,
               "**Status:** Retired innkeeper, secretly a smuggler" not in page, "old user status gone", page)


def test_status_replacement_and_mention_removal_together_then_source_change(cv):
    setup(cv)
    cv.edit(PAGE, "**Status:** Innkeeper", "**Status:** Smuggler")
    delete_a_ale(cv)
    run = cv.csync(statuses=STATUS, now=T2)
    check("no problem for two clean corrections", PAGE, False, problems_mention(PAGE, run))
    page = lines(cv.read(PAGE))
    check_true("both corrections kept", PAGE, "**Status:** Smuggler" in page and A_ALE not in page, "both", page)
    cv.put("camp/a.md", "Grimble runs the inn. Grimble likes ale. Smaug sleeps. Grimble bought a boat.\n")
    cv.csync(put=[a_result(extra=("Grimble bought a boat.",))], statuses={"entity:grimble": "Boat owner"}, now=T3)
    page = lines(cv.read(PAGE))
    check_true("removal reapplied after regeneration (S-8)", PAGE, A_ALE not in page and A_BOAT in page,
               "ale absent, boat present", page)
    check_true("status regenerated after source change", PAGE, "**Status:** Boat owner" in page, "new status", page)


# ----------------------------------------------------------------------------- folder summary replacement
def test_folder_summary_replacement_kept_then_regenerated(cv):
    setup(cv)
    edited = cv.edit(SUMMARY, "Camp summary.", "My own words about the camp.")
    run = cv.csync(statuses=STATUS, summaries=[cv.summary("camp", "Camp summary.")], now=T2)
    check("no problem for a summary replacement", SUMMARY, False, problems_mention(SUMMARY, run))
    check("summary replacement kept verbatim", SUMMARY, strip_generated(edited), strip_generated(cv.read(SUMMARY)))
    check("scan clean", "scan", (), tuple(cv.scan().edited))
    cv.put("camp/a.md", "Grimble runs the inn. Grimble likes ale. Smaug sleeps. Grimble bought a boat.\n")
    cv.csync(put=[a_result(extra=("Grimble bought a boat.",))], statuses=STATUS,
             summaries=[cv.summary("camp", "A fresh camp summary.")], now=T3)
    text = cv.read(SUMMARY)
    check_true("summary regenerated after a folder source changed", SUMMARY,
               "A fresh camp summary." in lines(text) and "My own words about the camp." not in text,
               "fresh summary only", text)
    check_true("contents section still present", SUMMARY, "## Contents" in lines(text), "## Contents", text)


# ----------------------------------------------------------------------------- unrelated files
def test_unrelated_files_not_rewritten_or_suppressed(cv):
    setup(cv)
    others = {p: cv.raw(p) for p in ("camp/_Smaug.md", "camp/b.md.md", "vault.md", "camp/a.md", "camp/b.md")}
    delete_a_ale(cv)
    cv.csync(statuses=STATUS, summaries=[cv.summary("camp", "Camp summary.")], now=T2)
    for p, data in others.items():
        check("unrelated file byte-identical", p, data, cv.raw(p))


# ----------------------------------------------------------------------------- retirement and D59
def test_retired_page_keeps_removals_when_identity_returns(cv):
    setup(cv)
    delete_a_ale(cv)
    cv.csync(statuses=STATUS, now=T2)
    # every Grimble source disappears: the page is retired (D102)
    (cv.root / "camp/a.md").unlink()
    (cv.root / "camp/b.md").unlink()
    run = cv.csync(drop=["camp/a.md", "camp/b.md"], now=T3)
    check_true("page with no mentions removed", PAGE, not cv.exists(PAGE), "page gone", run.report)
    # the same sources come back with the same facts
    cv.put("camp/a.md", "Grimble runs the inn. Grimble likes ale. Smaug sleeps.\n")
    cv.put("camp/b.md", "Grimble sold a map. Grimble likes ale.\n")
    cv.csync(put=[a_result(), b_result()], statuses=STATUS, now=T3.replace(year=2028))
    page = lines(cv.read(PAGE))
    check_true("tombstoned removal still applies when the identity returns", A_ALE, A_ALE not in page,
               "line absent", page)
    for line in (A_INN, B_MAP, B_ALE):
        check_true("other mentions back", line, line in page, "present", page)


def test_deleted_page_recreated_with_corrections_applied(cv):
    setup(cv)
    cv.edit(PAGE, "**Status:** Innkeeper", "**Status:** Smuggler")
    delete_a_ale(cv)
    cv.csync(statuses=STATUS, now=T2)
    (cv.root / PAGE).unlink()
    run = cv.csync(statuses=STATUS, now=T3)
    check_true("deleted generated page recreated (D59)", PAGE, cv.exists(PAGE), "exists", run.report)
    page = lines(cv.read(PAGE))
    check_true("removal reapplied on recreation", A_ALE, A_ALE not in page and A_INN in page, "ale absent", page)
    check_true("status replacement reapplied (sources unchanged)", PAGE, "**Status:** Smuggler" in page,
               "user status", page)

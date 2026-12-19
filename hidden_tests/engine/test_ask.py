import json

import pytest

from .helpers import completion, eq, hit, tree


QUESTION = "What happened at the archive?"
FIRST = "The archive door opened."
SECOND = "A bell rang twice."


@pytest.fixture
def published(engine, rig):
    rig.note("route.md", f"## Arrival\n\n{FIRST}\n\n{SECOND}\n")
    eq("seed index for queries", engine.sync(rig.root).errors, ())
    rig.models.events.clear()
    rig.index.hits = (hit(1, FIRST), hit(2, SECOND))  # distinct chunks at one citation location
    return engine


def test_ask_without_index_and_blank_ask_do_not_build_models_or_write(engine, rig):
    rig.note("route.md", FIRST)
    before = tree(rig.workspace)
    for question in (QUESTION, " \t "):
        result = engine.ask(rig.root, question)
        eq(question, (result.status, result.claims, result.closest_note), ("not_found", (), None))
    eq("ask with no index", (rig.builds, rig.index.opens), (0, []))
    eq("queries before sync are read-only", tree(rig.workspace), before)


def test_blank_question_does_not_search_a_published_index(published, rig):
    result = published.ask(rig.root, " \t ")
    eq("blank question with an existing index", (result.status, result.claims, result.closest_note),
       ("not_found", (), None))
    eq("blank question never borrows ask models nor calls search", (rig.models.events, rig.index.searches), ([], []))


def test_empty_search_returns_not_found_without_completion(published, rig):
    rig.index.hits = ()
    result = published.ask(rig.root, QUESTION)
    eq("empty search", (result.status, result.claims, result.closest_note), ("not_found", (), None))
    eq("search once without answer completion", (rig.index.searches, rig.models.answer.calls), ([QUESTION], []))
    eq("release the ask group after empty search", rig.models.events, [("enter", "ask"), ("leave", "ask")])


def test_retry_only_verifies_selected_chunk_and_drops_first_attempt_claims(published, rig):
    invalid_paraphrase = "The archive became accessible."
    rig.models.responses = [
        completion((FIRST, FIRST, 0), (invalid_paraphrase, FIRST, 0)),
        completion((SECOND, SECOND, 1), (FIRST, FIRST, 1)),
    ]
    before = tree(rig.root)
    result = published.ask(rig.root, QUESTION)
    eq("only approval from the second draft survives; same-heading neighbor is not evidence",
       (result.status, result.summary, tuple(c.text for c in result.claims), result.closest_note),
       ("partial", SECOND, (SECOND,), None))
    eq("second draft citation location", (result.claims[0].source.file, result.claims[0].source.location.heading),
       ("route.md", "Arrival"))
    eq("initial generation plus precisely one retry", len(rig.models.answer.calls), 2)
    initial, retry = map(json.loads, rig.models.answer.calls)
    eq("initial request has no prior failed claims", initial["failed_claims"], [])
    eq("retry includes only verification failures", [claim["text"] for claim in retry["failed_claims"]],
       [invalid_paraphrase])
    eq("single search and a single model batch for both attempts", (rig.index.searches, rig.models.events),
       ([QUESTION], [("enter", "ask"), ("leave", "ask")]))
    eq("ask must not write vault files", tree(rig.root), before)


@pytest.mark.parametrize("invalid", ["{malformed", '{"claims":[]}', '{"claims":[{"text":"bad","quote":"bad","passage":4}]}'])
def test_invalid_or_no_claim_draft_retries_when_there_is_evidence(published, rig, invalid):
    rig.models.responses = [invalid, completion((SECOND, SECOND, 1))]
    result = published.ask(rig.root, QUESTION)
    eq(invalid, (result.status, result.summary, tuple(c.quote for c in result.claims), result.closest_note),
       ("verified", SECOND, (SECOND,), None))
    eq(invalid, (rig.index.searches, len(rig.models.answer.calls)), ([QUESTION], 2))


def test_no_verified_claim_on_retry_offers_closest_note(published, rig):
    unsupported = completion(("A wolf was there.", "A wolf was there.", 0))
    rig.models.responses = [unsupported, unsupported]
    result = published.ask(rig.root, QUESTION)
    eq("two unsupported drafts", (result.status, result.claims, result.closest_note), ("not_found", (), "route.md"))
    eq("no third answer generation or repeated search", (len(rig.models.answer.calls), rig.index.searches),
       (2, [QUESTION]))


def test_opted_in_support_callback_allows_a_grounded_paraphrase(published, rig):
    paraphrase = "The entrance was open."
    checked = []

    def support(claim, text):
        checked.append((claim.text, claim.quote, text))
        return True

    rig.models.support_check = support
    rig.models.responses = [completion((paraphrase, FIRST, 0))]
    result = published.ask(rig.root, QUESTION)
    eq("semantically supported paraphrase", (result.status, result.summary), ("verified", paraphrase))
    eq("qualified support check receives exact selected chunk", checked, [(paraphrase, FIRST, FIRST)])
    eq("no retry for accepted claim", len(rig.models.answer.calls), 1)


def test_runtime_failure_is_not_a_not_found_answer(published, rig):
    failure = RuntimeError("fake answer runtime died")
    rig.models.responses = [failure]
    caught = None
    try:
        published.ask(rig.root, QUESTION)
    except RuntimeError as exc:
        caught = exc
    eq("answer runtime failure propagates unchanged", caught, failure)
    eq("failed answer is not retried", len(rig.models.answer.calls), 1)
    eq("release ask batch on exception", rig.models.events, [("enter", "ask"), ("leave", "ask")])


def test_followups_reuse_cached_index_and_close_is_idempotent(published, rig):
    old_opens = len(rig.index.opens)
    rig.models.responses = [completion((FIRST, FIRST, 0)), completion((SECOND, SECOND, 1))]
    statuses = [published.ask(rig.root, q).status for q in (QUESTION, "And what did we hear?")]
    eq("two follow-up answers", statuses, ["verified", "verified"])
    # Sync may have left the cached, compatible handle open; at most one query open is needed.
    eq("at most one open across follow-ups", len(rig.index.opens) - old_opens in (0, 1), True)
    closes_before = len(rig.index.closed)
    published.close()
    published.close()
    eq("close cached index and models exactly once", (len(rig.index.closed) - closes_before, rig.models.close_count),
       (1, 1))

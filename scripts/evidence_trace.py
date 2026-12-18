"""Offline provenance for the original GGUF draft and verification baseline.

Index: candidate, ranked, passage_from_row, resolve, RecordingModel, explicit_abstention,
verify_draft, run_draft.
"""

import hashlib
import json
from time import perf_counter_ns

from archivist.answer import AnswerModel, DraftAttempt, draft_attempt
from archivist.engine import AskModels, extractive_check
from archivist.search import SearchIndex, search
from archivist.types import Answer, Passage
from archivist.verify import check_claim
from scripts.benchmark_gguf import RETRIEVAL_K


def candidate(sources: dict[str, str], passage: Passage, start: int, end: int) -> dict:
    """In raw note and absolute character range. Out stable span for offline citation, rejecting invalid ranges."""
    source = sources[passage.file]
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(source):
        raise ValueError("invalid source offsets")
    digest = hashlib.sha256(source.encode()).hexdigest()
    location = passage.location.model_dump(mode="json")
    identity = json.dumps([passage.file, location, digest, start, end], sort_keys=True)
    return dict(id=hashlib.sha256(identity.encode()).hexdigest()[:16], file=passage.file,
                location=location, sha256=digest, start=start, end=end,
                text=source[start:end], score=passage.score)


def ranked(sources: dict[str, str], passages: tuple[Passage, ...]) -> list[dict]:
    """In ranked chunks. Out ordered citations. Reject ambiguous or stale chunks to avoid guessing offsets."""
    rows = []
    for passage in passages:
        source = sources[passage.file]
        start = source.find(passage.text)
        if start < 0 or source.find(passage.text, start + 1) != -1:
            raise ValueError(f"missing or ambiguous passage in {passage.file}")
        rows.append(candidate(sources, passage, start, start + len(passage.text)))
    return rows


def passage_from_row(row):
    """In saved slice. Out baseline passage without study-specific provenance fields."""
    return Passage.model_validate({k: row[k] for k in ("file", "location", "text", "score")})


def resolve(sources: dict[str, str], candidates: list[dict], chosen: list[str]) -> list[dict]:
    """In trusted candidate pool and model IDs. Out exact source slices. Reject ambiguous IDs or snapshot drift."""
    by_id = {row["id"]: row for row in candidates}
    if len(by_id) != len(candidates):
        raise ValueError("duplicate candidate ID")
    if (not isinstance(chosen, list) or any(type(i) is not str or i not in by_id for i in chosen)
            or len(set(chosen)) != len(chosen)):
        raise ValueError("invalid or duplicate selection")
    quotes = []
    for key in chosen:
        row = by_id[key]
        passage = passage_from_row(row)
        exact = candidate(sources, passage, row["start"], row["end"])
        if exact["id"] != key or exact["sha256"] != row["sha256"] or exact["text"] != row["text"]:
            raise ValueError("source slice or snapshot changed")
        quotes.append(exact)
    return quotes


class RecordingModel:
    def __init__(self, model: AnswerModel, log: dict, rows: list[dict]):
        """In resident answer model and trace. Out proxy retaining the real token budget and prompt order."""
        self.context_tokens = model.context_tokens
        self.count_messages = model.count_messages
        self.model, self.log, self.rows = model, log, rows

    def complete_json(self, system: str, user: str, **options) -> str:
        """In fitted prompt. Out unchanged response. Save order and raw draft before decoding, propagating errors."""
        self.log["order"] = [self.rows[p["index"]]["id"] for p in json.loads(user)["passages"]]
        self.log["raw"] = self.model.complete_json(system, user, **options)
        return self.log["raw"]


def explicit_abstention(raw: str | None) -> bool:
    """In final raw response. Out true only for a well-formed empty claims array to exclude decoder failures."""
    try:
        return raw is not None and json.loads(raw, object_pairs_hook=tuple) == (("claims", []),)
    except (ValueError, RecursionError):
        return False


def verify_draft(attempt: DraftAttempt, models: AskModels, sources: dict[str, str], rows: list[dict], log: dict):
    """In decoded claims and selected passages. Out held and failed lists. Record baseline decisions and exact slices."""
    held, failed = [], []
    support = models.support_check if models.support_check is not None else extractive_check
    for claim, passage in zip(attempt.draft.claims, attempt.evidence, strict=True):
        row = next(r for r in rows if r["file"] == passage.file and r["text"] == passage.text)
        accepted = check_claim(claim, (passage,), support_check=support)
        log["decisions"].append(dict(id=row["id"], claim=claim.model_dump(mode="json"), accepted=accepted))
        if accepted:
            held.append(claim)
            quote = claim.quote.strip()
            if quote in passage.text:
                start = row["start"] + passage.text.index(quote)
                log["quotes"].append(candidate(sources, passage, start, start + len(quote)))
        else:
            failed.append(claim)
    return held, failed


def run_draft(question: str, index: SearchIndex, models: AskModels, sources: dict[str, str], trace: dict,
              *, found=None) -> None:
    """In question, resident group and optional frozen search. Out JSON trace in place. Mirror ask_once and retain attempts even on failure."""
    trace.update(question=question, attempts=[], generation_ns=0, verification_ns=0)
    if found is None:
        start = perf_counter_ns()
        try:
            found = search(question, index, models.ranker, top_k=RETRIEVAL_K)
        finally:
            trace["retrieval_ns"] = perf_counter_ns() - start
    rows = trace["ranked"] = ranked(sources, found.passages)
    answer = Answer(summary="", claims=(), status="not_found", closest_note=found.closest_note)
    log = dict(raw=None, decisions=[], quotes=[], order=[])
    failed = []
    if rows:
        for retry in (False, True):
            log = dict(raw=None, decisions=[], quotes=[], order=[])
            trace["attempts"].append(log)
            model = RecordingModel(models.answer, log, rows)
            start = perf_counter_ns()
            try:
                draft = draft_attempt(question, found.passages, model, extractive=models.support_check is None,
                                      failed_claims=failed, retry_no_claims=retry and not failed)
            finally:
                trace["generation_ns"] += perf_counter_ns() - start
            start = perf_counter_ns()
            try:
                held, failed = verify_draft(draft, models, sources, rows, log)
            finally:
                trace["verification_ns"] += perf_counter_ns() - start
            if held and not failed:
                break
        if held:
            answer = Answer(summary=held[0].text, claims=tuple(held), status="partial" if failed else "verified")
    chosen = list(dict.fromkeys(d["id"] for d in log["decisions"] if d["accepted"]))
    outcome = "answer" if chosen else "abstain" if explicit_abstention(log["raw"]) else "empty"
    trace.update(final=answer.model_dump(mode="json"), outcome=outcome, quotes=log["quotes"],
                 chosen=chosen, rejected=[r["id"] for r in rows if r["id"] not in chosen],
                 retried=len(trace["attempts"]) == 2)

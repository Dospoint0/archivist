#!/usr/bin/env python3
"""Offline GGUF experiments, not release catalog evidence.

Run from the repo with .venv/bin/python scripts/benchmark_gguf.py --help.
The runner itself holds models/.gpu.lock; do not wrap it in a second flock.
Reports are JSON on stdout; diagnostics from native libraries go to stderr.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata
import multiprocessing
import os
import platform
import sys
import tempfile
import time
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from io import BytesIO
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Annotated, Any, Literal

from PIL import Image, ImageDraw, ImageFont

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, computed_field, model_validator

from archivist.answer import draft_attempt
from archivist.catalog import (
    AnswerGroup, Artifact, Catalog, InputLimit, ModelDescriptor, Profile, Role,
    RoleLimit, Selection, Solo, Workload, load_catalog,
)
from archivist.engine import AskModels, extractive_check
from archivist.extraction import ExtractionModel, ExtractionSource, SourceSpan, extract_entities
from archivist.index import IndexDocument, initialize_index_runtime, open_index, rebuild_index
from archivist.model_adapters import LlamaEmbedding, LlamaTextModel, LlamaVision, RuntimeModelSet
from archivist.runtime import (
    LlamaCppBackend, LlamaProfileSettings, ModelStore, RuntimeManager, VerifiedArtifact,
    resolve_model_store, verify_model_files,
)
from archivist.search import HYBRID_LIMIT, SearchIndex, search
from archivist.types import Answer, Claim, Entity, Location, Passage
from archivist.verify import check_claim

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/evaluation"
ARTIFACTS = ROOT / "docs/research/benchmark-gguf-artifacts.json"
VRAM_CAP = 4_000_000_000
REFERENCE_GPU = "NVIDIA GeForce RTX 4070 Laptop GPU"
SAMPLE_SECONDS = 0.01
WORKER_TIMEOUT_SECONDS = 45 * 60
RUNTIME_ID = "gguf-bench-llama-cpp-python-0.3.19-cu124"
SNAPSHOT = "sha256:1cc5271e83a1ab07f843a6a9b1698a37fc70fd0de4799f114e9dadff82fc9c0a"
RETRIEVAL_K = 8
Book = Literal["alice", "fairnilee"]
BOOKS: tuple[Book, ...] = ("alice", "fairnilee")
Kind = Literal["single", "multi", "unanswerable"]
KINDS: tuple[Kind, ...] = ("single", "multi", "unanswerable")
Phase = Literal["load", "warmup", "run"]
PHASES: tuple[Phase, ...] = ("load", "warmup", "run")
Text = Annotated[str, Field(min_length=1, pattern=r"\S")]
Count = Annotated[int, Field(ge=0)]
Positive = Annotated[int, Field(gt=0)]


class Record(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")


class ExtractionBudget(Record):
    """Harness-only translation of the stock planner's output reservation."""

    consumer_context_tokens: Positive
    consumer_reserved_output_tokens: Positive


class Candidate(Record):
    profile: Profile
    model: ModelDescriptor
    settings: LlamaProfileSettings
    document_prefix: str = ""
    query_prefix: str = ""
    extraction_budget: ExtractionBudget | None = None

    @model_validator(mode="after")
    def validate_extraction_budget(self) -> Candidate:
        budget = self.extraction_budget
        if budget is None:
            return self
        if len(self.profile.roles) != 1 or self.profile.roles[0].role != "extraction":
            raise ValueError("the diagnostic response budget requires an extraction-only profile")
        limit = self.profile.roles[0].limit
        output = limit.max_output_tokens or 0
        if (budget.consumer_context_tokens - budget.consumer_reserved_output_tokens != limit.max_input
                or limit.max_input + output != self.settings.n_ctx
                or output <= budget.consumer_reserved_output_tokens):
            raise ValueError("diagnostic input, output and context budgets must agree")
        return self


def load_candidates() -> dict[str, Candidate]:
    artifacts = {
        a.path: a for a in TypeAdapter(tuple[Artifact, ...]).validate_json(ARTIFACTS.read_bytes())
    }
    candidates: dict[str, Candidate] = {}

    def add(
        profile_id: str, file: str, roles: tuple[Role, ...], *, ctx: int = 512,
        max_input: int = 512, output: int | None = None, pooling: int | None = None,
        query_prefix: str = "", license_id: str = "Apache-2.0",
        model_source: str, projector: str | None = None,
        model_roles: tuple[Role, ...] | None = None,
        extraction_budget: ExtractionBudget | None = None,
    ) -> None:
        artifact = artifacts[f"gguf/{file}"]
        auxiliary = artifacts[f"gguf/{projector}"] if projector else None
        needed = (artifact, auxiliary) if auxiliary else (artifact,)
        model = ModelDescriptor(
            id=file.removesuffix(".gguf") + ("-with-vision" if auxiliary else ""),
            label=file, roles=model_roles or roles, backend="llama_cpp",
            license_id=license_id, license_url=f"https://huggingface.co/{model_source}",
            artifacts=needed,
        )
        candidates[profile_id] = Candidate(
            profile=Profile(
                id=profile_id, model_id=model.id, runtime_id=RUNTIME_ID,
                roles=tuple(RoleLimit(role=role, limit=InputLimit(
                    unit="tokens", max_input=max_input, max_output_tokens=output,
                    prefix_headroom_tokens=64 if role == "embedding" else 0,
                )) for role in roles),
                artifact_paths=tuple(a.path for a in needed), min_system_ram_bytes=0,
                min_cuda_compute=None,
            ),
            model=model, query_prefix=query_prefix, extraction_budget=extraction_budget,
            settings=LlamaProfileSettings(
                model_path=artifact.path, n_ctx=ctx, n_batch=512, n_ubatch=512,
                embedding=pooling is not None, pooling_type=pooling, flash_attn=True,
                chat_format=None, projector_path=auxiliary.path if auxiliary else None,
                chat_handler="Qwen25VLChatHandler" if auxiliary else None,
                min_free_vram_bytes=0,
            ),
        )

    # Pinned llama.cpp pool enums: CLS=2, LAST=3, RANK=4.
    add("bge-small", "bge-small-en-v1.5-q8_0.gguf", ("embedding",), pooling=2,
        license_id="MIT", model_source="BAAI/bge-small-en-v1.5",
        query_prefix="Represent this sentence for searching relevant passages: ")
    qwen3_query = (
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
    )
    add("qwen3-embedding", "Qwen3-Embedding-0.6B-Q8_0.gguf", ("embedding",), pooling=3,
        model_source="Qwen/Qwen3-Embedding-0.6B", query_prefix=qwen3_query)
    # Separate ID: the initial 512-context profile failed on the chapter index.
    add("qwen3-embedding-ctx1024-in480", "Qwen3-Embedding-0.6B-Q8_0.gguf", ("embedding",),
        ctx=1024, max_input=480, pooling=3, model_source="Qwen/Qwen3-Embedding-0.6B",
        query_prefix=qwen3_query)
    add("jina-tiny", "jina-reranker-v1-tiny-en-Q8_0.gguf", ("reranker",), pooling=4,
        model_source="jinaai/jina-reranker-v1-tiny-en")
    add("qwen3-reranker", "qwen3-reranker-0.6b-q8_0.gguf", ("reranker",), pooling=4,
        model_source="Qwen/Qwen3-Reranker-0.6B")
    add("qwen35-08b", "Qwen3.5-0.8B-Q8_0.gguf", ("answer", "extraction"), ctx=4096,
        max_input=3584, output=512, model_source="Qwen/Qwen3.5-0.8B")
    add("qwen35-2b", "Qwen3.5-2B-Q4_K_M.gguf", ("answer", "extraction"), ctx=4096,
        max_input=3584, output=512, model_source="Qwen/Qwen3.5-2B")
    add("qwen35-2b-extract-in2560-out1536", "Qwen3.5-2B-Q4_K_M.gguf", ("extraction",),
        ctx=4096, max_input=2560, output=1536, model_source="Qwen/Qwen3.5-2B",
        model_roles=("answer", "extraction"), extraction_budget=ExtractionBudget(
            consumer_context_tokens=3584, consumer_reserved_output_tokens=1024,
        ))
    add("qwen35-08b-vision", "Qwen3.5-0.8B-Q8_0.gguf", ("image",), ctx=4096,
        max_input=3584, output=512, model_source="Qwen/Qwen3.5-0.8B",
        projector="Qwen3.5-0.8B-mmproj-F16.gguf")
    add("qwen35-2b-vision", "Qwen3.5-2B-Q4_K_M.gguf", ("image",), ctx=4096,
        max_input=3584, output=512, model_source="Qwen/Qwen3.5-2B",
        projector="Qwen3.5-2B-mmproj-F16.gguf")
    return candidates


def selected_candidates(workload: Workload, candidates: dict[str, Candidate]) -> tuple[Candidate, ...]:
    roles: tuple[tuple[Role, str], ...] = (
        ((workload.role, workload.profile_id),) if isinstance(workload, Solo) else
        (("embedding", workload.embedding_profile_id), ("reranker", workload.reranker_profile_id),
         ("answer", workload.answer_profile_id))
    )
    selected: dict[str, Candidate] = {}
    for role, profile_id in roles:
        candidate = candidates.get(profile_id)
        if candidate is None or role not in {item.role for item in candidate.profile.roles}:
            raise ValueError(f"unknown {role} profile {profile_id!r}; see --list-profiles")
        selected[profile_id] = candidate
    return tuple(selected.values())


class SourceLabel(Record):
    file: Text
    heading: Text
    quote: Text


class FactLabel(Record):
    text: Text
    sources: Annotated[tuple[SourceLabel, ...], Field(min_length=1)]


class Question(Record):
    id: Text
    book: Book
    kind: Kind
    question: Text
    answers: tuple[FactLabel, ...]


class EntityLabel(Record):
    file: Text
    name: Text
    aliases: tuple[Text, ...]


class Chapter(Record):
    file: Text
    heading: Text
    body: Text
    heading_and_spacing_length: Positive


class Provenance(Record):
    fixture: str
    snapshot: str
    questions_sha256: str
    entities_sha256: str
    selected_question_ids: tuple[str, ...]
    extraction_files: tuple[str, ...]


class Suite(Record):
    provenance: Provenance
    documents: tuple[IndexDocument, ...]
    chapters: dict[str, Chapter]
    entities: tuple[EntityLabel, ...]
    questions: tuple[Question, ...]


def sha256(raw: bytes) -> str:
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def load_suite(questions_per_kind: int | None) -> Suite:
    snapshot_rows: list[str] = []
    documents: list[IndexDocument] = []
    chapters: dict[str, Chapter] = {}
    for book, count in zip(BOOKS, (12, 13), strict=True):
        for index in range(1, count + 1):
            file = f"{book}/chapter-{index:02d}.md"
            path = FIXTURE / "vault" / file
            if path.resolve(strict=True) != path:
                raise ValueError(f"fixture must not be a symlink: {file}")
            raw = path.read_bytes()
            snapshot_rows.append(f"{hashlib.sha256(raw).hexdigest()}  {file}\n")
            text = raw.decode("utf-8")
            heading, separator, body = text.partition("\n\n")
            if not (separator and heading.startswith("# ")):
                raise ValueError(f"fixture has no initial H1: {file}")
            chapters[file] = Chapter(file=file, heading=heading[2:], body=body,
                                     heading_and_spacing_length=len(heading + separator))
            documents.append(IndexDocument(file=file, kind="note", text=text))
    snapshot = sha256("".join(snapshot_rows).encode())
    if snapshot != SNAPSHOT:
        raise ValueError(f"fixture differs from documented snapshot: {snapshot}")

    def label_bytes(name: str) -> bytes:
        path = FIXTURE / name
        if path.resolve(strict=True) != path:
            raise ValueError(f"fixture labels must not be a symlink: {name}")
        return path.read_bytes()

    questions_raw = label_bytes("questions.jsonl")
    entities_raw = label_bytes("entities.jsonl")
    questions = tuple(Question.model_validate_json(row) for row in questions_raw.splitlines())
    entities = tuple(EntityLabel.model_validate_json(row) for row in entities_raw.splitlines())
    counts: dict[tuple[Book, Kind], int] = defaultdict(int)
    selected: list[Question] = []
    ids: set[str] = set()
    for q in questions:
        if q.id in ids or (q.kind == "unanswerable") != (not q.answers):
            raise ValueError(f"invalid question label {q.id!r}")
        ids.add(q.id)
        if q.kind == "multi" and len(q.answers) < 2:
            raise ValueError(f"multi-hop question needs multiple facts: {q.id}")
        for fact in q.answers:
            for source in fact.sources:
                chapter = chapters.get(source.file)
                if (chapter is None or not source.file.startswith(f"{q.book}/")
                        or chapter.heading != source.heading or source.quote not in chapter.body):
                    raise ValueError(f"fixture quote does not resolve: {q.id} {source}")
        if questions_per_kind is None or counts[q.book, q.kind] < questions_per_kind:
            selected.append(q)
        counts[q.book, q.kind] += 1
    for label in entities:
        if label.file not in chapters:
            raise ValueError(f"entity label points outside fixture: {label.file}")
    entity_files = tuple(sorted({e.file for e in entities}))
    return Suite(
        provenance=Provenance(
            fixture=str(FIXTURE.relative_to(ROOT) / "vault"), snapshot=snapshot,
            questions_sha256=sha256(questions_raw), entities_sha256=sha256(entities_raw),
            selected_question_ids=tuple(q.id for q in selected), extraction_files=entity_files,
        ),
        documents=tuple(documents), chapters=chapters, entities=entities, questions=tuple(selected),
    )


class EntityScore(Record):
    matched: Count
    gold: Count
    predicted: Count

    @computed_field
    @property
    def recall(self) -> float | None:
        return self.matched / self.gold if self.gold else None


def name_key(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def entity_score(labels: Sequence[EntityLabel], entities: Sequence[Entity]) -> EntityScore:
    """Maximum one-to-one alias matching; one prediction cannot cover two gold labels."""
    gold = [{name_key(field) for field in (label.name, *label.aliases)} for label in labels]
    predicted = list({frozenset(name_key(field) for field in (entity.name, *entity.aliases))
                      for entity in entities})
    predicted.sort(key=lambda names: sorted(names))
    owner: dict[int, int] = {}

    def assign(label: int, visited: set[int]) -> bool:
        for i, fields in enumerate(predicted):
            if i in visited or not gold[label].intersection(fields):
                continue
            visited.add(i)
            if i not in owner or assign(owner[i], visited):
                owner[i] = label
                return True
        return False

    for i in range(len(gold)):
        assign(i, set())
    # Labels are not guaranteed exhaustive; predicted count is not false positives.
    return EntityScore(matched=len(owner), gold=len(gold), predicted=len(predicted))


class ExtractionQuality(Record):
    aggregate: EntityScore
    by_book: dict[Book, EntityScore]
    entities_by_file: dict[str, tuple[Entity, ...]]

    @computed_field
    @property
    def observed_recall_at_least_80_percent(self) -> bool:
        # D93 checks measured recall; this is not an overall release decision.
        return self.aggregate.gold > 0 and 5 * self.aggregate.matched >= 4 * self.aggregate.gold


def score_extraction(suite: Suite, entities: dict[str, tuple[Entity, ...]]) -> ExtractionQuality:
    scores = {
        file: entity_score([label for label in suite.entities if label.file == file], entities[file])
        for file in suite.provenance.extraction_files
    }

    def pool(rows: Sequence[EntityScore]) -> EntityScore:
        return EntityScore(matched=sum(r.matched for r in rows), gold=sum(r.gold for r in rows),
                           predicted=sum(r.predicted for r in rows))

    return ExtractionQuality(aggregate=pool(list(scores.values())), entities_by_file=entities,
                             by_book={book: pool([r for f, r in scores.items() if f.startswith(book + "/")])
                                      for book in BOOKS})


class RetrievalScore(Record):
    gold_facts: Count
    retrieved_facts: Count
    reciprocal_rank: Annotated[float, Field(ge=0, le=1)] | None

    @computed_field
    @property
    def recall(self) -> float | None:
        return self.retrieved_facts / self.gold_facts if self.gold_facts else None


class QuestionResult(Record):
    id: Text
    book: Book
    kind: Kind
    fact_ranks: tuple[Positive | None, ...]
    answer: Answer | None = None
    retried: bool | None = None
    source_exact_claims: Count = 0
    lexical_sourced_facts: Count = 0


class AnswerScore(Record):
    answerable: Count
    abstained_on_answerable: Count
    unanswerable: Count
    correct_abstentions: Count
    gold_facts: Count
    lexical_sourced_facts: Count
    claims: Count
    source_exact_claims: Count
    retries: Count


class QualitySlice(Record):
    questions: Count
    retrieval: RetrievalScore
    answer: AnswerScore | None


class QueryQuality(Record):
    aggregate: QualitySlice
    by_book: dict[Book, QualitySlice]
    by_book_and_kind: dict[Book, dict[Kind, QualitySlice]]
    questions: tuple[QuestionResult, ...]


def question_result(
    q: Question, passages: Sequence[Passage], chapters: dict[str, Chapter],
    answer: Answer | None = None, retried: bool | None = None,
) -> QuestionResult:
    def ranks(fact: FactLabel) -> int | None:
        # Strict, full labelled quote (whitespace only normalized). A quote split
        # between retrieval chunks is not a hit at this granularity.
        return next((i for i, p in enumerate(passages, 1) if any(
            p.file == s.file and p.location.heading == s.heading
            and " ".join(s.quote.split()) in " ".join(p.text.split()) for s in fact.sources
        )), None)

    claims = () if answer is None else answer.claims
    exact = tuple(c for c in claims if c.quote and (chapter := chapters.get(c.source.file))
                  and c.source.location == Location(heading=chapter.heading) and c.quote in chapter.body)
    lexical = sum(any(
        # Exact normalized entire claim, not substring/keyword presence or semantic judgement.
        name_key(c.text).rstrip(".?!") == name_key(fact.text).rstrip(".?!")
        and any(c.source.file == s.file and c.source.location.heading == s.heading
                and (c.quote in s.quote or s.quote in c.quote) for s in fact.sources)
        for c in exact
    ) for fact in q.answers)
    return QuestionResult(id=q.id, book=q.book, kind=q.kind, fact_ranks=tuple(map(ranks, q.answers)),
                          answer=answer, retried=retried, source_exact_claims=len(exact),
                          lexical_sourced_facts=lexical)


def score_queries(rows: tuple[QuestionResult, ...], *, answer_mode: bool) -> QueryQuality:
    def pool(results: Sequence[QuestionResult]) -> QualitySlice:
        ranks = [r for result in results for r in result.fact_ranks]
        firsts = [min((rank for rank in r.fact_ranks if rank is not None), default=0)
                  for r in results if r.fact_ranks]
        score = None
        if answer_mode:
            answered = [(r, r.answer) for r in results if r.answer is not None]
            score = AnswerScore(
                answerable=sum(r.kind != "unanswerable" for r, _ in answered),
                abstained_on_answerable=sum(r.kind != "unanswerable" and a.status == "not_found"
                                           for r, a in answered),
                unanswerable=sum(r.kind == "unanswerable" for r, _ in answered),
                correct_abstentions=sum(r.kind == "unanswerable" and a.status == "not_found"
                                        for r, a in answered),
                gold_facts=len(ranks), lexical_sourced_facts=sum(r.lexical_sourced_facts for r in results),
                claims=sum(len(a.claims) for _, a in answered),
                source_exact_claims=sum(r.source_exact_claims for r in results),
                retries=sum(r.retried is True for r in results),
            )
        return QualitySlice(questions=len(results), answer=score, retrieval=RetrievalScore(
            gold_facts=len(ranks), retrieved_facts=sum(rank is not None for rank in ranks),
            reciprocal_rank=(sum(1 / rank for rank in firsts if rank) / len(firsts) if firsts else None),
        ))

    return QueryQuality(
        aggregate=pool(rows), by_book={book: pool([r for r in rows if r.book == book]) for book in BOOKS},
        by_book_and_kind={book: {kind: pool([r for r in rows if r.book == book and r.kind == kind])
                                for kind in KINDS} for book in BOOKS}, questions=rows,
    )


class OCRFixture(Record):
    book: Book
    file: Text
    reference: Text
    width: Positive
    height: Positive
    image_sha256: str


class OCRScore(Record):
    edits: Count
    reference_characters: Positive

    @computed_field
    @property
    def cer(self) -> float:
        return self.edits / self.reference_characters


class OCRResult(Record):
    fixture: OCRFixture
    hypothesis: str
    description: str
    score: OCRScore


class OCRQuality(Record):
    aggregate: OCRScore
    by_book: dict[Book, OCRResult]


def ocr_fixtures(suite: Suite) -> tuple[tuple[OCRFixture, Image.Image], ...]:
    """Two printed snippets, deterministic for the recorded Pillow build."""
    width, height = 768, 256
    margin = 24
    font = ImageFont.load_default(size=22)
    fixtures = []
    for book in BOOKS:
        chapter = suite.chapters[f"{book}/chapter-02.md"]
        words = chapter.body.split()[:32]
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        line = ""
        y = margin
        for word in words:
            candidate = f"{line} {word}" if line else word
            if draw.textlength(candidate, font) > width - 2 * margin:
                if not line:
                    raise ValueError(f"OCR fixture has an oversized word: {word!r}")
                draw.text((margin, y), line, fill="black", font=font)
                y += 32
                line = word
            else:
                line = candidate
        if y + 32 > height - margin:
            raise ValueError(f"OCR fixture exceeds fixed raster: {chapter.file}")
        draw.text((margin, y), line, fill="black", font=font)
        with BytesIO() as png:
            image.save(png, format="PNG")
            digest = sha256(png.getvalue())
        fixtures.append((OCRFixture(book=book, file=chapter.file, reference=" ".join(words),
                                    width=width, height=height, image_sha256=digest), image))
    return tuple(fixtures)


def score_ocr(reference: str, hypothesis: str) -> OCRScore:
    from jiwer import process_characters

    # Formatting differences at line boundaries are not transcription errors.
    expected, actual = (" ".join(unicodedata.normalize("NFC", s).split())
                        for s in (reference, hypothesis))
    if not expected:
        raise ValueError("OCR fixture reference cannot be empty")
    if not actual:
        return OCRScore(edits=len(expected), reference_characters=len(expected))
    result = process_characters(expected, actual)
    return OCRScore(edits=result.substitutions + result.deletions + result.insertions,
                    reference_characters=len(expected))


def vision_pass(model: LlamaVision, fixtures: Sequence[tuple[OCRFixture, Image.Image]]) -> OCRQuality:
    rows = {}
    for fixture, image in fixtures:
        result = model.transcribe(image)
        rows[fixture.book] = OCRResult(fixture=fixture, hypothesis=result.text,
                                      description=result.description,
                                      score=score_ocr(fixture.reference, result.text))
    return OCRQuality(by_book=rows, aggregate=OCRScore(
        edits=sum(row.score.edits for row in rows.values()),
        reference_characters=sum(row.score.reference_characters for row in rows.values()),
    ))


class Repeat(Record):
    elapsed_ns: Count
    quality: ExtractionQuality | QueryQuality | OCRQuality


class WorkResult(Record):
    load_ns: Count
    warmup_ns: Count
    repeats: tuple[Repeat, ...]


def ask_once(question: str, index: SearchIndex, models: AskModels) -> tuple[tuple[Passage, ...], Answer, bool]:
    """Use the application's search/draft/verify path on the fixed chapter-only index."""
    found = search(question, index, models.ranker, top_k=RETRIEVAL_K)
    not_found = Answer(summary="", claims=(), status="not_found", closest_note=found.closest_note)
    if not found.passages:
        return (), not_found, False
    extractive = models.support_check is None
    support = extractive_check if extractive else models.support_check

    def verify_attempt(**options: Any) -> tuple[list[Claim], list[Claim]]:
        attempt = draft_attempt(question, found.passages, models.answer, extractive=extractive, **options)
        held, failed = [], []
        for i, claim in enumerate(attempt.draft.claims):
            supported = i < len(attempt.evidence) and check_claim(
                claim, (attempt.evidence[i],), support_check=support,
            )
            (held if supported else failed).append(claim)
        return held, failed

    held, failed = verify_attempt()
    retried = bool(failed or not held)
    if retried:
        held, failed = verify_attempt(failed_claims=failed, retry_no_claims=not (held or failed))
    answer = Answer(summary=held[0].text, claims=tuple(held), status="partial" if failed else "verified") if held else not_found
    return found.passages, answer, retried


def embedding_pass(suite: Suite, model: LlamaEmbedding, index_path: Path) -> QueryQuality:
    with open_index(index_path, model) as index:
        rows = tuple(question_result(
            q, tuple(Passage(file=h.chunk.file, location=h.chunk.location, text=h.chunk.text, score=h.score)
                     for h in index.hybrid(q.question, limit=RETRIEVAL_K)), suite.chapters,
        ) for q in suite.questions)
    return score_queries(rows, answer_mode=False)


@dataclass(frozen=True)
class DiagnosticExtractionModel:
    model: ExtractionModel
    budget: ExtractionBudget
    generation_tokens: int

    @property
    def context_tokens(self) -> int:
        # The stock splitter subtracts its own response reservation before
        # fitting input. The diagnostic exposes a smaller planning context so
        # that this subtraction agrees with the real adapter's input ceiling.
        return self.budget.consumer_context_tokens

    def count_messages(self, system: str, user: str) -> int:
        return self.model.count_messages(system, user)

    def complete_json(self, system: str, user: str, *, schema: dict, max_tokens: int) -> str:
        if max_tokens != self.budget.consumer_reserved_output_tokens:
            raise RuntimeError("stock extraction output reservation changed; update the diagnostic profile")
        return self.model.complete_json(system, user, schema=schema, max_tokens=self.generation_tokens)


def configure_extraction(candidate: Candidate, model: ExtractionModel) -> ExtractionModel:
    if (budget := candidate.extraction_budget) is None:
        return model
    limit = candidate.profile.roles[0].limit
    output = limit.max_output_tokens
    if output is None or model.context_tokens < limit.max_input + output:
        raise RuntimeError("resident adapter cannot cover the diagnostic extraction context")
    return DiagnosticExtractionModel(model=model, budget=budget, generation_tokens=output)


def extraction_pass(suite: Suite, model: ExtractionModel, files: Sequence[str]) -> dict[str, tuple[Entity, ...]]:
    result = {}
    for file in files:
        chapter = suite.chapters[file]
        source = ExtractionSource(file=file, date="2000-01-01", spans=(SourceSpan(
            location=Location(heading=chapter.heading), text=chapter.body,
            position=chapter.heading_and_spacing_length,
        ),))
        result[file] = extract_entities(source, model).entities
    return result


def answer_pass(
    suite: Suite, index: SearchIndex, models: AskModels, questions: Sequence[Question],
) -> tuple[QuestionResult, ...]:
    rows = []
    for q in questions:
        passages, answer, retried = ask_once(q.question, index, models)
        rows.append(question_result(q, passages, suite.chapters, answer, retried))
    return tuple(rows)


def build_index(suite: Suite, model: LlamaEmbedding, path: Path) -> None:
    rebuild_index(path, model, suite.documents, expected_marker=None)


# Progress markers are a barrier: sampling starts before native work, and a
# final sample is taken while handles are still resident, before teardown.
class PhaseEvent(Record):
    phase: Phase
    edge: Literal["begin", "end"]


class Failure(Record):
    kind: Literal["setup", "runtime", "telemetry", "worker"]
    detail: Text


class WorkerResult(Record):
    completed: WorkResult | None = None
    failure: Failure | None = None


@contextmanager
def worker_phase(conn: Connection, phase: Phase) -> Iterator[None]:
    def mark(edge: Literal["begin", "end"]) -> None:
        conn.send(PhaseEvent(phase=phase, edge=edge))
        if conn.recv() != "sampled":
            raise RuntimeError(f"lost the measurement barrier in {phase}")

    mark("begin")
    try:
        yield
    finally:
        mark("end")


def run_workload(
    workload: Workload, candidates: tuple[Candidate, ...], files: tuple[VerifiedArtifact, ...],
    suite: Suite, gpu_uuid: str, scratch: Path, repeats: int, conn: Connection,
) -> WorkResult:
    backend = LlamaCppBackend(RUNTIME_ID, {c.profile.id: c.settings for c in candidates})
    prefixes = {c.profile.id: (c.document_prefix, c.query_prefix) for c in candidates
                if any(r.role == "embedding" for r in c.profile.roles)}
    results: list[Repeat] = []
    with ExitStack() as resident:
        with worker_phase(conn, "load"):
            started = time.perf_counter_ns()
            from archivist._cuda import preload_cuda12

            preload_cuda12()
            import llama_cpp

            if not isinstance(getattr(llama_cpp.llama_cpp, "_lib", None), ctypes.CDLL):
                raise RuntimeError("native llama.cpp CUDA placement cannot be established")
            if isinstance(workload, Solo):
                candidate, = candidates
                profile = candidate.profile
                handle = backend.load(profile, files, gpu_uuid)
                resident.callback(handle.close)
                if workload.role == "embedding":
                    embedding = LlamaEmbedding(handle, profile, document_prefix=candidate.document_prefix,
                                               query_prefix=candidate.query_prefix)
                elif workload.role == "extraction":
                    extraction = configure_extraction(candidate, LlamaTextModel(handle, profile, "extraction"))
                elif workload.role == "image":
                    vision = LlamaVision(handle, profile)
                else:
                    raise ValueError(f"unsupported solo role {workload.role!r}")
            else:
                catalog = Catalog(models=tuple(c.model for c in candidates),
                                  profiles=tuple(c.profile for c in candidates), benchmarks=(),
                                  policy=load_catalog().policy)
                selection = Selection(gpu_uuid=gpu_uuid, ingest=(), ask=workload)
                manager = resident.enter_context(RuntimeManager(catalog, selection, backend, files))
                group = resident.enter_context(RuntimeModelSet(
                    catalog, selection, manager, embedding_prefixes=prefixes,
                ).ask())
            load_ns = time.perf_counter_ns() - started

        with worker_phase(conn, "warmup"):
            started = time.perf_counter_ns()
            if isinstance(workload, Solo) and workload.role == "extraction":
                extraction_pass(suite, extraction, suite.provenance.extraction_files[:1])
            elif isinstance(workload, Solo) and workload.role == "image":
                fixtures = ocr_fixtures(suite)
                vision_pass(vision, fixtures[:1])
            else:
                initialize_index_runtime(scratch / "torchinductor")
                if isinstance(workload, Solo):
                    build_index(suite, embedding, scratch / "warm-index")
                else:
                    # Build the chapter-only index with the group resident; its
                    # allocation is measured but indexing is not in ask latency.
                    path = scratch / "group-index"
                    build_index(suite, group.embedding, path)
                    index = resident.enter_context(open_index(path, group.embedding))
                    warm = [suite.questions[0]]
                    warm.extend(q for q in suite.questions if q.kind == "unanswerable" and len(warm) < 2)
                    answer_pass(suite, index, group, warm)
            warmup_ns = time.perf_counter_ns() - started

        with worker_phase(conn, "run"):
            for i in range(repeats):
                started = time.perf_counter_ns()
                if isinstance(workload, Solo) and workload.role == "extraction":
                    entities = extraction_pass(suite, extraction, suite.provenance.extraction_files)
                    elapsed = time.perf_counter_ns() - started
                    quality = score_extraction(suite, entities)
                elif isinstance(workload, Solo) and workload.role == "image":
                    quality = vision_pass(vision, fixtures)
                    elapsed = time.perf_counter_ns() - started
                elif isinstance(workload, Solo):
                    index_path = scratch / f"index-{i}"
                    build_index(suite, embedding, index_path)
                    elapsed = time.perf_counter_ns() - started
                    # Solo latency measures ingest; this retrieval diagnostic
                    # has no reranking and keeps the same profile loaded.
                    quality = embedding_pass(suite, embedding, index_path)
                else:
                    rows = answer_pass(suite, index, group, suite.questions)
                    elapsed = time.perf_counter_ns() - started
                    quality = score_queries(rows, answer_mode=True)
                results.append(Repeat(elapsed_ns=elapsed, quality=quality))
    return WorkResult(load_ns=load_ns, warmup_ns=warmup_ns, repeats=tuple(results))


def worker(
    conn: Connection, workload: Workload, candidates: tuple[Candidate, ...],
    suite: Suite, gpu_uuid: str, scratch: Path, repeats: int,
) -> None:
    with conn:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        # All libraries invoked below work on local inputs. Constrain implicit
        # scratch/cache paths as well, and explicitly disable hub/telemetry use.
        for variable in ("TMPDIR", "TMP", "TEMP", "HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME",
                         "XDG_DATA_HOME", "XDG_STATE_HOME", "HF_HOME", "HF_HUB_CACHE", "TORCH_HOME",
                         "TRITON_CACHE_DIR", "NUMBA_CACHE_DIR", "CUDA_CACHE_PATH"):
            os.environ[variable] = str(scratch)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                          HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                          HF_TOKEN="", TOKENIZERS_PARALLELISM="false")
        os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
        tempfile.tempdir = str(scratch)
        try:
            # Verify in this process so runtime revalidation has the matching
            # verified file fingerprint. This is deliberately outside load time.
            files = verify_model_files(model_store(), tuple(a for c in candidates for a in c.model.artifacts))
        except Exception as exc:
            conn.send(WorkerResult(failure=Failure(kind="setup", detail=str(exc) or repr(exc))))
            return
        try:
            completed = run_workload(workload, candidates, files, suite, gpu_uuid, scratch, repeats, conn)
        except Exception as exc:
            conn.send(WorkerResult(failure=Failure(kind="runtime", detail=str(exc) or repr(exc))))
        else:
            conn.send(WorkerResult(completed=completed))


class Device(Record):
    uuid: Text
    name: Text
    driver: Text
    total_vram_bytes: Positive
    cuda_compute_capability: tuple[Count, Count]


class Sample(Record):
    device_bytes: Count
    process_bytes: Count
    other_compute_pids: tuple[Positive, ...] = ()
    graphics_pids: tuple[Positive, ...] = ()
    worker_other_devices: tuple[Text, ...] = ()


class Peak(Record):
    samples: Positive
    nonzero_process_samples: Count
    process_bytes: Count
    device_bytes: Count
    max_poll_gap_ns: Count


class Memory(Record):
    baseline_min_bytes: Count
    baseline_max_bytes: Count
    phases: dict[Phase, Peak]
    problems: tuple[str, ...]
    sample_interval_ms: float = SAMPLE_SECONDS * 1000

    @computed_field
    @property
    def peak_process_bytes(self) -> int | None:
        return max((p.process_bytes for p in self.phases.values()), default=None)

    @computed_field
    @property
    def peak_device_delta_bytes(self) -> int | None:
        peak = max((p.device_bytes for p in self.phases.values()), default=None)
        return None if peak is None else max(0, peak - self.baseline_min_bytes)

    @property
    def attributable_observed_peak(self) -> int | None:
        if self.peak_process_bytes is None or self.peak_device_delta_bytes is None:
            return None
        return max(self.peak_process_bytes, self.peak_device_delta_bytes)


def nvml_string(value: str | bytes) -> str:
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else value


class Nvml:
    """Only the coordinator accesses NVML for measurement; it never imports llama.cpp."""

    def __init__(self, nvml: Any, gpu_uuid: str) -> None:
        self.nvml = nvml
        self.devices = {
            nvml_string(nvml.nvmlDeviceGetUUID(handle)): handle
            for i in range(nvml.nvmlDeviceGetCount())
            if (handle := nvml.nvmlDeviceGetHandleByIndex(i)) is not None
        }
        if gpu_uuid not in self.devices:
            raise ValueError(f"GPU UUID {gpu_uuid!r} not listed by NVML; visible: {tuple(self.devices)}")
        self.target = self.devices[gpu_uuid]
        self.device = Device(
            uuid=gpu_uuid, name=nvml_string(nvml.nvmlDeviceGetName(self.target)),
            driver=nvml_string(nvml.nvmlSystemGetDriverVersion()),
            total_vram_bytes=nvml.nvmlDeviceGetMemoryInfo(self.target).total,
            cuda_compute_capability=tuple(nvml.nvmlDeviceGetCudaComputeCapability(self.target)),
        )

    def sample(self, pid: int | None) -> Sample:
        nvml = self.nvml
        compute = tuple(nvml.nvmlDeviceGetComputeRunningProcesses(self.target))
        graphics = tuple(nvml.nvmlDeviceGetGraphicsRunningProcesses(self.target))
        process = []
        for entry in (*compute, *graphics):
            if entry.pid != pid:
                continue
            memory = entry.usedGpuMemory
            if type(memory) is not int or not 0 <= memory <= self.device.total_vram_bytes:
                raise RuntimeError(f"NVML process memory unavailable for worker PID {pid}")
            process.append(memory)
        other_devices = tuple(sorted(uuid for uuid, handle in self.devices.items()
            if pid is not None and uuid != self.device.uuid and any(
                entry.pid == pid
                for entry in (*nvml.nvmlDeviceGetComputeRunningProcesses(handle),
                              *nvml.nvmlDeviceGetGraphicsRunningProcesses(handle))
            )))
        return Sample(
            device_bytes=nvml.nvmlDeviceGetMemoryInfo(self.target).used,
            process_bytes=max(process, default=0),  # NVML may list one PID in both APIs.
            other_compute_pids=tuple(sorted({entry.pid for entry in compute if entry.pid != pid})),
            graphics_pids=tuple(sorted({entry.pid for entry in graphics if entry.pid != pid})),
            worker_other_devices=other_devices,
        )


@contextmanager
def open_nvml(gpu_uuid: str) -> Iterator[Nvml]:
    import pynvml

    pynvml.nvmlInit()
    try:
        yield Nvml(pynvml, gpu_uuid)
    finally:
        pynvml.nvmlShutdown()


@dataclass
class PhasePeak:
    samples: int = 0
    nonzero_process_samples: int = 0
    process_bytes: int = 0
    device_bytes: int = 0
    max_poll_gap_ns: int = 0
    _previous_ns: int | None = None

    def add(self, sample: Sample) -> None:
        now = time.perf_counter_ns()
        if self._previous_ns is not None:
            self.max_poll_gap_ns = max(self.max_poll_gap_ns, now - self._previous_ns)
        self._previous_ns = now
        self.samples += 1
        self.nonzero_process_samples += sample.process_bytes > 0
        self.process_bytes = max(self.process_bytes, sample.process_bytes)
        self.device_bytes = max(self.device_bytes, sample.device_bytes)

    def freeze(self) -> Peak:
        return Peak(samples=self.samples, nonzero_process_samples=self.nonzero_process_samples,
                    process_bytes=self.process_bytes, device_bytes=self.device_bytes,
                    max_poll_gap_ns=self.max_poll_gap_ns)


@dataclass
class Sampler:
    source: Callable[[int | None], Sample]
    baseline: tuple[Sample, ...]
    problems: set[str] = field(default_factory=set)
    phases: dict[Phase, PhasePeak] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for sample in self.baseline:
            self.check_environment(sample)

    def check_environment(self, sample: Sample) -> None:
        if sample.other_compute_pids:
            self.problems.add(f"other GPU compute processes active: {sample.other_compute_pids}")
        if sample.graphics_pids != self.baseline[0].graphics_pids:
            self.problems.add("graphics process set changed from pre-load baseline")
        if sample.worker_other_devices:
            self.problems.add(f"worker PID visible on other devices: {sample.worker_other_devices}")

    def observe(self, phase: Phase, pid: int) -> None:
        try:
            sample = self.source(pid)
            self.check_environment(sample)
            self.phases.setdefault(phase, PhasePeak()).add(sample)
        except Exception as exc:
            self.problems.add(f"NVML sampling failed: {exc}")

    def finish(self) -> Memory:
        return Memory(
            baseline_min_bytes=min(s.device_bytes for s in self.baseline),
            baseline_max_bytes=max(s.device_bytes for s in self.baseline),
            phases={name: peak.freeze() for name, peak in self.phases.items()},
            problems=tuple(sorted(self.problems)),
        )


def monitor(conn: Connection, pid: int, sampler: Sampler, timeout: int) -> WorkerResult:
    deadline = time.monotonic() + timeout
    phase: Phase | None = None
    completed_phases: list[Phase] = []
    while time.monotonic() < deadline:
        if not conn.poll(SAMPLE_SECONDS):
            if phase is not None:
                sampler.observe(phase, pid)
            continue
        try:
            event = conn.recv()
        except EOFError:
            return WorkerResult(failure=Failure(kind="worker", detail="worker exited before reporting a result"))
        if isinstance(event, WorkerResult):
            if event.completed is not None and tuple(completed_phases) != PHASES:
                return WorkerResult(failure=Failure(kind="worker", detail="worker omitted measurement phases"))
            return event
        if isinstance(event, PhaseEvent) and event.edge == "begin" and phase is None and (
            len(completed_phases) < len(PHASES) and event.phase == PHASES[len(completed_phases)]
        ):
            phase = event.phase
            sampler.observe(phase, pid)
        elif isinstance(event, PhaseEvent) and event.edge == "end" and phase == event.phase:
            sampler.observe(phase, pid)
            completed_phases.append(phase)
            phase = None
        else:
            return WorkerResult(failure=Failure(kind="worker", detail="invalid measurement phase from worker"))
        conn.send("sampled")
    return WorkerResult(failure=Failure(kind="worker", detail=f"worker timed out after {timeout} seconds"))


class Execution(Record):
    device: Device | None = None
    memory: Memory | None = None
    result: WorkerResult


def run_measured(
    workload: Workload, candidates: tuple[Candidate, ...], suite: Suite, gpu_uuid: str,
    scratch: Path, repeats: int,
) -> Execution:
    device = None
    sampler = None
    try:
        with open_nvml(gpu_uuid) as nvml:
            device = nvml.device
            baseline = []
            for i in range(5):
                if i:
                    time.sleep(SAMPLE_SECONDS)
                baseline.append(nvml.sample(None))
            sampler = Sampler(nvml.sample, tuple(baseline))
            if sampler.problems:
                result = WorkerResult(failure=Failure(kind="telemetry", detail="GPU baseline is not quiescent"))
            else:
                result = spawn_and_monitor(workload, candidates, suite, gpu_uuid, scratch, repeats, sampler)
    except Exception as exc:
        result = WorkerResult(failure=Failure(kind="telemetry", detail=str(exc) or repr(exc)))
    return Execution(device=device, memory=sampler.finish() if sampler else None, result=result)


def spawn_and_monitor(
    workload: Workload, candidates: tuple[Candidate, ...], suite: Suite, gpu_uuid: str,
    scratch: Path, repeats: int, sampler: Sampler,
) -> WorkerResult:
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    with parent, child:
        process = ctx.Process(target=worker, args=(child, workload, candidates, suite, gpu_uuid, scratch, repeats))
        process.start()
        child.close()
        try:
            assert process.pid is not None
            result = monitor(parent, process.pid, sampler, WORKER_TIMEOUT_SECONDS)
            if result.failure is None:
                process.join(5)
                if process.exitcode != 0:
                    result = WorkerResult(failure=Failure(kind="worker", detail="worker did not exit cleanly"))
            return result
        finally:
            if process.is_alive():
                process.terminate()
                process.join(5)
                if process.is_alive():
                    process.kill()
            process.join()
            process.close()


class RuntimeIdentity(Record):
    python: str
    host: str
    total_ram_bytes: Positive
    logical_cpus: Positive | None
    packages: dict[str, str]
    llama_shared_libraries: dict[str, str]
    benchmark_sha256: str
    component_sha256: dict[str, str]
    cuda_environment: dict[str, str | None]


def runtime_identity() -> RuntimeIdentity:
    import psutil

    packages: dict[str, str] = {}
    for name in ("llama-cpp-python", "nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12", "nvidia-ml-py",
                 "txtai", "torch", "faiss-cpu", "psutil", "pydantic", "Pillow", "jiwer"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not installed"
    libraries = {}
    if packages["llama-cpp-python"] != "not installed":
        distribution = importlib.metadata.distribution("llama-cpp-python")
        for path in distribution.files or ():
            if str(path).startswith("llama_cpp/lib/") and ".so" in path.name:
                with distribution.locate_file(path).open("rb") as handle:
                    libraries[str(path)] = "sha256:" + hashlib.file_digest(handle, "sha256").hexdigest()
    components = ("_cuda.py", "answer.py", "engine.py", "extraction.py", "index.py",
                  "model_adapters.py", "runtime.py", "search.py", "verify.py")
    return RuntimeIdentity(
        python=platform.python_version(), host=platform.platform(), packages=packages,
        total_ram_bytes=psutil.virtual_memory().total, logical_cpus=psutil.cpu_count(),
        llama_shared_libraries=libraries, benchmark_sha256=sha256(Path(__file__).read_bytes()),
        component_sha256={name: sha256((ROOT / "archivist" / name).read_bytes()) for name in components},
        cuda_environment={name: os.environ.get(name) for name in ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES")},
    )


class Plan(Record):
    workload: Workload
    candidates: tuple[Candidate, ...]
    provenance: Provenance
    repeats: Positive
    smoke_questions_per_book_and_kind: Positive | None
    gpu_uuid: str | None
    retrieval_k: Positive = RETRIEVAL_K
    ask_hybrid_candidates: Positive = HYBRID_LIMIT
    budget_bytes: Positive = VRAM_CAP
    temperature: Literal[0] = 0
    seed: Literal[0] = 0


class Report(Record):
    status: Literal["preliminary"] = "preliminary"
    plan: Plan
    runtime: RuntimeIdentity | None = None
    execution: Execution | None = None
    placement: Literal["runtime_verified", "unavailable"] = "unavailable"
    sampled_fit: Literal["within_budget", "over_budget", "unavailable"] = "unavailable"
    observed_peak_bytes: Count | None = None
    limitations: tuple[Text, ...]


def make_report(plan: Plan, runtime: RuntimeIdentity, execution: Execution) -> Report:
    limitations = [
        "Sampled NVML peaks can miss spikes shorter than the observed polling gaps; no worst-case fit qualification.",
        "Chapter-only fixture, not a mixed-media vault or full Engine sync; no release equivalence claim.",
    ]
    if plan.smoke_questions_per_book_and_kind is not None:
        limitations.append("Smoke subset of question labels; not a complete quality suite.")
    if isinstance(plan.workload, AnswerGroup):
        limitations.extend((
            "Fact coverage is lexical only; exact quote presence does not establish factual support.",
            "No human-adjudicated equivalence or paired D77 sourcing gain is established by this run.",
        ))
    if any(candidate.extraction_budget is not None for candidate in plan.candidates):
        limitations.append("Diagnostic extraction overrides the stock consumer's response budget; not Engine-equivalent.")
    vision = isinstance(plan.workload, Solo) and plan.workload.role == "image"
    if vision:
        limitations.extend((
            "OCR uses two synthetic printed snippets, not degraded scans or handwriting.",
            "Qwen3.5 projector position/format compatibility under the pinned Qwen2.5 handler is unverified.",
        ))
    if execution.device is None or execution.device.name != REFERENCE_GPU:
        limitations.append(f"D61 reference device measurement unavailable; expected {REFERENCE_GPU}.")
    memory = execution.memory
    peak = memory.attributable_observed_peak if memory else None
    placed = execution.result.completed is not None
    fit = "unavailable"
    if (placed and memory and not memory.problems and peak is not None
            and all(p in memory.phases and memory.phases[p].nonzero_process_samples > 0 for p in PHASES)):
        if peak > plan.budget_bytes:
            fit = "over_budget"
        elif not vision:
            fit = "within_budget"
    elif placed:
        limitations.append("Complete, attributable NVML phase coverage is unavailable.")
    return Report(plan=plan, runtime=runtime, execution=execution,
                  placement="runtime_verified" if placed and not vision else "unavailable", sampled_fit=fit,
                  observed_peak_bytes=peak, limitations=tuple(limitations))


def model_store() -> ModelStore:
    return resolve_model_store(ROOT / "tests/tmp", dev_repo_root=ROOT)


@contextmanager
def gpu_lock() -> Iterator[None]:
    import fcntl

    path = ROOT / "models/.gpu.lock"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    except BlockingIOError as exc:
        raise RuntimeError("models/.gpu.lock is held; the runner takes this lock itself") from exc
    finally:
        os.close(fd)


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, epilog="Common options precede the workload.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list-profiles", action="store_true", help="print exact known profiles; no NVML or model access")
    mode.add_argument("--plan", action="store_true", help="validate the workload and fixture; no NVML or model access")
    mode.add_argument("--check-local", action="store_true", help="verify selected local model files; no NVML")
    parser.add_argument("--gpu-uuid", help="explicit NVML UUID; required to measure")
    parser.add_argument("--repeats", type=positive_int, default=2)
    parser.add_argument("--questions-per-kind", type=positive_int, help="smoke subset per book/kind (extraction unchanged)")
    sub = parser.add_subparsers(dest="role")
    for role in ("embedding", "extraction", "vision"):
        sub.add_parser(role).add_argument("--profile", required=True)
    answer = sub.add_parser("answer")
    answer.add_argument("--embedding", required=True)
    answer.add_argument("--reranker", required=True)
    answer.add_argument("--answer", required=True)
    answer.add_argument("--support-check", action="store_true",
                        help="request real D77-on callback; fails if unsupported (never falls back)")
    args = parser.parse_args(argv)
    candidates = load_candidates()
    if args.list_profiles:
        print(TypeAdapter(tuple[Candidate, ...]).dump_json(tuple(candidates.values()), indent=2).decode())
        return 0
    if args.role is None:
        parser.error("choose a workload or --list-profiles")
    if not (args.plan or args.check_local or args.gpu_uuid):
        parser.error("--gpu-uuid is required to measure")
    workload: Workload = (
        AnswerGroup(embedding_profile_id=args.embedding, reranker_profile_id=args.reranker,
                    answer_profile_id=args.answer, support_check=args.support_check)
        if args.role == "answer" else
        Solo(role="image" if args.role == "vision" else args.role, profile_id=args.profile)
    )
    try:
        selected = selected_candidates(workload, candidates)
        suite = load_suite(args.questions_per_kind)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    plan = Plan(workload=workload, candidates=selected, provenance=suite.provenance, repeats=args.repeats,
                smoke_questions_per_book_and_kind=args.questions_per_kind, gpu_uuid=args.gpu_uuid)
    if args.plan:
        print(plan.model_dump_json(indent=2))
        return 0
    if args.check_local:
        try:
            verify_model_files(model_store(), tuple(a for c in selected for a in c.model.artifacts))
        except Exception as exc:
            report = Report(plan=plan, execution=Execution(result=WorkerResult(
                failure=Failure(kind="setup", detail=str(exc) or repr(exc)))),
                limitations=("Local artifact verification failed; no GPU work was attempted.",))
            print(report.model_dump_json(indent=2))
            return 1
        print(Report(plan=plan, limitations=("Local artifact verification only; no GPU work was attempted.",))
              .model_dump_json(indent=2))
        return 0

    try:
        identity = runtime_identity()
        if identity.packages["llama-cpp-python"] != "0.3.19" or not identity.llama_shared_libraries:
            raise RuntimeError("known profiles require the native llama-cpp-python 0.3.19 CUDA build")
        model_store()  # Ensure models is a real repository directory before opening the lock.
        scratch = ROOT / "tests/tmp"
        if scratch.resolve() != scratch:
            raise ValueError("tests/tmp must not be a symlink")
        scratch.mkdir(exist_ok=True)
        with gpu_lock(), tempfile.TemporaryDirectory(prefix="bench-gguf-", dir=scratch) as directory:
            execution = run_measured(workload, selected, suite, args.gpu_uuid, Path(directory), args.repeats)
    except Exception as exc:
        print(Report(plan=plan, execution=Execution(result=WorkerResult(
            failure=Failure(kind="setup", detail=str(exc) or repr(exc)))),
            limitations=("Benchmark setup failed; no measurement is available.",)).model_dump_json(indent=2))
        return 1
    report = make_report(plan, identity, execution)
    print(report.model_dump_json(indent=2))
    return 0 if report.sampled_fit == "within_budget" else 1


if __name__ == "__main__":
    sys.exit(main())

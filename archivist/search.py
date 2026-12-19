"""Hybrid search, one-hop graph expansion and reranking (docs/contracts/search.md).

Index: SearchResult, search, _native, LlamaRanker (pair_tokens, score).

SPEC D17, D19, D34, D38, D40, D48; sweep S-13, S-14; provisional P-95, P-96,
P-132 to P-135.

Search borrows resident Index and Ranker handles: it never writes files, loads
models or picks a backend. :class:`LlamaRanker` is the S-13 scoring adapter for a
GGUF cross-encoder that the caller has already loaded through llama-cpp-python
with ``embedding=True`` and rank pooling.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from archivist.errors import ArchivistError
from archivist.index import IndexHit
from archivist.types import Passage

__all__ = [
    "EXPANSION_LIMIT",
    "HYBRID_LIMIT",
    "LlamaRanker",
    "Ranker",
    "RankerError",
    "SearchIndex",
    "SearchResult",
    "search",
]

HYBRID_LIMIT = 20  # P-95: hybrid top 20, or top_k if larger
EXPANSION_LIMIT = 10  # P-95: at most 10 additional chunks from one-hop links


class RankerError(ArchivistError, ValueError):
    """The reranker failed or returned unusable scores; no score is fabricated (P-96)."""


@runtime_checkable
class SearchIndex(Protocol):
    def hybrid(self, question: str, *, limit: int) -> tuple[IndexHit, ...]: ...

    def neighbors(self, files: Sequence[str]) -> tuple[str, ...]: ...

    def chunks_for(self, files: Sequence[str]) -> tuple[IndexHit, ...]: ...


@runtime_checkable
class Ranker(Protocol):
    def score(self, question: str, texts: Sequence[str]) -> Sequence[float]: ...


class SearchResult(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    passages: tuple[Passage, ...]
    closest_note: str | None


_EMPTY = SearchResult(passages=(), closest_note=None)


# --- search (P-95, P-96) ----------------------------------------------------------


def _hits(values: object, what: str) -> tuple[IndexHit, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"index {what} must return a sequence of IndexHit")
    if not all(isinstance(value, IndexHit) for value in values):
        raise TypeError(f"index {what} must return only IndexHit objects")
    return tuple(values)


def _files(values: object) -> tuple[str, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        raise TypeError("index neighbors must return a sequence of paths")
    if not all(isinstance(value, str) for value in values):
        raise TypeError("index neighbors must return only str paths")
    return tuple(values)


def _scores(values: object, count: int) -> tuple[float, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        raise RankerError(f"reranker must return a sequence of scores, got {type(values).__name__}")
    if len(values) != count:
        raise RankerError(f"reranker returned {len(values)} scores for {count} candidates")
    scores: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise RankerError(f"reranker returned a non-numeric score: {value!r}")
        score = float(value)
        if not math.isfinite(score):
            raise RankerError(f"reranker returned a non-finite score: {value!r}")
        scores.append(score)
    return tuple(scores)


def _closest_note(hit: IndexHit) -> str | None:
    """S-14: a user note's own path, or the source behind a companion; never entity/summary."""
    document = hit.document
    if document.kind == "note":
        return document.file
    if document.kind == "companion" and document.source_file is not None:
        return document.source_file
    return None


def search(
    question: str, index: SearchIndex, reranker: Ranker, *, top_k: int = 8
) -> SearchResult:
    """Retrieve, expand along explicit links once, rerank and keep the best `top_k`."""
    if not isinstance(question, str):
        raise TypeError("question must be a str")
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError("top_k must be an int")
    if top_k < 1:
        raise ValueError(f"top_k must be a positive integer, got {top_k}")
    if not question.strip():
        return _EMPTY

    limit = max(HYBRID_LIMIT, top_k)
    candidates: list[IndexHit] = []
    selected: set[str] = set()
    for hit in _hits(index.hybrid(question, limit=limit), "hybrid")[:limit]:
        if hit.chunk.id not in selected:  # keep the first occurrence
            selected.add(hit.chunk.id)
            candidates.append(hit)
    if not candidates:
        return _EMPTY

    seeds = tuple(sorted({hit.chunk.file for hit in candidates}))
    linked = tuple(sorted(set(_files(index.neighbors(seeds)))))
    if linked:
        added = 0
        for hit in _hits(index.chunks_for(linked), "chunks_for"):
            if added == EXPANSION_LIMIT:
                break
            if hit.chunk.id not in selected:
                selected.add(hit.chunk.id)
                candidates.append(hit)
                added += 1

    texts = [hit.chunk.text for hit in candidates]
    scores = _scores(reranker.score(question, texts), len(candidates))
    order = sorted(range(len(candidates)), key=lambda i: (-scores[i], i))[:top_k]

    passages = tuple(
        Passage(
            file=candidates[i].chunk.file,
            location=candidates[i].chunk.location,
            text=candidates[i].chunk.text,
            score=scores[i],
        )
        for i in order
    )
    closest = next(
        (note for note in (_closest_note(candidates[i]) for i in order) if note is not None),
        None,
    )
    return SearchResult(passages=passages, closest_note=closest)


# --- llama.cpp reranker adapter (S-13, P-96) -------------------------------------

_TOKEN_NULL = -1  # llama_cpp.LLAMA_TOKEN_NULL
_RERANK_TEMPLATE = "tokenizer.chat_template.rerank"
# Exact GGUF format. Never interpret arbitrary metadata as a prompt program.
_QWEN3_TEMPLATE = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based "
    'on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n<Instruct>: Given a web search query, retrieve "
    "relevant passages that answer the query\n<Query>: {query}\n<Document>: {document}"
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
)


def _native() -> Any:
    """The llama_cpp C bindings; imported lazily so importing this module loads nothing."""
    from archivist._cuda import preload_cuda12

    preload_cuda12()
    import llama_cpp

    return llama_cpp


class LlamaRanker:
    """Score (question, passage) pairs with a GGUF cross-encoder via llama-cpp-python.

    `handle` is a resident ``llama_cpp.Llama`` created by the caller with
    ``embedding=True`` and ``pooling_type=LLAMA_POOLING_TYPE_RANK``; this class never
    loads a model. `input_limit` is the selected profile's exact reranker token
    limit, counting query, document and the special tokens that wrap them. Each pair
    uses the recognized Qwen3 prompt or the vocabulary's BOS query EOS SEP doc
    EOS format, and is decoded alone for the first classifier output.
    Inputs are never truncated (P-133): a passage that does not fit with the question
    is scored in consecutive, non-overlapping token windows that each fit,
    and its score is the maximum window score. A question that leaves no room for
    passage tokens, a handle without rank pooling (P-134), a tokenizer or runtime
    failure (P-135) or a non-finite score raises :class:`RankerError`.
    """

    def __init__(self, handle: Any, *, input_limit: int) -> None:
        """In: resident handle and budget. Out: validated scorer or RankerError for incompatible models."""
        if isinstance(input_limit, bool) or not isinstance(input_limit, int):
            raise TypeError("input_limit must be an int")
        if input_limit < 1:
            raise ValueError(f"input_limit must be positive, got {input_limit}")
        lib = _native()
        if not handle.context_params.embeddings:
            raise RankerError("reranker handle must be created with embedding=True")
        ctx = handle._ctx.ctx
        # P-134: rank pooling is the only reliable sign of an attached classifier
        # head (llama_model_n_cls_out reports 1 even for models without one).
        pooling = lib.llama_pooling_type(ctx)
        if pooling != lib.LLAMA_POOLING_TYPE_RANK:
            raise RankerError(
                f"reranker handle must use rank pooling (LLAMA_POOLING_TYPE_RANK), got {pooling}"
            )
        capacity = min(lib.llama_n_ctx(ctx), lib.llama_n_batch(ctx), lib.llama_n_ubatch(ctx))
        if input_limit > capacity:
            raise RankerError(
                f"input_limit {input_limit} exceeds the loaded context's capacity {capacity} "
                "(n_ctx, n_batch and n_ubatch must all cover one pair)"
            )

        self._lib = lib
        self._handle = handle
        self._limit = input_limit
        model = handle._model.model
        metadata = getattr(handle, "metadata", None) or {}
        template = lib.llama_model_chat_template(model, b"rerank")
        if _RERANK_TEMPLATE in metadata or template:
            if (
                metadata.get("general.architecture") != "qwen3"
                or metadata.get(_RERANK_TEMPLATE, _QWEN3_TEMPLATE) != _QWEN3_TEMPLATE
                or template != _QWEN3_TEMPLATE.encode()
                or lib.llama_model_n_cls_out(model) != 2
                or lib.llama_model_cls_label(model, 0) != b"yes"
                or lib.llama_model_cls_label(model, 1) != b"no"
            ):
                raise RankerError("unsupported reranker template or classifier labels")
            prefix, rest = _QWEN3_TEMPLATE.split("{query}")
            middle, suffix = rest.split("{document}")
            self._prefix = self._tokens(prefix, special=True)
            self._middle = self._tokens(middle, special=True)
            self._suffix = self._tokens(suffix, special=True)
        else:
            vocab = handle._model.vocab
            eos = lib.llama_vocab_eos(vocab)
            if eos == _TOKEN_NULL:
                eos = lib.llama_vocab_sep(vocab)
            self._prefix = [lib.llama_vocab_bos(vocab)] if lib.llama_vocab_get_add_bos(vocab) else []
            self._suffix = [eos] if lib.llama_vocab_get_add_eos(vocab) else []
            self._middle = self._suffix.copy()
            if lib.llama_vocab_get_add_sep(vocab):
                self._middle.append(lib.llama_vocab_sep(vocab))
            if _TOKEN_NULL in self._prefix + self._middle:
                raise RankerError("reranker vocabulary requests a special token it does not define")

    @property
    def input_limit(self) -> int:
        return self._limit

    def _tokens(self, text: str, *, special: bool = False) -> list[int]:
        """In: text. Out: IDs or RankerError. Only fixed prompt literals may emit controls."""
        try:
            return list(
                self._handle.tokenize(text.encode("utf-8"), add_bos=False, special=special)
            )
        except (RuntimeError, UnicodeError) as exc:  # P-135
            raise RankerError(f"reranker tokenization failed: {exc}") from exc

    def pair_tokens(self, question: str, text: str) -> list[int]:
        """The exact token sequence scored for one pair (llama.cpp ``format_rerank``)."""
        return self._pair(self._tokens(question), self._tokens(text))

    def _pair(self, query: list[int], doc: list[int]) -> list[int]:
        """In: query and document IDs. Out: complete pair for identical budgeting and scoring."""
        return [*self._prefix, *query, *self._middle, *doc, *self._suffix]

    def _rank(self, tokens: list[int]) -> float:
        handle = self._handle
        ctx, batch = handle._ctx, handle._batch
        try:
            ctx.kv_cache_clear()
            batch.reset()
            batch.add_sequence(tokens, 0, False)
            ctx.decode(batch)
            values = self._lib.llama_get_embeddings_seq(ctx.ctx, 0)
            if not values:
                raise RankerError("llama.cpp returned no rank output")
            score = float(values[0])
        except RankerError:
            raise
        except Exception as exc:  # runtime failure: never fabricate a score
            raise RankerError(f"llama.cpp reranking failed: {exc}") from exc
        finally:
            batch.reset()
            ctx.kv_cache_clear()
            handle.reset()
        if not math.isfinite(score):
            raise RankerError(f"llama.cpp returned a non-finite rank score: {score}")
        return score

    def score(self, question: str, texts: Sequence[str]) -> tuple[float, ...]:
        if not isinstance(question, str):
            raise TypeError("question must be a str")
        if isinstance(texts, (str, bytes, bytearray)) or not isinstance(texts, Sequence):
            raise TypeError("texts must be a sequence of str")
        if not all(isinstance(text, str) for text in texts):
            raise TypeError("texts must contain only str")
        if not texts:
            return ()
        query = self._tokens(question)
        fixed = len(self._pair(query, []))  # question plus all wrapping tokens
        room = self._limit - fixed  # passage tokens that fit beside the question
        if room < 1:
            raise RankerError(
                f"question too long for the reranker: {fixed} tokens with special tokens "
                f"leave no room for passage text within the limit {self._limit}"
            )
        docs = [self._tokens(text) for text in texts]  # tokenize everything before decoding
        return tuple(self._score_doc(query, doc, room) for doc in docs)

    def _score_doc(self, query: list[int], doc: list[int], room: int) -> float:
        """P-133: one pair if it fits, else the max over consecutive windows of `room` tokens."""
        if len(doc) <= room:
            return self._rank(self._pair(query, doc))
        return max(
            self._rank(self._pair(query, doc[start : start + room]))
            for start in range(0, len(doc), room)
        )

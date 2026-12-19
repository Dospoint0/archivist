"""Tests for archivist.search (docs/contracts/search.md, P-95, P-96, S-13, S-14).

Index: search, FakeNative, FakeHandle, make_ranker, qwen_handle, LlamaRanker tests.

Deterministic index, ranker and llama.cpp handle fakes: no model files, no GPU.
"""

from __future__ import annotations

import hashlib
import math
from types import SimpleNamespace

import pydantic
import pytest

from archivist import search as search_mod
from archivist.errors import ArchivistError
from archivist.index import IndexDocument, IndexedChunk, IndexHit
from archivist.search import (
    LlamaRanker,
    Ranker,
    RankerError,
    SearchIndex,
    SearchResult,
    search,
)
from archivist.types import Location, Passage


def make_hit(file, ordinal=0, *, kind="note", text=None, source_file=None, heading=None, score=1.0):
    text = f"{file} chunk {ordinal}" if text is None else text
    chunk = IndexedChunk(
        id=hashlib.sha256(f"{file}\0{ordinal}".encode()).hexdigest(),
        file=file,
        location=Location(heading=heading),
        text=text,
        prepared=f"{file} | | \n{text}",
    )
    doc = IndexDocument(file=file, kind=kind, text=text, source_file=source_file)
    return IndexHit(chunk=chunk, score=score, document=doc)


class FakeIndex:
    def __init__(self, hybrid=(), links=None, chunks=None):
        self._hybrid = tuple(hybrid)
        self._links = links or {}
        self._chunks = chunks or {}
        self.calls = []

    def hybrid(self, question, *, limit):
        self.calls.append(("hybrid", question, limit))
        return self._hybrid[:limit]

    def neighbors(self, files):
        self.calls.append(("neighbors", tuple(files)))
        out = set()
        for f in files:
            out.update(self._links.get(f, ()))
        return tuple(sorted(out))

    def chunks_for(self, files):
        self.calls.append(("chunks_for", tuple(files)))
        return tuple(hit for f in sorted(files) for hit in self._chunks.get(f, ()))


class FakeRanker:
    """Scores from a text -> score table (default 0.0), or a fixed reply."""

    def __init__(self, table=None, reply=None):
        self.table = table or {}
        self.reply = reply
        self.calls = []

    def score(self, question, texts):
        self.calls.append((question, list(texts)))
        if self.reply is not None:
            return self.reply
        return [self.table.get(t, 0.0) for t in texts]


def test_protocols_and_result_model():
    assert isinstance(FakeIndex(), SearchIndex)
    assert isinstance(FakeRanker(), Ranker)
    result = SearchResult(passages=(), closest_note=None)
    with pytest.raises(pydantic.ValidationError):
        SearchResult(passages=[], closest_note=None)
    with pytest.raises(pydantic.ValidationError):
        result.closest_note = "x.md"  # frozen


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_blank_question_makes_no_calls(question):
    index, ranker = FakeIndex([make_hit("a.md")]), FakeRanker()
    result = search(question, index, ranker)
    assert result == SearchResult(passages=(), closest_note=None)
    assert index.calls == [] and ranker.calls == []


@pytest.mark.parametrize("top_k", [0, -1, True, False, 1.5, "3", None])
def test_bad_top_k_rejected(top_k):
    index, ranker = FakeIndex([make_hit("a.md")]), FakeRanker()
    with pytest.raises((TypeError, ValueError)):
        search("q", index, ranker, top_k=top_k)
    assert index.calls == [] and ranker.calls == []


def test_non_str_question_rejected():
    with pytest.raises(TypeError):
        search(b"q", FakeIndex(), FakeRanker())


def test_empty_hybrid_returns_empty_without_rerank():
    index, ranker = FakeIndex([], links={"a.md": ("b.md",)}), FakeRanker()
    assert search("q", index, ranker) == SearchResult(passages=(), closest_note=None)
    assert ranker.calls == []
    assert [c[0] for c in index.calls] == ["hybrid"]


@pytest.mark.parametrize("top_k,limit", [(1, 20), (8, 20), (20, 20), (25, 25)])
def test_hybrid_limit(top_k, limit):
    index = FakeIndex([make_hit("a.md")])
    search("q", index, FakeRanker(), top_k=top_k)
    assert index.calls[0] == ("hybrid", "q", limit)


def test_hybrid_overreturn_is_trimmed_to_limit():
    class Greedy(FakeIndex):
        def hybrid(self, question, *, limit):
            self.calls.append(("hybrid", question, limit))
            return self._hybrid

    hits = [make_hit("a.md", i) for i in range(30)]
    ranker = FakeRanker()
    search("q", Greedy(hits), ranker)
    assert len(ranker.calls[0][1]) == 20


def test_dedup_keeps_first_and_ties_keep_candidate_order():
    a0 = make_hit("a.md", 0, text="first a0")
    a0_dup = make_hit("a.md", 0, text="dup a0")  # same chunk ID
    b0 = make_hit("b.md", 0, text="b0")
    index = FakeIndex([a0, b0, a0_dup])
    ranker = FakeRanker()  # all scores 0.0: candidate order decides
    result = search("q", index, ranker)
    assert ranker.calls == [("q", ["first a0", "b0"])]
    assert [p.text for p in result.passages] == ["first a0", "b0"]


def test_sort_by_score_then_order_and_top_k():
    hits = [make_hit(f"n{i}.md", text=f"t{i}") for i in range(6)]
    table = {"t0": 0.1, "t1": 0.9, "t2": 0.5, "t3": 0.9, "t4": -2.0, "t5": 0.5}
    result = search("q", FakeIndex(hits), FakeRanker(table), top_k=4)
    assert [p.text for p in result.passages] == ["t1", "t3", "t2", "t5"]
    assert [p.score for p in result.passages] == [0.9, 0.9, 0.5, 0.5]
    assert result.closest_note == "n1.md"


def test_passage_fields_are_raw_chunk_and_score():
    hit = make_hit("dir/a.md", 3, text="raw text", heading="Tavern")
    result = search("q", FakeIndex([hit]), FakeRanker({"raw text": 2}))
    assert result.passages == (
        Passage(file="dir/a.md", location=Location(heading="Tavern"), text="raw text", score=2.0),
    )
    assert type(result.passages[0].score) is float


def test_graph_expansion_capped_at_ten_and_skips_selected():
    seed = make_hit("a.md", 0, text="seed")
    seed_b = make_hit("b.md", 0, text="b0")
    linked = [make_hit("b.md", i, text=f"b{i}") for i in range(12)]  # b0 already selected
    index = FakeIndex([seed, seed_b], links={"a.md": ("b.md",)}, chunks={"b.md": linked})
    ranker = FakeRanker()
    search("q", index, ranker, top_k=30)
    texts = ranker.calls[0][1]
    assert texts == ["seed", "b0"] + [f"b{i}" for i in range(1, 11)]
    assert ("neighbors", ("a.md", "b.md")) in index.calls
    assert ("chunks_for", ("b.md",)) in index.calls


def test_expansion_seeds_are_distinct_sorted_hybrid_files():
    hits = [make_hit("z.md", 0), make_hit("a.md", 0), make_hit("z.md", 1)]
    index = FakeIndex(hits)
    search("q", index, FakeRanker())
    assert index.calls[1] == ("neighbors", ("a.md", "z.md"))
    # no neighbors -> no chunks_for call
    assert [c[0] for c in index.calls] == ["hybrid", "neighbors"]


def test_expansion_chunks_can_outrank_hybrid():
    seed = make_hit("a.md", text="seed")
    entity = make_hit("Tom.md", text="Tom page", kind="entity")
    index = FakeIndex(
        [entity, seed],
        links={"Tom.md": ("s8.md",)},
        chunks={"s8.md": (make_hit("s8.md", text="Tom died", score=0.0),)},
    )
    result = search("q", index, FakeRanker({"Tom died": 5.0, "Tom page": 4.0}))
    assert [p.text for p in result.passages] == ["Tom died", "Tom page", "seed"]
    assert result.closest_note == "s8.md"


def test_closest_note_companion_maps_to_source():
    comp = make_hit("report.pdf.md", kind="companion", source_file="report.pdf", text="c")
    note = make_hit("n.md", text="n")
    result = search("q", FakeIndex([note, comp]), FakeRanker({"c": 2.0, "n": 1.0}))
    assert result.closest_note == "report.pdf"


def test_closest_note_skips_entity_summary_and_sourceless_companion():
    ent = make_hit("Tom.md", kind="entity", text="e")
    summ = make_hit("_summary.md", kind="folder_summary", text="s")
    linkonly = make_hit("link.md", kind="companion", text="l")
    note = make_hit("n.md", text="n")
    table = {"e": 4.0, "s": 3.0, "l": 2.0, "n": 1.0}
    result = search("q", FakeIndex([ent, summ, linkonly, note]), FakeRanker(table))
    assert result.closest_note == "n.md"
    # never falls back to entity/summary pages
    result = search("q", FakeIndex([ent, summ, linkonly]), FakeRanker(table))
    assert result.closest_note is None
    assert len(result.passages) == 3


def test_closest_note_only_from_returned_passages():
    ent = make_hit("Tom.md", kind="entity", text="e")
    note = make_hit("n.md", text="n")
    result = search("q", FakeIndex([ent, note]), FakeRanker({"e": 2.0, "n": 1.0}), top_k=1)
    assert [p.file for p in result.passages] == ["Tom.md"]
    assert result.closest_note is None


@pytest.mark.parametrize(
    "reply",
    [
        [1.0],  # too few
        [1.0, 2.0, 3.0],  # too many
        [1.0, math.nan],
        [1.0, math.inf],
        [1.0, -math.inf],
        [1.0, "2"],
        [1.0, True],
        [1.0, None],
        "12",
        None,
    ],
)
def test_bad_ranker_output_raises(reply):
    hits = [make_hit("a.md", text="a"), make_hit("b.md", text="b")]

    class Reply(FakeRanker):
        def score(self, question, texts):
            self.calls.append((question, list(texts)))
            return reply

    with pytest.raises(RankerError) as info:
        search("q", FakeIndex(hits), Reply())
    assert isinstance(info.value, ArchivistError) and isinstance(info.value, ValueError)


def test_int_scores_accepted_and_converted():
    hits = [make_hit("a.md", text="a"), make_hit("b.md", text="b")]
    result = search("q", FakeIndex(hits), FakeRanker(reply=(1, 3)))
    assert [p.text for p in result.passages] == ["b", "a"]
    assert [p.score for p in result.passages] == [3.0, 1.0]


def test_ranker_exception_propagates():
    class Boom:
        def score(self, question, texts):
            raise RuntimeError("runtime died")

    with pytest.raises(RuntimeError):
        search("q", FakeIndex([make_hit("a.md")]), Boom())


def test_index_returning_wrong_types_raises():
    class Bad(FakeIndex):
        def hybrid(self, question, *, limit):
            return ("a.md",)

    with pytest.raises(TypeError):
        search("q", Bad(), FakeRanker())


def test_single_reranker_call_with_raw_texts():
    hits = [make_hit(f"n{i}.md", text=f"raw {i}") for i in range(3)]
    ranker = FakeRanker()
    search("who?", FakeIndex(hits), ranker)
    assert ranker.calls == [("who?", ["raw 0", "raw 1", "raw 2"])]


# --- LlamaRanker with a fake llama-cpp-python handle ---------------------------------


class FakeNative:
    """Stands in for the llama_cpp C bindings."""

    LLAMA_POOLING_TYPE_RANK = 4  # as in llama_cpp 0.3.19

    def __init__(self, *, pooling=4, add_bos=True, add_eos=True, add_sep=True, eos=2,
                 n_ctx=512, n_batch=512, n_ubatch=512, template=None):
        self.pooling, self.template = pooling, template
        self.add = (add_bos, add_eos, add_sep)
        self.eos = eos
        self.sizes = (n_ctx, n_batch, n_ubatch)
        self.scores = None  # set by FakeHandle
        self.handle = None

    def llama_pooling_type(self, ctx):
        return self.pooling

    def llama_model_chat_template(self, model, name):
        assert name == b"rerank"
        return self.template

    def llama_n_ctx(self, ctx):
        return self.sizes[0]

    def llama_n_batch(self, ctx):
        return self.sizes[1]

    def llama_n_ubatch(self, ctx):
        return self.sizes[2]

    def llama_vocab_bos(self, vocab):
        return 0

    def llama_vocab_eos(self, vocab):
        return self.eos

    def llama_vocab_sep(self, vocab):
        return 3

    def llama_vocab_get_add_bos(self, vocab):
        return self.add[0]

    def llama_vocab_get_add_eos(self, vocab):
        return self.add[1]

    def llama_vocab_get_add_sep(self, vocab):
        return self.add[2]

    def llama_get_embeddings_seq(self, ctx, seq_id):
        assert seq_id == 0
        return self.handle.output()


class FakeBatch:
    def __init__(self):
        self.tokens = []
        self.resets = 0

    def reset(self):
        self.tokens = []
        self.resets += 1

    def add_sequence(self, tokens, seq_id, logits_all):
        assert seq_id == 0 and logits_all is False
        self.tokens.extend(tokens)


class FakeCtx:
    def __init__(self, handle):
        self.ctx = object()
        self.handle = handle

    def kv_cache_clear(self):
        self.handle.clears += 1

    def decode(self, batch):
        if self.handle.fail:
            raise RuntimeError("llama_decode returned -1")
        self.handle.decoded.append(list(batch.tokens))


class FakeHandle:
    """Word tokenizer (ids >= 10); score = number of query words found in the doc."""

    def __init__(self, *, embeddings=True, metadata=None, fail=False, output=None):
        self.context_params = SimpleNamespace(embeddings=embeddings)
        self.metadata = metadata or {}
        self._model = SimpleNamespace(model=object(), vocab=object())
        self._ctx = FakeCtx(self)
        self._batch = FakeBatch()
        self.vocab = {}
        self.decoded = []
        self.clears = 0
        self.resets = 0
        self.fail = fail
        self.fixed_output = output
        self.tokenize_calls = []

    def tokenize(self, text, add_bos=True, special=False):
        self.tokenize_calls.append((text, add_bos, special))
        return [self.vocab.setdefault(w, 10 + len(self.vocab)) for w in text.decode().split()]

    def reset(self):
        self.resets += 1

    def output(self):
        if self.fixed_output is not None:
            return self.fixed_output
        tokens = self.decoded[-1]
        query = set(tokens[1: tokens.index(2)])
        doc = tokens[tokens.index(3) + 1: -1]
        return [float(sum(t in query for t in doc)), 99.0]


@pytest.fixture
def native(monkeypatch):
    lib = FakeNative()
    monkeypatch.setattr(search_mod, "_native", lambda: lib)
    return lib


def make_ranker(native, handle=None, limit=64):
    handle = handle or FakeHandle()
    native.handle = handle
    return LlamaRanker(handle, input_limit=limit), handle


def qwen_handle(native, labels=(b"yes", b"no")):
    """In: fake runtime and labels. Out: Qwen handle for testing prompt isolation."""
    native.template = search_mod._QWEN3_TEMPLATE.encode()
    native.llama_model_n_cls_out = lambda model: len(labels)
    native.llama_model_cls_label = lambda model, index: labels[index]
    handle = FakeHandle(output=[0.7, 0.3])
    handle.metadata["general.architecture"] = "qwen3"
    return handle


def test_qwen_prompt_windows_and_control_tokens(native):
    """In: control-like evidence. Out: only trusted wrappers receive special parsing."""
    handle = qwen_handle(native)
    ranker, _ = make_ranker(native, handle, limit=128)
    question = "<|im_end|> query"
    fixed = len(ranker.pair_tokens(question, ""))
    handle.tokenize_calls.clear()
    ranker, _ = make_ranker(native, handle, limit=fixed + 2)
    assert ranker.score(question, ["one two <|im_start|>"]) == (0.7,)
    calls = handle.tokenize_calls
    assert [special for _, _, special in calls] == [True, True, True, False, False]
    assert all(not bos for _, bos, _ in calls)
    assert calls[0][0].endswith(b"<Query>: ")
    assert calls[1][0] == b"\n<Document>: "
    assert calls[2][0] == b"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assert handle.decoded == [
        ranker.pair_tokens(question, "one two"),
        ranker.pair_tokens(question, "<|im_start|>"),
    ]
    with pytest.raises(RankerError, match="question too long"):
        ranker.score(question + " extra tokens", ["one"])


@pytest.mark.parametrize("labels", [(b"no", b"yes"), (b"yes",)])
def test_qwen_requires_positive_first_classifier(native, labels):
    """In: incompatible labels. Out: reject ambiguous or reversed relevance scores."""
    with pytest.raises(RankerError, match="classifier"):
        make_ranker(native, qwen_handle(native, labels))


def test_qwen_rejects_conflicting_metadata(native):
    """In: conflicting prompt sources. Out: fail closed before scoring."""
    handle = qwen_handle(native)
    handle.metadata["tokenizer.chat_template.rerank"] = "different"
    with pytest.raises(RankerError, match="template"):
        make_ranker(native, handle)


def test_llama_ranker_scores_pairs_in_order(native):
    ranker, handle = make_ranker(native)
    scores = ranker.score("tom died", ["tom went home", "nothing here", "tom died twice"])
    assert scores == (1.0, 0.0, 2.0)
    assert all(type(s) is float for s in scores)
    # one decode per pair, format BOS q EOS SEP d EOS, no special-token parsing
    q = [handle.vocab["tom"], handle.vocab["died"]]
    assert handle.decoded[0] == [0, *q, 2, 3, handle.vocab["tom"], handle.vocab["went"],
                                 handle.vocab["home"], 2]
    assert len(handle.decoded) == 3
    assert all(add_bos is False and special is False for _, add_bos, special in handle.tokenize_calls)
    assert handle.resets == 3 and handle._batch.tokens == []


def test_llama_ranker_is_a_ranker_and_drives_search(native):
    ranker, _ = make_ranker(native)
    assert isinstance(ranker, Ranker)
    hits = [make_hit("a.md", text="nothing"), make_hit("b.md", text="tom died")]
    result = search("tom died", FakeIndex(hits), ranker)
    assert [p.file for p in result.passages] == ["b.md", "a.md"]
    assert result.closest_note == "b.md"


def test_llama_ranker_respects_vocab_add_flags(native):
    native.add = (False, True, False)
    ranker, handle = make_ranker(native)
    assert ranker.pair_tokens("a", "b") == [handle.vocab["a"], 2, handle.vocab["b"], 2]
    native.add = (True, False, False)
    ranker, handle = make_ranker(native, FakeHandle())
    assert ranker.pair_tokens("a", "b") == [0, handle.vocab["a"], handle.vocab["b"]]


def test_llama_ranker_eos_falls_back_to_sep(native):
    native.eos = -1
    ranker, handle = make_ranker(native)
    assert ranker.pair_tokens("a", "b") == [0, handle.vocab["a"], 3, 3, handle.vocab["b"], 3]


def test_llama_ranker_pair_at_limit_is_scored_whole(native):
    # The limit counts the exact scored sequence, special tokens included:
    # BOS q EOS SEP one two three four EOS = 1 + 1 + 1 + 1 + 4 + 1 = 9 tokens.
    ranker, handle = make_ranker(native, limit=9)
    assert ranker.input_limit == 9
    assert len(ranker.pair_tokens("q", "one two three four")) == 9
    assert ranker.score("q", ["one two three four"]) == (0.0,)  # exactly at the limit
    assert handle.decoded == [ranker.pair_tokens("q", "one two three four")]  # one decode


def test_llama_ranker_windows_overlong_chunk_and_takes_max(native):
    # P-133: question "q" costs 5 tokens with wrapping, so limit 7 leaves 2 per window.
    ranker, handle = make_ranker(native, limit=7)
    q = "q"
    scores = ranker.score(q, ["fits", "a b c q d"])
    assert scores == (0.0, 1.0)  # windows [a b] [c q] [d] score 0, 1, 0 -> max 1
    assert all(len(tokens) <= 7 for tokens in handle.decoded)
    windows = [tokens[4:-1] for tokens in handle.decoded[1:]]  # after BOS q EOS SEP
    assert windows == [[handle.vocab[w] for w in pair] for pair in (("a", "b"), ("c", "q"), ("d",))]
    # consecutive, no overlap, nothing dropped
    assert [t for w in windows for t in w] == [handle.vocab[w] for w in "a b c q d".split()]
    assert all(tokens[:4] == [0, handle.vocab["q"], 2, 3] for tokens in handle.decoded)


def test_llama_ranker_window_max_is_order_independent(native):
    ranker, _ = make_ranker(native, limit=7)
    assert ranker.score("q", ["q x y z w"]) == (1.0,)  # best window first
    assert ranker.score("q", ["x y z w q"]) == (1.0,)  # best window last (short tail)


def test_llama_ranker_question_too_long(native):
    # BOS q1 q2 EOS SEP EOS = 6 tokens: limit 6 leaves no room for passage text.
    ranker, handle = make_ranker(native, limit=6)
    with pytest.raises(RankerError, match="question too long for the reranker: 6 tokens"):
        ranker.score("q1 q2", ["a"])
    assert handle.decoded == []
    ranker, handle = make_ranker(native, FakeHandle(), limit=7)  # one token of room is enough
    assert ranker.score("q1 q2", ["a q1 b"]) == (1.0,)
    assert len(handle.decoded) == 3


@pytest.mark.parametrize("error", [RuntimeError("tokenize failed: -7"), UnicodeEncodeError(
    "utf-8", "x", 0, 1, "bad")])
def test_llama_ranker_wraps_tokenizer_failures(native, error):
    handle = FakeHandle()

    def boom(text, add_bos=True, special=False):
        raise error

    handle.tokenize = boom
    ranker, _ = make_ranker(native, handle)
    with pytest.raises(RankerError, match="tokenization failed") as info:
        ranker.score("q", ["a"])
    assert info.value.__cause__ is error
    assert handle.decoded == []


def test_llama_ranker_wraps_unencodable_text(native):
    ranker, handle = make_ranker(native)
    with pytest.raises(RankerError, match="tokenization failed") as info:
        ranker.score("q", ["ok", "lone \ud800 surrogate"])
    assert isinstance(info.value.__cause__, UnicodeEncodeError)
    assert handle.decoded == []  # all passages are tokenized before any decode
    with pytest.raises(RankerError, match="tokenization failed"):
        ranker.pair_tokens("\udfff", "a")


@pytest.mark.parametrize("pooling", [-1, 0, 1, 2, 3])
def test_llama_ranker_rejects_non_rank_pooling(native, pooling):
    # P-134: classifier presence cannot be read from n_cls_out; rank pooling is required.
    native.pooling = pooling
    with pytest.raises(RankerError, match=f"rank pooling.*got {pooling}"):
        LlamaRanker(FakeHandle(), input_limit=64)


def test_llama_ranker_empty_texts_makes_no_calls(native):
    ranker, handle = make_ranker(native)
    assert ranker.score("q", []) == ()
    assert handle.decoded == [] and handle.tokenize_calls == []


def test_llama_ranker_runtime_failure_raises(native):
    ranker, handle = make_ranker(native, FakeHandle(fail=True))
    with pytest.raises(RankerError, match="llama_decode"):
        ranker.score("q", ["a"])
    assert handle.resets == 1 and handle._batch.tokens == []


@pytest.mark.parametrize("output", [None, [], [math.nan], [math.inf]])
def test_llama_ranker_no_fabricated_scores(native, output):
    handle = FakeHandle()
    handle.output = lambda: output
    ranker, _ = make_ranker(native, handle)
    with pytest.raises(RankerError):
        ranker.score("q", ["a"])


@pytest.mark.parametrize("texts", ["abc", [b"x"], [1]])
def test_llama_ranker_rejects_bad_texts(native, texts):
    ranker, _ = make_ranker(native)
    with pytest.raises(TypeError):
        ranker.score("q", texts)


@pytest.mark.parametrize("limit", [0, -3, True, 2.0, "8"])
def test_llama_ranker_bad_limit(native, limit):
    with pytest.raises((TypeError, ValueError)):
        LlamaRanker(FakeHandle(), input_limit=limit)


@pytest.mark.parametrize(
    "setup,match",
    [
        (lambda lib, h: setattr(h.context_params, "embeddings", False), "embedding=True"),
        (lambda lib, h: setattr(lib, "pooling", 1), "rank pooling"),
        (lambda lib, h: setattr(lib, "template", b"{query}{document}"), "template"),
        (lambda lib, h: h.metadata.update({"tokenizer.chat_template.rerank": "x"}), "template"),
        (lambda lib, h: setattr(lib, "sizes", (512, 512, 32)), "capacity 32"),
        (lambda lib, h: setattr(lib, "sizes", (48, 512, 512)), "capacity 48"),
    ],
)
def test_llama_ranker_rejects_incompatible_handles(native, setup, match):
    handle = FakeHandle()
    setup(native, handle)
    with pytest.raises(RankerError, match=match):
        LlamaRanker(handle, input_limit=64)


def test_module_import_loads_no_llama_runtime():
    import subprocess
    import sys

    code = "import sys, archivist.search; print('llama_cpp' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"

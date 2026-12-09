"""Search: one-hop graph expansion, 10-chunk cap, stable order, dedup by chunk ID (P-95).

Candidate order checked through the texts handed to the single reranker call:
hybrid hits first (first occurrence of each chunk ID), then expansion chunks.
"""

from __future__ import annotations

from search_helpers import FakeIndex, FakeRanker, chunk_ids, expect_eq, make_hit, show, sr

Q = "where did Grimble die?"


def _ranker_texts(ranker: FakeRanker) -> list[str]:
    assert len(ranker.calls) == 1, show(Q, "exactly 1 reranker call", len(ranker.calls))
    return ranker.calls[0][1]


def _texts(hits) -> list[str]:
    return [h.chunk.text for h in hits]


# ---------------------------------------------------------------- seeds


def test_neighbors_seeded_with_distinct_hybrid_files():
    hybrid = [
        make_hit("b0", "b.md"),
        make_hit("a0", "a.md"),
        make_hit("b1", "b.md"),
        make_hit("c0", "sub/c.md"),
        make_hit("a1", "a.md"),
    ]
    index = FakeIndex(hybrid)
    sr().search(Q, index, FakeRanker())
    calls = index.calls_named("neighbors")
    inp = {"hybrid files": [h.chunk.file for h in hybrid]}
    assert calls, show(inp, "neighbors called with the hybrid files", "neighbors never called")
    seeded = [f for call in calls for f in call]
    expect_eq({**inp, "check": "set of seed files"}, ["a.md", "b.md", "sub/c.md"], sorted(set(seeded)))
    expect_eq({**inp, "check": "seed files are distinct"}, len(set(seeded)), len(seeded))


def test_neighbor_chunks_are_added_after_hybrid_candidates():
    hybrid = [make_hit("a0", "a.md"), make_hit("a1", "a.md")]
    pool = [make_hit("n0", "linked.md"), make_hit("n1", "linked.md")]
    index = FakeIndex(hybrid, links={"a.md": ("linked.md",)}, pool=pool)
    ranker = FakeRanker()
    sr().search(Q, index, ranker)
    inp = {"hybrid": chunk_ids(hybrid), "a.md links": ["linked.md"], "pool": chunk_ids(pool)}
    expect_eq(inp, _texts(hybrid + pool), _ranker_texts(ranker))


def test_expansion_is_one_hop_only():
    # a.md (hybrid) -> b.md -> c.md: c.md is two hops away and must not contribute.
    hybrid = [make_hit("a0", "a.md")]
    pool = [make_hit("b0", "b.md"), make_hit("c0", "c.md")]
    links = {"a.md": ("b.md",), "b.md": ("a.md", "c.md"), "c.md": ("b.md",)}
    index = FakeIndex(hybrid, links=links, pool=pool)
    ranker = FakeRanker()
    result = sr().search(Q, index, ranker)
    inp = {"hybrid": ["a0 (a.md)"], "links": links, "pool": ["b0 (b.md)", "c0 (c.md)"]}
    expect_eq(inp, _texts([hybrid[0], pool[0]]), _ranker_texts(ranker))
    expect_eq({**inp, "check": "passage files"}, ["a.md", "b.md"], sorted(p.file for p in result.passages))


def test_no_links_means_only_hybrid_candidates():
    hybrid = [make_hit("a0", "a.md"), make_hit("b0", "b.md")]
    unrelated = [make_hit("z0", "z.md")]
    index = FakeIndex(hybrid, links={"z.md": ("q.md",)}, pool=unrelated)
    ranker = FakeRanker()
    sr().search(Q, index, ranker)
    expect_eq({"hybrid": chunk_ids(hybrid), "links": "none from hybrid files"}, _texts(hybrid), _ranker_texts(ranker))


# ---------------------------------------------------------------- cap and order


def test_expansion_capped_at_10_chunks_in_retrieval_order():
    hybrid = [make_hit("h0", "seed.md")]
    pool = [make_hit(f"n{i:02d}", f"linked{i % 3}.md") for i in range(15)]
    links = {"seed.md": ("linked0.md", "linked1.md", "linked2.md")}
    index = FakeIndex(hybrid, links=links, pool=pool)
    ranker = FakeRanker()
    sr().search(Q, index, ranker)
    inp = {"hybrid": ["h0"], "chunks_for order": chunk_ids(pool)}
    expect_eq(inp, _texts(hybrid + pool[:10]), _ranker_texts(ranker))


def test_expansion_cap_is_10_even_with_large_top_k():
    hybrid = [make_hit("h0", "seed.md")]
    pool = [make_hit(f"n{i:02d}", "linked.md") for i in range(30)]
    index = FakeIndex(hybrid, links={"seed.md": ("linked.md",)}, pool=pool)
    ranker = FakeRanker()
    result = sr().search(Q, index, ranker, top_k=40)
    inp = {"hybrid": ["h0"], "pool size": 30, "top_k": 40}
    expect_eq({**inp, "check": "reranked candidates"}, _texts(hybrid + pool[:10]), _ranker_texts(ranker))
    expect_eq({**inp, "check": "passage count"}, 11, len(result.passages))


def test_expansion_keeps_chunks_for_order_not_sorted():
    # chunks_for order is deliberately not alphabetical by ID, file or text.
    hybrid = [make_hit("h0", "seed.md")]
    pool = [
        make_hit("zz", "linked.md", text="zulu"),
        make_hit("mm", "linked.md", text="alpha"),
        make_hit("aa", "linked.md", text="mike"),
    ]
    index = FakeIndex(hybrid, links={"seed.md": ("linked.md",)}, fixed_chunks=pool)
    ranker = FakeRanker()
    sr().search(Q, index, ranker)
    inp = {"hybrid": ["h0"], "chunks_for returns": chunk_ids(pool)}
    expect_eq(inp, _texts(hybrid + pool), _ranker_texts(ranker))


def test_expansion_skips_already_selected_ids_and_cap_counts_new_chunks_only():
    hybrid = [make_hit("h0", "seed.md"), make_hit("h1", "seed.md")]
    new = [make_hit(f"n{i:02d}", "linked.md") for i in range(12)]
    # chunks_for repeats the hybrid chunks and one expansion chunk; none may count twice.
    returned = [hybrid[1], new[0], new[1], hybrid[0], new[1]] + new[2:]
    index = FakeIndex(hybrid, links={"seed.md": ("linked.md",)}, fixed_chunks=returned)
    ranker = FakeRanker()
    sr().search(Q, index, ranker)
    inp = {"hybrid": chunk_ids(hybrid), "chunks_for returns": chunk_ids(returned)}
    expect_eq(inp, _texts(hybrid + new[:10]), _ranker_texts(ranker))


# ---------------------------------------------------------------- dedup


def test_duplicate_hybrid_ids_keep_first_occurrence():
    first = make_hit("dup", "a.md", text="first copy", score=0.9)
    second = make_hit("dup", "a.md", text="second copy", score=0.5)
    other = make_hit("o0", "b.md", text="other")
    hybrid = [first, other, second]
    index = FakeIndex(hybrid)
    ranker = FakeRanker({"first copy": 2.0, "second copy": 3.0, "other": 1.0})
    result = sr().search(Q, index, ranker)
    inp = {"hybrid": [("dup", "first copy"), ("o0", "other"), ("dup", "second copy")]}
    expect_eq({**inp, "check": "reranked texts"}, ["first copy", "other"], _ranker_texts(ranker))
    expect_eq({**inp, "check": "passage texts"}, ["first copy", "other"], [p.text for p in result.passages])


def test_no_duplicate_passages_returned():
    a = make_hit("a0", "a.md", text="alpha")
    b = make_hit("b0", "b.md", text="beta")
    hybrid = [a, b, a, b, a]
    index = FakeIndex(hybrid, links={"a.md": ("b.md",)}, pool=[b])
    ranker = FakeRanker({"alpha": 1.0, "beta": 2.0})
    result = sr().search(Q, index, ranker)
    inp = {"hybrid": chunk_ids(hybrid), "a.md links": ["b.md"]}
    expect_eq({**inp, "check": "reranked texts"}, ["alpha", "beta"], _ranker_texts(ranker))
    expect_eq({**inp, "check": "passage texts"}, ["beta", "alpha"], [p.text for p in result.passages])

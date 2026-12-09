"""VaultIndex: update/delete/replace, hybrid, neighbors, chunks_for, persistence,
profile compatibility (index.md P-93, D17, D19, D22)."""

from __future__ import annotations

import math
import shutil

import pytest

from index_helpers import (  # noqa: F401  (fixtures)
    FakeProfile,
    chunk,
    compat_error_types,
    data_dir,
    doc,
    expect_eq,
    expect_true,
    ix,
    opened,
    profile,
    show,
)


def corpus():
    return [
        doc("tavern.md", "## Quest\n\nThe tavern keeper Zorblax handed the party a sealed quest.\n",
            targets=("river.md",)),
        doc("infirmary.md", "## Ward\n\nThe doctor treated the wounded soldier.\n"),
        doc("market.md", "## Stalls\n\nThe baker sold fresh bread every morning.\n",
            targets=("tavern.md",)),
        doc("lore/river.md", "The party crossed the cold river at dawn.\n",
            folder_summary="Places of the realm."),
    ]


def brief(hits):
    return [(h.chunk.file, h.chunk.text, round(h.score, 6)) for h in hits]


def check_order(question, hits):
    """Higher score first; equal scores ordered by chunk ID; no duplicates."""
    ids = [h.chunk.id for h in hits]
    expect_eq((question, "no duplicate chunk ids"), len(ids), len(set(ids)))
    for a, b in zip(hits, hits[1:]):
        ok = a.score > b.score or (a.score == b.score and a.chunk.id < b.chunk.id)
        expect_true(question, "score desc, ties by chunk id asc", ok,
                    [(h.chunk.id, h.score) for h in hits])


# ---------------------------------------------------------------- hybrid


def test_hybrid_on_empty_index_returns_nothing(data_dir, profile):
    with opened(data_dir, profile) as idx:
        expect_eq("hybrid('anything') on empty index", (), tuple(idx.hybrid("anything", limit=5)))


def test_hybrid_finds_invented_name_by_keyword(data_dir, profile):
    # The fake embedder ignores capitalised words, so only keyword search sees "Zorblax".
    with opened(data_dir, profile) as idx:
        idx.update(corpus(), [])
        q = "Zorblax"
        hits = idx.hybrid(q, limit=3)
        expect_true(q, "at least one hit", len(hits) > 0, brief(hits))
        expect_eq((q, brief(hits)), "tavern.md", hits[0].chunk.file)
        expect_true(q, "top hit text contains Zorblax", "Zorblax" in hits[0].chunk.text,
                    hits[0].chunk.text)
        check_order(q, hits)


def test_hybrid_finds_paraphrase_by_vector(data_dir, profile):
    # No query word occurs in any note; only the (synonym-aware) vectors match.
    with opened(data_dir, profile) as idx:
        idx.update(corpus(), [])
        q = "which physician healed an injured warrior"
        hits = idx.hybrid(q, limit=3)
        expect_true(q, "at least one hit", len(hits) > 0, brief(hits))
        expect_eq((q, brief(hits)), "infirmary.md", hits[0].chunk.file)
        check_order(q, hits)


def test_hybrid_hit_fields(data_dir, profile):
    docs = corpus()
    by_file = {d.file: d for d in docs}
    with opened(data_dir, profile) as idx:
        idx.update(docs, [])
        hits = idx.hybrid("Zorblax quest", limit=10)
        expect_true("Zorblax quest", "hits", len(hits) > 0, hits)
        for h in hits:
            d = by_file[h.chunk.file]
            expect_eq(("hit.document for", h.chunk.file), d, h.document)
            expected = {c.id: c for c in chunk(d, profile)}
            expect_eq(("hit.chunk equals chunk_document output", h.chunk.id),
                      expected.get(h.chunk.id), h.chunk)
            expect_true(h.chunk.id, "score is a float", isinstance(h.score, float), h.score)


def test_hybrid_respects_limit(data_dir, profile):
    with opened(data_dir, profile) as idx:
        idx.update(corpus(), [])
        for limit in (1, 2):
            hits = idx.hybrid("the party", limit=limit)
            expect_true(("the party", limit), f"<= {limit} hits", len(hits) <= limit, brief(hits))
            check_order("the party", hits)


def test_hybrid_equal_scores_ordered_by_chunk_id(data_dir, profile):
    twins = [doc("twin2.md", "Quorvex guards the northern bridge.\n"),
             doc("twin1.md", "Quorvex guards the northern bridge.\n")]
    with opened(data_dir, profile) as idx:
        idx.update(twins, [])
        hits = idx.hybrid("Quorvex", limit=5)
        expect_eq(("Quorvex", brief(hits)), {"twin1.md", "twin2.md"},
                  {h.chunk.file for h in hits})
        check_order("Quorvex", hits)


def test_hybrid_and_chunks_independent_of_caller_order(tmp_path, profile):
    docs = corpus()
    results = []
    for name, order in (("fwd", docs), ("rev", list(reversed(docs)))):
        d = tmp_path / name
        d.mkdir()
        with opened(d, profile) as idx:
            idx.update(order, [])
            hy = idx.hybrid("party quest", limit=10)
            cf = idx.chunks_for(["market.md", "infirmary.md", "tavern.md", "lore/river.md"])
            results.append(([(h.chunk.id, h.score) for h in hy], [h.chunk.id for h in cf]))
    (hy1, cf1), (hy2, cf2) = results
    expect_eq("hybrid ids: forward vs reversed update order",
              [i for i, _ in hy1], [i for i, _ in hy2])
    for (i, s1), (_, s2) in zip(hy1, hy2):
        expect_true(i, "same score", math.isclose(s1, s2, rel_tol=1e-9, abs_tol=1e-12), (s1, s2))
    expect_eq("chunks_for ids: forward vs reversed update order", cf1, cf2)


def test_embedding_inputs_within_limit_and_prepared_used(data_dir):
    p = FakeProfile(input_limit=20, prefix_headroom=8)
    long_doc = doc("long/essay.md", "## Essay\n\n" + " ".join(f"w{i}" for i in range(90)) + "\n",
                   folder_summary="Essays " + "word " * 30)
    with opened(data_dir, p) as idx:
        idx.update([long_doc], [])
        embedded = p.embedded()
        prepared = [c.prepared for c in chunk(long_doc, p)]
        missing = [x for x in prepared if x not in embedded]
        expect_eq(("every chunk.prepared is an embed input", long_doc.file), [], missing)
        p.embed_calls.clear()
        question = " ".join(f"q{i}" for i in range(3 * p.input_limit))
        idx.hybrid(question, limit=3)
        over = [(p.count_tokens(t), t[:40]) for t in p.embedded()
                if p.count_tokens(t) > p.input_limit]
        expect_eq((question[:40] + "...", f"query embed input <= {p.input_limit} tokens"),
                  [], over)
        expect_true(question[:40], "query was embedded", len(p.embedded()) > 0, p.embed_calls)


def test_short_query_embedded_without_note_prefix(data_dir, profile):
    with opened(data_dir, profile) as idx:
        idx.update(corpus(), [])
        profile.embed_calls.clear()
        q = "which physician healed an injured warrior"
        idx.hybrid(q, limit=2)
        got = profile.embedded()
        expect_true(q, "query text passed to embed", any(q in t for t in got), got)
        expect_true(q, "no note prefix in query embedding",
                    not any(" | " in t for t in got), got)


# ---------------------------------------------------------------- update semantics


def test_replace_drops_old_text(data_dir, profile):
    v1 = doc("tavern.md", "## Quest\n\nThe keeper Zorblax gave a quest.\n")
    v2 = doc("tavern.md", "## Quest\n\nThe keeper Mirela gave a map.\n")
    with opened(data_dir, profile) as idx:
        idx.update([v1], [])
        idx.update([v2], [])
        hits = idx.hybrid("Zorblax", limit=10)
        stale = [h.chunk.text for h in hits if "Zorblax" in h.chunk.text]
        expect_eq(("hybrid('Zorblax') after replace", v2.text), [], stale)
        got = [h.chunk for h in idx.chunks_for(["tavern.md"])]
        expect_eq(("chunks_for after replace", v2.text), list(chunk(v2, profile)), got)
        docs = {h.document for h in idx.chunks_for(["tavern.md"])}
        expect_eq("document after replace", {v2}, docs)


def test_replace_with_fewer_chunks_removes_tail(data_dir, profile):
    v1 = doc("s.md", "# A\n\nalpha one\n\n# B\n\nbeta two\n\n# C\n\nGammaxor three\n")
    v2 = doc("s.md", "# A\n\nalpha only now\n")
    with opened(data_dir, profile) as idx:
        idx.update([v1], [])
        idx.update([v2], [])
        got = [h.chunk.text for h in idx.chunks_for(["s.md"])]
        expect_eq((v1.text, v2.text), [c.text for c in chunk(v2, profile)], got)
        hits = idx.hybrid("Gammaxor", limit=10)
        expect_eq("hybrid('Gammaxor') after shrink", [],
                  [h.chunk.text for h in hits if "Gammaxor" in h.chunk.text])


def test_delete_removes_file(data_dir, profile):
    with opened(data_dir, profile) as idx:
        idx.update(corpus(), [])
        idx.update([], ["tavern.md"])
        expect_eq("chunks_for(['tavern.md']) after delete", (), tuple(idx.chunks_for(["tavern.md"])))
        hits = idx.hybrid("Zorblax", limit=10)
        expect_eq("hybrid files after delete", [],
                  [h.chunk.file for h in hits if h.chunk.file == "tavern.md"])
        expect_eq("neighbors(['market.md']) after deleting tavern.md", (),
                  tuple(idx.neighbors(["market.md"])))
        # others intact
        expect_true("infirmary.md still indexed", "chunks",
                    len(idx.chunks_for(["infirmary.md"])) > 0, ())


def test_update_and_delete_in_one_call(data_dir, profile):
    with opened(data_dir, profile) as idx:
        idx.update(corpus(), [])
        new = doc("forge.md", "The smith Hralgo forged a blade.\n")
        idx.update([new], ["market.md"])
        expect_eq("market.md deleted", (), tuple(idx.chunks_for(["market.md"])))
        expect_eq("forge.md added", list(chunk(new, profile)),
                  [h.chunk for h in idx.chunks_for(["forge.md"])])


def test_overlapping_changed_and_deleted_rejected(data_dir, profile):
    docs = corpus()
    with opened(data_dir, profile) as idx:
        idx.update(docs, [])
        before = [h.chunk for h in idx.chunks_for(["tavern.md"])]
        bad = doc("tavern.md", "Replaced text Vexmoor.\n")
        with pytest.raises(Exception) as info:
            idx.update([bad], ["tavern.md"])
        expect_true("update([tavern.md], ['tavern.md'])", "raises", info.value is not None,
                    info.value)
        after = [h.chunk for h in idx.chunks_for(["tavern.md"])]
        expect_eq("state unchanged after rejected update", before, after)


def test_empty_update_is_noop(data_dir, profile):
    with opened(data_dir, profile) as idx:
        idx.update(corpus(), [])
        before = [h.chunk.id for h in idx.chunks_for(["tavern.md", "market.md"])]
        idx.update([], [])
        after = [h.chunk.id for h in idx.chunks_for(["tavern.md", "market.md"])]
        expect_eq("update([], [])", before, after)


# ---------------------------------------------------------------- chunks_for


def test_chunks_for_ordering_and_zero_score(data_dir, profile):
    docs = [
        doc("b.md", "# One\n\nbee one\n\n# Two\n\nbee two\n\n# Three\n\nbee three\n"),
        doc("a.md", "# One\n\nay one\n\n# Two\n\nay two\n"),
        doc("c/d.md", "dee words only\n"),
    ]
    by_file = {d.file: d for d in docs}
    with opened(data_dir, profile) as idx:
        idx.update(docs, [])
        hits = idx.chunks_for(["c/d.md", "b.md", "a.md", "missing.md"])
        expected = [c for f in ("a.md", "b.md", "c/d.md") for c in chunk(by_file[f], profile)]
        expect_eq("chunks_for(['c/d.md','b.md','a.md','missing.md'])",
                  [(c.file, c.id) for c in expected], [(h.chunk.file, h.chunk.id) for h in hits])
        expect_eq("chunks_for chunks", expected, [h.chunk for h in hits])
        expect_eq("chunks_for scores", [0.0] * len(hits), [h.score for h in hits])
        for h in hits:
            expect_eq(("document", h.chunk.file), by_file[h.chunk.file], h.document)
        expect_eq("chunks_for([])", (), tuple(idx.chunks_for([])))
        expect_eq("chunks_for(['missing.md'])", (), tuple(idx.chunks_for(["missing.md"])))


# ---------------------------------------------------------------- neighbors


def test_neighbors_both_directions(data_dir, profile):
    docs = [
        doc("a.md", "alpha\n", targets=("b.md",)),
        doc("b.md", "beta\n"),
        doc("c.md", "gamma\n", targets=("a.md",)),
        doc("d.md", "delta\n"),
    ]
    with opened(data_dir, profile) as idx:
        idx.update(docs, [])
        expect_eq("neighbors(['a.md'])", ("b.md", "c.md"), tuple(idx.neighbors(["a.md"])))
        expect_eq("neighbors(['b.md'])", ("a.md",), tuple(idx.neighbors(["b.md"])))
        expect_eq("neighbors(['c.md'])", ("a.md",), tuple(idx.neighbors(["c.md"])))
        expect_eq("neighbors(['d.md'])", (), tuple(idx.neighbors(["d.md"])))
        expect_eq("neighbors(['b.md','c.md'])", ("a.md",),
                  tuple(idx.neighbors(["c.md", "b.md"])))
        expect_eq("neighbors(['nope.md'])", (), tuple(idx.neighbors(["nope.md"])))


def test_neighbors_sorted_deduplicated(data_dir, profile):
    docs = [
        doc("hub.md", "hub\n", targets=("z.md", "m.md", "z.md")),
        doc("z.md", "zed\n", targets=("hub.md",)),
        doc("m.md", "em\n"),
        doc("e.md", "ee\n", targets=("hub.md",)),
    ]
    with opened(data_dir, profile) as idx:
        idx.update(docs, [])
        expect_eq("neighbors(['hub.md'])", ("e.md", "m.md", "z.md"),
                  tuple(idx.neighbors(["hub.md"])))


def test_edges_to_absent_target_wait_until_added(data_dir, profile):
    a = doc("a.md", "alpha\n", targets=("ghost.md",))
    ghost = doc("ghost.md", "boo\n")
    with opened(data_dir, profile) as idx:
        idx.update([a], [])
        expect_eq("neighbors(['a.md']) target absent", (), tuple(idx.neighbors(["a.md"])))
        idx.update([ghost], [])
        expect_eq("neighbors(['a.md']) after ghost added", ("ghost.md",),
                  tuple(idx.neighbors(["a.md"])))
        expect_eq("neighbors(['ghost.md'])", ("a.md",), tuple(idx.neighbors(["ghost.md"])))
        idx.update([], ["ghost.md"])
        expect_eq("neighbors(['a.md']) after ghost deleted", (), tuple(idx.neighbors(["a.md"])))
        idx.update([ghost], [])
        expect_eq("neighbors(['a.md']) after ghost re-added", ("ghost.md",),
                  tuple(idx.neighbors(["a.md"])))


def test_outgoing_edges_replaced_and_removed(data_dir, profile):
    a1 = doc("a.md", "alpha\n", targets=("b.md",))
    a2 = doc("a.md", "alpha two\n", targets=("c.md",))
    docs = [a1, doc("b.md", "beta\n"), doc("c.md", "gamma\n")]
    with opened(data_dir, profile) as idx:
        idx.update(docs, [])
        idx.update([a2], [])
        expect_eq("neighbors(['b.md']) after a.md retargeted", (), tuple(idx.neighbors(["b.md"])))
        expect_eq("neighbors(['a.md'])", ("c.md",), tuple(idx.neighbors(["a.md"])))
        idx.update([], ["a.md"])
        expect_eq("neighbors(['c.md']) after a.md deleted", (), tuple(idx.neighbors(["c.md"])))
        idx.update([doc("a.md", "alpha back\n")], [])
        expect_eq("neighbors(['c.md']) after a.md re-added without targets", (),
                  tuple(idx.neighbors(["c.md"])))


# ---------------------------------------------------------------- persistence


def snapshot_state(idx):
    files = ["tavern.md", "infirmary.md", "market.md", "lore/river.md"]
    return (
        [(h.chunk.id, round(h.score, 9)) for h in idx.hybrid("Zorblax", limit=5)],
        [(h.chunk.id, round(h.score, 9)) for h in
         idx.hybrid("which physician healed an injured warrior", limit=5)],
        [h for h in idx.chunks_for(files)],
        {f: tuple(idx.neighbors([f])) for f in files},
    )


def test_state_persists_across_close_and_reopen(data_dir, profile):
    with opened(data_dir, profile) as idx:
        idx.update(corpus(), [])
        before = snapshot_state(idx)
    with opened(data_dir, FakeProfile()) as idx:
        after = snapshot_state(idx)
    for name, b, a in zip(("hybrid kw", "hybrid vec", "chunks_for", "neighbors"), before, after):
        expect_eq(("after close/reopen", name), b, a)


def test_deletes_persist_across_reopen(data_dir, profile):
    with opened(data_dir, profile) as idx:
        idx.update(corpus(), [])
        idx.update([], ["tavern.md"])
    with opened(data_dir, profile) as idx:
        expect_eq("chunks_for(['tavern.md']) after reopen", (),
                  tuple(idx.chunks_for(["tavern.md"])))
        expect_eq("neighbors(['market.md']) after reopen", (), tuple(idx.neighbors(["market.md"])))


def test_update_persists_before_close(tmp_path, profile):
    live = tmp_path / "live"
    live.mkdir()
    idx = ix().open_index(live, profile)
    try:
        idx.update(corpus(), [])
        expected = [h.chunk for h in idx.chunks_for(["tavern.md"])]
        copy = tmp_path / "copy"
        shutil.copytree(live, copy)  # as if the process died right after update()
    finally:
        idx.close()
    with opened(copy, FakeProfile()) as again:
        expect_eq("chunks_for(['tavern.md']) from a copy taken right after update()",
                  expected, [h.chunk for h in again.chunks_for(["tavern.md"])])


# ---------------------------------------------------------------- compatibility


def test_profile_id_mismatch_raises_typed_compatibility_error(data_dir, profile):
    from archivist.errors import ArchivistError

    with opened(data_dir, profile) as idx:
        idx.update(corpus(), [])
    other = FakeProfile(profile_id="fake-bow-v2")
    types = compat_error_types()
    expect_true("archivist.index / archivist.errors", "an exception class named *Compat*",
                len(types) > 0, types)
    raised: BaseException | None = None
    idx = None
    try:
        idx = ix().open_index(data_dir, other)
        idx.hybrid("Zorblax", limit=3)  # mismatch must not silently use old state
    except Exception as e:  # noqa: BLE001
        raised = e
    finally:
        if idx is not None:
            try:
                idx.close()
            except Exception:  # noqa: BLE001
                pass
    expect_true("open_index with profile_id 'fake-bow-v2' over 'fake-bow-v1' data",
                f"raises one of {[t.__name__ for t in types]} (an ArchivistError)",
                isinstance(raised, types) and isinstance(raised, ArchivistError),
                repr(raised))
    # The stored index is left intact for a rebuild decision.
    with opened(data_dir, FakeProfile()) as idx2:
        expect_true("reopen with original profile after mismatch", "data still present",
                    len(idx2.chunks_for(["tavern.md"])) > 0, ())


def test_fresh_dir_accepts_any_profile(tmp_path):
    d = tmp_path / "fresh"
    d.mkdir()
    with opened(d, FakeProfile(profile_id="something-else")) as idx:
        idx.update([doc("x.md", "Brannok sails.\n")], [])
        expect_true("fresh index", "one hit for Brannok",
                    len(idx.hybrid("Brannok", limit=2)) >= 1, ())

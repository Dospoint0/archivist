"""Search: Passage fields, SearchResult type, closest_note rules (P-96, types.md)."""

from __future__ import annotations

from search_helpers import FakeIndex, FakeRanker, Location, Passage, expect_eq, make_hit, show, sr

Q = "When did the party reach Fairnilee?"


# ---------------------------------------------------------------- Passage fields


def test_passage_fields_from_indexed_chunk_and_reranker_score():
    hybrid = [
        make_hit(
            "c0",
            "books/alice/ch1.md",
            text="Alice was beginning to get very tired\n\nof sitting by her sister",
            location=Location(heading="Down the Rabbit-Hole"),
            score=0.2,
        ),
        make_hit(
            "c1",
            "pdfs/map.pdf.md",
            text="  The ford lies east of the hill.  ",
            location=Location(page=3),
            kind="companion",
            source_file="pdfs/map.pdf",
            score=0.9,
        ),
        make_hit(
            "c2",
            "audio/s3.m4a.md",
            text="we met the ferryman at dawn",
            location=Location(timestamp="01:02:03"),
            kind="companion",
            source_file="audio/s3.m4a",
            score=0.5,
        ),
        make_hit("c3", "intro.md", text="No heading here.", location=Location(), score=0.1),
    ]
    scores = {h.chunk.text: s for h, s in zip(hybrid, [4.0, 3.0, 2.5, 1.0])}
    result = sr().search(Q, FakeIndex(hybrid), FakeRanker(scores))
    expected = [
        Passage(file=h.chunk.file, location=h.chunk.location, text=h.chunk.text, score=scores[h.chunk.text])
        for h in hybrid
    ]
    inp = {"chunks": [(h.chunk.id, h.chunk.file, h.chunk.location, h.chunk.text) for h in hybrid], "scores": scores}
    expect_eq(inp, expected, list(result.passages))


def test_passages_are_typed_passage_objects_in_a_tuple():
    hybrid = [make_hit("c0", "a.md"), make_hit("c1", "b.md")]
    result = sr().search(Q, FakeIndex(hybrid), FakeRanker())
    assert isinstance(result, sr().SearchResult), show(Q, "SearchResult", type(result))
    assert isinstance(result.passages, tuple), show(Q, "tuple of passages", type(result.passages))
    kinds = [type(p).__name__ for p in result.passages]
    assert all(isinstance(p, Passage) for p in result.passages), show(Q, "all archivist.types.Passage", kinds)


def test_passage_text_is_raw_not_prepared():
    hit = make_hit("c0", "deep/folder/n.md", text="Raw body only.", prepared="deep/folder/n.md | deep/folder | summary\nRaw body only.")
    result = sr().search(Q, FakeIndex([hit]), FakeRanker())
    inp = {"text": hit.chunk.text, "prepared": hit.chunk.prepared}
    expect_eq(inp, ["Raw body only."], [p.text for p in result.passages])


def test_passage_score_is_float_reranker_score():
    hits = [make_hit("c0", "a.md", text="a", score=0.123)]
    result = sr().search(Q, FakeIndex(hits), FakeRanker({"a": 0.875}))
    p = result.passages[0]
    expect_eq({"hybrid score": 0.123, "reranker score": 0.875}, 0.875, p.score)
    assert isinstance(p.score, float), show({"reranker score": 0.875}, "float", type(p.score))


def test_passage_file_is_indexed_file_for_companions():
    # Passage.file is the indexed file (the companion), not the companion's source.
    hit = make_hit("c0", "audio/s3.m4a.md", text="spoken", kind="companion", source_file="audio/s3.m4a",
                   location=Location(timestamp="00:10:00"))
    result = sr().search(Q, FakeIndex([hit]), FakeRanker())
    inp = {"chunk file": "audio/s3.m4a.md", "source_file": "audio/s3.m4a"}
    expect_eq(inp, "audio/s3.m4a.md", result.passages[0].file)
    expect_eq(inp, Location(timestamp="00:10:00"), result.passages[0].location)


def test_expansion_passages_get_reranker_scores_not_zero():
    hybrid = [make_hit("h0", "seed.md", text="seed")]
    pool = [make_hit("e0", "linked.md", text="linked", score=0.0)]
    index = FakeIndex(hybrid, links={"seed.md": ("linked.md",)}, pool=pool)
    result = sr().search(Q, index, FakeRanker({"seed": 1.0, "linked": 5.5}))
    inp = {"hybrid": ["seed"], "expansion": ["linked (index score 0)"], "reranker": {"seed": 1.0, "linked": 5.5}}
    expect_eq(inp, [("linked.md", "linked", 5.5), ("seed.md", "seed", 1.0)],
              [(p.file, p.text, p.score) for p in result.passages])


# ---------------------------------------------------------------- closest_note


def _closest(hits, scores, top_k=8):
    return sr().search(Q, FakeIndex(hits), FakeRanker(scores), top_k=top_k)


def test_closest_note_is_best_ranked_user_note_path():
    hits = [make_hit("c0", "a.md", text="low"), make_hit("c1", "sub/b.md", text="high")]
    result = _closest(hits, {"low": 1.0, "high": 2.0})
    expect_eq({"notes": {"a.md": 1.0, "sub/b.md": 2.0}}, "sub/b.md", result.closest_note)


def test_closest_note_skips_entity_and_folder_summary():
    hits = [
        make_hit("e0", "_Grimble.md", text="entity", kind="entity"),
        make_hit("f0", "sub/sub.md", text="summary", kind="folder_summary"),
        make_hit("n0", "sub/session3.md", text="note"),
    ]
    result = _closest(hits, {"entity": 9.0, "summary": 8.0, "note": 1.0})
    inp = {"ranked": [("_Grimble.md", "entity", 9.0), ("sub/sub.md", "folder_summary", 8.0), ("sub/session3.md", "note", 1.0)]}
    expect_eq(inp, "sub/session3.md", result.closest_note)
    expect_eq({**inp, "check": "entity/summary passages still returned"}, 3, len(result.passages))


def test_closest_note_companion_maps_to_source_file():
    hits = [
        make_hit("e0", "_Grimble.md", text="entity", kind="entity"),
        make_hit("a0", "audio/s3.m4a.md", text="audio", kind="companion", source_file="audio/s3.m4a",
                 location=Location(timestamp="00:01:00")),
        make_hit("n0", "notes.md", text="note"),
    ]
    result = _closest(hits, {"entity": 9.0, "audio": 5.0, "note": 1.0})
    inp = {"ranked": [("_Grimble.md", "entity"), ("audio/s3.m4a.md", "companion of audio/s3.m4a"), ("notes.md", "note")]}
    expect_eq(inp, "audio/s3.m4a", result.closest_note)


def test_closest_note_skips_companion_without_source_file():
    hits = [
        make_hit("c0", "links/x.md.md", text="companion", kind="companion", source_file=None),
        make_hit("n0", "y.md", text="note"),
    ]
    result = _closest(hits, {"companion": 5.0, "note": 1.0})
    inp = {"ranked": [("links/x.md.md", "companion, source_file=None", 5.0), ("y.md", "note", 1.0)]}
    expect_eq(inp, "y.md", result.closest_note)


def test_closest_note_none_when_only_entity_and_summary_pages():
    hits = [
        make_hit("e0", "_Grimble.md", text="entity", kind="entity"),
        make_hit("f0", "folder/folder.md", text="summary", kind="folder_summary"),
        make_hit("c0", "x.md.md", text="companion", kind="companion", source_file=None),
    ]
    result = _closest(hits, {"entity": 2.0, "summary": 1.0, "companion": 0.5})
    inp = {"kinds": ["entity", "folder_summary", "companion without source_file"]}
    expect_eq(inp, None, result.closest_note)
    expect_eq({**inp, "check": "passages still returned"}, 3, len(result.passages))


def test_closest_note_follows_reranked_order_with_ties_in_candidate_order():
    hits = [
        make_hit("n0", "first.md", text="first"),
        make_hit("n1", "second.md", text="second"),
    ]
    result = _closest(hits, {"first": 1.0, "second": 1.0})
    expect_eq({"tied notes": ["first.md", "second.md"]}, "first.md", result.closest_note)


def test_closest_note_from_expansion_candidate():
    hybrid = [make_hit("e0", "_Grimble.md", text="entity", kind="entity")]
    pool = [make_hit("n0", "sessions/s8.md", text="Grimble died in session 8.")]
    index = FakeIndex(hybrid, links={"_Grimble.md": ("sessions/s8.md",)}, pool=pool)
    result = sr().search(Q, index, FakeRanker({"entity": 3.0, "Grimble died in session 8.": 2.0}))
    inp = {"hybrid": ["_Grimble.md (entity)"], "expansion": ["sessions/s8.md (note)"]}
    expect_eq(inp, "sessions/s8.md", result.closest_note)

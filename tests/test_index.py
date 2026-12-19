"""Tests for archivist.index (docs/contracts/index.md, P-91 to P-94).

All embedding is done by deterministic fake profiles: no model files, no GPU.
The txtai tests use the real installed txtai with injected vectors (P-94).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

import pydantic
import pytest

import archivist.index as index_module
from archivist.errors import ArchivistError, IndexCompatibilityError
from archivist.generated import WARNING
from archivist.index import (
    FORMAT_VERSION,
    IndexDocument,
    IndexedChunk,
    IndexHit,
    chunk_document,
    open_index,
    published_index_marker,
    rebuild_index,
)
from archivist.types import Location

FIXTURES = Path(__file__).parent / "fixtures" / "index_vault"
_TOKEN = re.compile(r"\w+|[^\w\s]")


class WordProfile:
    """Word/punctuation tokenizer; hashed bag-of-words vectors with a bias term."""

    def __init__(self, profile_id="fake-words-v1", input_limit=64, prefix_headroom=16, dim=48):
        self.profile_id = profile_id
        self.input_limit = input_limit
        self.prefix_headroom = prefix_headroom
        self.dim = dim
        self.embedded: list[str] = []
        self.fail = False

    def count_tokens(self, prepared: str) -> int:
        return len(_TOKEN.findall(prepared))

    def embed(self, text):
        if self.fail:
            raise RuntimeError("embedding backend failed")
        self.embedded.extend(text)
        out = []
        for item in text:
            vector = [0.0] * self.dim
            vector[0] = 0.05
            for word in re.findall(r"\w+", item.lower()):
                digest = hashlib.sha256(word.encode()).digest()
                vector[1 + digest[0] % (self.dim - 1)] += 1.0
            out.append(vector)
        return out


class CharProfile(WordProfile):
    """One token per character: forces hard splits inside long words."""

    def count_tokens(self, prepared: str) -> int:
        return len(prepared)


class ConstantProfile(WordProfile):
    def embed(self, text):
        self.embedded.extend(text)
        return [[1.0] + [0.0] * (self.dim - 1) for _ in text]


def doc(file="notes/a.md", text="", **kw):
    return IndexDocument(file=file, kind=kw.pop("kind", "note"), text=text, **kw)


def chunks(text, file="notes/a.md", profile=None, **kw):
    return chunk_document(doc(file, text, **kw), profile or WordProfile())


# --- typed objects ----------------------------------------------------------------


def test_documents_are_strict_frozen_and_validated():
    with pytest.raises(pydantic.ValidationError):
        IndexDocument(file="a.md", kind="note", text="x", extra=1)
    with pytest.raises(pydantic.ValidationError):
        IndexDocument(file="../a.md", kind="note", text="x")
    with pytest.raises(pydantic.ValidationError):
        IndexDocument(file="a.md", kind="aliases", text="x")
    with pytest.raises(pydantic.ValidationError):
        IndexDocument(file="a.md", kind="note", text="x", folder_summary="two\nlines")
    with pytest.raises(pydantic.ValidationError):
        IndexDocument(file="a.md", kind="note", text="x", targets=["b.md"])  # list, strict
    d = IndexDocument(file="a.md", kind="note", text="x", targets=("c.md", "b.md", "c.md"))
    assert d.targets == ("b.md", "c.md")
    with pytest.raises(pydantic.ValidationError):
        d.text = "y"  # frozen
    assert issubclass(IndexCompatibilityError, ArchivistError)


# --- chunking: stripping and locations (P-91) -----------------------------------------


def test_frontmatter_and_warning_are_stripped():
    text = f"---\narchivist: companion\n---\n{WARNING}\n\n# report.pdf\n\nBody text.\n"
    result = chunks(text)
    assert [c.text for c in result] == ["# report.pdf\n\nBody text."]
    assert all("archivist:" not in c.prepared and "App-owned" not in c.prepared for c in result)


def test_unclosed_frontmatter_and_late_warning_are_kept():
    text = "---\ntitle: open\n\nNo closing line here.\n"
    assert chunks(text)[0].text == text.strip()
    later = f"Intro.\n{WARNING}\n"
    assert chunks(later)[0].text == later.strip()  # warning only stripped below frontmatter
    no_warning = "---\na: 1\n---\nBody.\n"
    assert [c.text for c in chunks(no_warning)] == ["Body."]


def test_markdown_headings_set_location_except_in_fences():
    text = (
        "Intro line.\n"
        "# Title\n"
        "Para one.\n"
        "```python\n"
        "# not a heading\n"
        "```\n"
        "## Sub ##\n"
        "Para two.\n"
        "#hashtag is not a heading\n"
        "    # indented code is not a heading\n"
        "~~~\n"
        "## inside tilde fence\n"
    )
    result = chunks(text, profile=WordProfile(input_limit=200, prefix_headroom=20))
    assert [c.location for c in result] == [
        Location(),
        Location(heading="Title"),
        Location(heading="Sub"),
    ]
    assert result[1].text == "# Title\nPara one.\n```python\n# not a heading\n```"
    assert result[2].text.endswith("## inside tilde fence")
    assert "#hashtag" in result[2].text


def test_page_markers_set_page_and_are_not_in_passages():
    text = "# report.pdf\n\n## Page 1\n\nFirst page.\n\n## Page 2\n\n## Page 3\n\nThird page.\n"
    result = chunks(text, marker_kind="page", kind="companion")
    assert [(c.location, c.text) for c in result] == [
        (Location(), "# report.pdf"),
        (Location(page=1), "First page."),
        (Location(page=3), "Third page."),
    ]
    assert all("## Page" not in c.text for c in result)


def test_headings_inside_page_documents_do_not_split_pages():
    text = "## Page 1\n\nIntro\n# Chapter\nMore text\n"
    result = chunks(text, marker_kind="page")
    assert [(c.location, c.text) for c in result] == [
        (Location(page=1), "Intro\n# Chapter\nMore text")
    ]


def test_timestamps_set_time_and_keep_the_speech():
    text = (
        "# talk.mp3\n\n[00:00:00] Hello there.\n[00:01:05] Second segment\ncontinues.\n"
        "[00:61:00] not a marker\n"
    )
    result = chunks(text, marker_kind="timestamp", kind="companion")
    assert [(c.location, c.text) for c in result] == [
        (Location(), "# talk.mp3"),
        (Location(timestamp="00:00:00"), "Hello there."),
        (Location(timestamp="00:01:05"), "Second segment\ncontinues.\n[00:61:00] not a marker"),
    ]


def test_empty_and_whitespace_documents_have_no_chunks():
    assert chunks("") == ()
    assert chunks("---\na: 1\n---\n   \n\n") == ()
    assert chunks("## Page 1\n\n## Page 2\n", marker_kind="page") == ()


def test_fixture_documents_chunk_as_expected():
    text = (FIXTURES / "campaign" / "session-03.md").read_text(encoding="utf-8")
    result = chunk_document(
        doc("campaign/session-03.md", text), WordProfile(input_limit=200, prefix_headroom=30)
    )
    assert [c.location for c in result] == [Location(heading="Session 3"), Location(heading="Tavern")]
    assert "# not a heading inside a fence" in result[1].text


# --- chunking: sizes, prefix, ids (P-92) -------------------------------------------------


def test_prefix_is_file_folder_summary_and_only_in_prepared():
    result = chunks("Body.", file="lore/places/inn.md", folder_summary="Places in town.")
    assert result[0].prepared == "lore/places/inn.md | lore/places | Places in town.\nBody."
    assert result[0].text == "Body."
    root = chunks("Body.", file="inn.md")
    assert root[0].prepared == "inn.md |  | \nBody."


def test_prefix_is_truncated_to_headroom():
    profile = WordProfile(input_limit=40, prefix_headroom=6)
    result = chunks("Body text.", file="a/b.md", folder_summary="one two three four five six", profile=profile)
    prefix = result[0].prepared[: -len(result[0].text)]
    assert prefix.endswith("\n")
    assert profile.count_tokens(prefix) <= 6
    assert "a/b.md | a | one two three four five six".startswith(prefix[:-1])
    zero = chunks("Body.", profile=WordProfile(input_limit=10, prefix_headroom=0))
    assert zero[0].prepared == "Body."


def _check_split(text, result, profile, limit):
    body_limit = profile.input_limit - profile.prefix_headroom
    position = 0
    for chunk in result:
        assert profile.count_tokens(chunk.text) <= body_limit, chunk.text
        assert profile.count_tokens(chunk.prepared) <= profile.input_limit, chunk.prepared
        assert chunk.text == chunk.text.strip() and chunk.text
        found = text.find(chunk.text, position)
        assert found >= 0, f"chunk not verbatim/in order: {chunk.text!r}"
        assert text[position:found].strip() == ""  # nothing skipped but whitespace
        position = found + len(chunk.text)
    assert text[position:].strip() == ""


def test_long_spans_split_at_whitespace_without_overlap_within_limits():
    profile = WordProfile(input_limit=30, prefix_headroom=10)
    words = " ".join(f"word{i}" for i in range(97))
    text = f"# Heading\n{words}.\n"
    result = chunks(text, profile=profile)
    assert len(result) > 4
    _check_split(text, result, profile, 20)
    assert all(c.location == Location(heading="Heading") for c in result)
    # maximal fit: each chunk except the last is full (the next word would not fit)
    for chunk in result[:-1]:
        assert profile.count_tokens(chunk.text) >= 19


def test_hard_split_inside_long_words_with_char_tokenizer():
    profile = CharProfile(input_limit=40, prefix_headroom=15)
    text = "x" * 60 + " tail"
    result = chunks(text, file="a.md", profile=profile)
    assert [c.text for c in result] == ["x" * 25, "x" * 25, "x" * 10 + " tail"]
    _check_split(text, result, profile, 25)


def test_prepared_input_limit_is_retested():
    class Overhead(WordProfile):
        def count_tokens(self, prepared):  # 2 special tokens per call
            return super().count_tokens(prepared) + 2

    profile = Overhead(input_limit=20, prefix_headroom=8)
    text = " ".join(f"w{i}" for i in range(50))
    result = chunks(text, profile=profile)
    _check_split(text, result, profile, 12)


def test_chunk_ids_are_stable_sha256_of_file_and_ordinal():
    profile = WordProfile(input_limit=12, prefix_headroom=6)
    text = "# A\none two three four five six seven eight\n# B\nnine ten"
    first = chunks(text, file="x/y.md", profile=profile)
    again = chunks(text, file="x/y.md", profile=profile)
    assert first == again
    assert [c.id for c in first] == [
        hashlib.sha256(f"x/y.md\0{i}".encode()).hexdigest() for i in range(len(first))
    ]
    assert len({c.id for c in first}) == len(first)


def test_profile_without_body_room_is_rejected():
    with pytest.raises(ValueError):
        chunks("x", profile=WordProfile(input_limit=8, prefix_headroom=8))
    with pytest.raises(ValueError):
        chunks("x", profile=WordProfile(profile_id=""))


# --- txtai-backed index -------------------------------------------------------------


@pytest.fixture
def profile():
    return WordProfile(input_limit=48, prefix_headroom=16)


@pytest.fixture
def data_dir(tmp_path):
    return tmp_path / "app-data" / "index"


def _docs():
    return [
        doc("campaign/session-03.md", "# Session 3\nThe party met Grimble.\n## Tavern\nGrimble offered the Zorblax quest.",
            targets=("campaign/grimble.md", "campaign/missing.md")),
        doc("campaign/grimble.md", "# Grimble\nGrimble is the innkeeper of the Rusty Flagon.", kind="entity"),
        doc("lore/harbour.md", "## Page 1\n\nThe harbour tax rose to nine silver.\n", kind="companion",
            marker_kind="page", source_file="lore/harbour.pdf", targets=("campaign/session-03.md",)),
    ]


def test_open_empty_writes_nothing_and_returns_no_hits(data_dir, profile):
    index = open_index(data_dir, profile)
    assert index.hybrid("anything", limit=5) == ()
    assert index.neighbors(["a.md"]) == ()
    assert index.chunks_for(["a.md"]) == ()
    index.update([], [])
    index.close()
    assert not data_dir.exists()


def test_hybrid_finds_keyword_and_returns_typed_hits(data_dir, profile):
    with open_index(data_dir, profile) as index:
        index.update(_docs(), [])
        hits = index.hybrid("Who offered the Zorblax quest?", limit=3)
        assert hits and all(isinstance(h, IndexHit) for h in hits)
        top = hits[0]
        assert top.chunk.file == "campaign/session-03.md"
        assert top.chunk.location == Location(heading="Tavern")
        assert top.chunk.text == "## Tavern\nGrimble offered the Zorblax quest."
        assert top.document == _docs()[0]
        scores = [h.score for h in hits]
        assert scores == sorted(scores, reverse=True)
        assert len(hits) <= 3
        assert index.hybrid("Zorblax", limit=0) == ()
        assert index.hybrid("   ", limit=3) == ()
        with pytest.raises(ValueError):
            index.hybrid("Zorblax", limit=-1)


def test_hybrid_ties_are_ordered_by_chunk_id(data_dir):
    profile = ConstantProfile(input_limit=48, prefix_headroom=16)
    docs = [doc(name, "zorblax lives here") for name in ("b.md", "a.md", "c.md")]
    with open_index(data_dir, profile) as index:
        index.update(docs, [])
        hits = index.hybrid("zorblax", limit=3)
        assert len({h.score for h in hits}) == 1
        ids = [h.chunk.id for h in hits]
        assert ids == sorted(ids)
        assert index.hybrid("zorblax", limit=1)[0].chunk.id == min(ids)


def test_long_question_is_cut_to_profile_limit(data_dir, profile):
    with open_index(data_dir, profile) as index:
        index.update(_docs(), [])
        question = "Zorblax " + "filler " * 200
        index.hybrid(question, limit=2)
        assert all(profile.count_tokens(t) <= profile.input_limit for t in profile.embedded)


def test_query_budget_counts_the_final_trimmed_text(data_dir):
    class NonmonotonicProfile(CharProfile):
        def count_query_tokens(self, question):
            return 5 if question == "abc" else len(question)

        def embed_query(self, question):
            assert self.count_query_tokens(question) <= self.input_limit
            self.embedded.append(question)
            return [1.0] * self.dim

    profile = NonmonotonicProfile(input_limit=4, prefix_headroom=0)
    with open_index(data_dir, profile) as index:
        index.update([doc("a.md", "note")], [])
        assert index.hybrid("abc defg", limit=1)
    assert profile.embedded == ["note", "ab"]


def test_optional_query_profile_is_used_only_for_queries(data_dir):
    class AsymmetricProfile(CharProfile):
        def __init__(self):
            super().__init__(input_limit=24, prefix_headroom=0)
            self.queries = []

        def count_query_tokens(self, question):
            return self.count_tokens("query: " + question)

        def embed_query(self, question):
            self.queries.append(question)
            return [1.0] * self.dim

    profile = AsymmetricProfile()
    question = "Where is the harbour?"
    query_limit = profile.input_limit - len("query: ")
    for reopening in (False, True):
        with open_index(data_dir, profile) as index:
            if not reopening:
                index.update([doc("a.md", "Harbour note.")], [])
            assert index.hybrid(question, limit=1)
    assert profile.embedded == ["Harbour note."]
    assert profile.queries == [question[:query_limit].rstrip()] * 2


def test_neighbors_use_explicit_links_either_direction(data_dir, profile):
    with open_index(data_dir, profile) as index:
        index.update(_docs(), [])
        assert index.neighbors(["campaign/session-03.md"]) == ("campaign/grimble.md", "lore/harbour.md")
        assert index.neighbors(["campaign/grimble.md"]) == ("campaign/session-03.md",)
        assert index.neighbors(["nope.md"]) == ()
        # edge to an absent endpoint appears once that file is added
        index.update([doc("campaign/missing.md", "Now present.")], [])
        assert "campaign/missing.md" in index.neighbors(["campaign/session-03.md"])
        # deleting a document removes its outgoing edges
        index.update([], ["lore/harbour.md"])
        assert index.neighbors(["campaign/session-03.md"]) == ("campaign/grimble.md", "campaign/missing.md")
        # an update replaces the outgoing links of the file
        index.update([doc("campaign/session-03.md", "No links now.")], [])
        assert index.neighbors(["campaign/session-03.md"]) == ()
        assert index.neighbors(["campaign/grimble.md"]) == ()


def test_chunks_for_orders_by_file_then_ordinal_with_zero_score(data_dir):
    profile = WordProfile(input_limit=14, prefix_headroom=8)
    with open_index(data_dir, profile) as index:
        index.update(_docs(), [])
        hits = index.chunks_for(["lore/harbour.md", "campaign/session-03.md", "nope.md", "lore/harbour.md"])
        assert all(h.score == 0.0 for h in hits)
        keys = [(h.chunk.file, h.chunk.id) for h in hits]
        expected = [
            (c.file, c.id)
            for d in sorted(_docs()[::2], key=lambda d: d.file)
            for c in chunk_document(d, profile)
        ]
        assert keys == expected
        assert hits[-1].document.source_file == "lore/harbour.pdf"


def test_update_replaces_and_deletes_file_data(data_dir, profile):
    with open_index(data_dir, profile) as index:
        index.update(_docs(), [])
        index.update([doc("campaign/session-03.md", "Now about quokkas only.")], ["campaign/grimble.md"])
        assert not any("Zorblax" in h.chunk.text for h in index.hybrid("Zorblax", limit=10))
        assert index.hybrid("quokkas", limit=1)[0].chunk.text == "Now about quokkas only."
        assert index.chunks_for(["campaign/grimble.md"]) == ()
        index.update([], ["campaign/session-03.md", "lore/harbour.md", "never-indexed.md"])
        assert index.hybrid("quokkas", limit=5) == ()
        index.update([doc("x.md", "quokkas again")], [])
        assert [h.chunk.file for h in index.hybrid("quokkas", limit=5)] == ["x.md"]


def test_update_input_rules(data_dir, profile):
    with open_index(data_dir, profile) as index:
        with pytest.raises(ValueError):
            index.update([doc("a.md", "x")], ["a.md"])
        with pytest.raises(ValueError):
            index.update([doc("a.md", "x"), doc("a.md", "y")], [])
        with pytest.raises(TypeError):
            index.update(["a.md"], [])
        with pytest.raises(ValueError):
            index.update([], ["../escape.md"])


def test_update_order_does_not_matter(tmp_path, profile):
    results = []
    for name, docs in (("one", _docs()), ("two", _docs()[::-1])):
        with open_index(tmp_path / name, WordProfile(input_limit=48, prefix_headroom=16)) as index:
            index.update(docs, [])
            results.append([(h.chunk.id, round(h.score, 6)) for h in index.hybrid("Grimble innkeeper", limit=5)])
    assert results[0] == results[1]


def test_unchanged_documents_are_not_re_embedded(data_dir, profile):
    with open_index(data_dir, profile) as index:
        index.update(_docs(), [])
        before = sorted(os.listdir(data_dir))
        profile.embedded.clear()
        index.update(_docs(), [])
        assert profile.embedded == []
        assert sorted(os.listdir(data_dir)) == before


def test_state_persists_across_reopen(data_dir, profile):
    with open_index(data_dir, profile) as index:
        index.update(_docs(), [])
        expected = index.hybrid("Grimble innkeeper", limit=4)
    with open_index(data_dir, WordProfile(input_limit=48, prefix_headroom=16)) as index:
        assert index.hybrid("Grimble innkeeper", limit=4) == expected
        assert index.neighbors(["campaign/grimble.md"]) == ("campaign/session-03.md",)
        index.update([doc("new.md", "A Grimble cousin.")], [])
    with open_index(data_dir, profile) as index:
        assert "new.md" in {h.chunk.file for h in index.hybrid("Grimble cousin", limit=10)}
    record = json.loads((data_dir / "index.json").read_text())
    assert record["version"] == FORMAT_VERSION and record["embedding_profile"] == "fake-words-v1"
    gens = [p.name for p in data_dir.iterdir() if p.name.startswith("gen-")]
    assert gens == [record["generation"]]  # superseded generations are removed


def test_incompatible_state_raises_typed_error(data_dir, profile):
    with open_index(data_dir, profile) as index:
        index.update(_docs(), [])
    with pytest.raises(IndexCompatibilityError):
        open_index(data_dir, WordProfile(profile_id="other-model", input_limit=48, prefix_headroom=16))
    pointer = data_dir / "index.json"
    record = json.loads(pointer.read_text())
    pointer.write_text(json.dumps({**record, "version": FORMAT_VERSION + 1}))
    with pytest.raises(IndexCompatibilityError):
        open_index(data_dir, profile)
    pointer.write_text("{not json")
    with pytest.raises(IndexCompatibilityError):
        open_index(data_dir, profile)
    pointer.write_text(json.dumps(record))
    (data_dir / record["generation"] / "graph").write_bytes(b"\x00garbage")
    with pytest.raises(IndexCompatibilityError):
        open_index(data_dir, profile)


def test_corrupt_graph_never_enters_txtai_legacy_loader(data_dir, profile, monkeypatch):
    with open_index(data_dir, profile) as index:
        index.update(_docs(), [])
        graph_class = type(index._graph)
    record = json.loads((data_dir / "index.json").read_text())
    (data_dir / record["generation"] / "graph").write_bytes(b"\x00garbage")

    legacy_paths = []

    def legacy_load(_graph, path):
        legacy_paths.append(path)
        raise AssertionError("must not call legacy TAR loading")

    monkeypatch.setattr(graph_class, "loadtar", legacy_load)
    with pytest.raises(IndexCompatibilityError):
        open_index(data_dir, profile)
    assert legacy_paths == []


@pytest.mark.parametrize("field,value", [
    ("path", "not-an-index-model"),
    ("backend", "not-an-index-backend"),
    ("scoring", {"method": "bm25", "terms": {"wal": True}, "normalize": True}),
    ("format", "pickle"),
])
def test_unexpected_embedding_config_is_rejected_before_txtai_setup(
    data_dir, profile, monkeypatch, field, value
):
    with open_index(data_dir, profile) as index:
        index.update(_docs(), [])
    record = json.loads((data_dir / "index.json").read_text())
    path = data_dir / record["generation"] / "embeddings" / "config.json"
    config = json.loads(path.read_text())
    path.write_text(json.dumps({**config, field: value}))

    def unexpected_setup(*_args, **_kwargs):
        pytest.fail("rejected configuration reached txtai setup")

    monkeypatch.setattr(index_module, "_new_embeddings", unexpected_setup)
    with pytest.raises(IndexCompatibilityError, match="txtai embedding"):
        open_index(data_dir, profile)


def test_missing_term_database_does_not_get_recreated_on_open(data_dir, profile):
    with open_index(data_dir, profile) as index:
        index.update(_docs(), [])
    record = json.loads((data_dir / "index.json").read_text())
    terms = data_dir / record["generation"] / "embeddings" / "scoring.terms"
    terms.rename(terms.with_name("missing-terms-fixture"))
    with pytest.raises(IndexCompatibilityError):
        open_index(data_dir, profile)
    assert not terms.exists()


@pytest.mark.parametrize("field,new_value", [("input_limit", 56), ("prefix_headroom", 17)])
def test_profile_token_budget_must_match_published_metadata(data_dir, profile, field, new_value):
    with open_index(data_dir, profile) as index:
        index.update(_docs(), [])
        record = json.loads((data_dir / "index.json").read_text())
        assert record[field] == getattr(profile, field)
        setattr(profile, field, new_value)
        with pytest.raises(IndexCompatibilityError, match=field):
            open_index(data_dir, profile)
        with pytest.raises(ArchivistError, match="profile changed"):
            index.update(_docs(), [])


@pytest.mark.parametrize("existing", [False, True])
def test_stale_update_cannot_publish_over_another_handle(data_dir, profile, existing):
    base = doc("base.md", "Base archive.")
    if existing:
        with open_index(data_dir, profile) as index:
            index.update([base], [])

    with open_index(data_dir, profile) as stale, open_index(data_dir, profile) as writer:
        writer.update([doc("fresh.md", "New archive.")], ["base.md"])
        pointer = (data_dir / "index.json").read_bytes()
        with pytest.raises(ArchivistError, match="reopen before updating"):
            stale.update([doc("lost.md", "Stale change.")], [])
        assert (data_dir / "index.json").read_bytes() == pointer
        if existing:
            # The superseded generation can be removed without breaking an
            # already-open reader's keyword or dense results.
            assert [h.chunk.file for h in stale.hybrid("Base archive", limit=1)] == ["base.md"]
    with open_index(data_dir, profile) as reader:
        assert {h.chunk.file for h in reader.chunks_for(["base.md", "fresh.md", "lost.md"])} == {"fresh.md"}


@pytest.mark.parametrize("existing_target", [False, True])
def test_index_lock_never_follows_a_symlink(data_dir, profile, tmp_path, existing_target):
    outside = tmp_path / "outside"
    if existing_target:
        outside.write_bytes(b"not an Index lock")
    with open_index(data_dir, profile) as opened:
        data_dir.mkdir(parents=True)
        lock = data_dir / "index.lock"
        try:
            lock.symlink_to(outside)
        except (NotImplementedError, OSError) as exc:
            pytest.skip(f"cannot create a symlink on this platform: {exc}")
        with pytest.raises(ArchivistError, match="lock.*symlink"):
            open_index(data_dir, profile)
        with pytest.raises(ArchivistError, match="lock.*symlink"):
            opened.update(_docs(), [])
        with pytest.raises(ArchivistError, match="lock.*symlink"):
            rebuild_index(data_dir, profile, _docs(), expected_marker=None)
        assert lock.is_symlink()
        assert published_index_marker(data_dir) is None
    if existing_target:
        assert outside.read_bytes() == b"not an Index lock"
    else:
        assert not outside.exists()


def test_writer_lock_is_held_while_staging(data_dir, profile):
    fcntl = pytest.importorskip("fcntl")
    entered = threading.Event()
    release = threading.Event()

    class BlockingProfile(WordProfile):
        def embed(self, text):
            entered.set()
            assert release.wait(timeout=20), "test did not release blocked embedding"
            return super().embed(text)

    profile = BlockingProfile(input_limit=profile.input_limit, prefix_headroom=profile.prefix_headroom)
    with open_index(data_dir, profile) as writer, ThreadPoolExecutor(max_workers=1) as pool:
        work = pool.submit(writer.update, [doc("fresh.md", "Staged.")], [])
        try:
            assert entered.wait(timeout=20), "writer did not start embedding"
            with (data_dir / "index.lock").open("rb") as contender:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            release.set()
        work.result(timeout=20)


def test_marker_and_rebuild_keep_incompatible_state_until_success(data_dir, profile):
    new_profile = WordProfile(profile_id="replacement", input_limit=48, prefix_headroom=16)
    replacement = [doc("new.md", "Replacement text.")]
    assert published_index_marker(data_dir) is None
    with open_index(data_dir, profile) as index:
        index.update([doc("old.md", "Original text.")], [])
        previous = published_index_marker(data_dir)
        lock_inode = (data_dir / "index.lock").stat().st_ino
        files = _tree(data_dir)
        with pytest.raises(IndexCompatibilityError):
            open_index(data_dir, new_profile)
        new_profile.fail = True
        with pytest.raises(RuntimeError, match="embedding backend failed"):
            rebuild_index(data_dir, new_profile, replacement, expected_marker=previous)
        assert _tree(data_dir) == files
        assert published_index_marker(data_dir) == previous

        new_profile.fail = False
        rebuild_index(data_dir, new_profile, replacement, expected_marker=previous)
        assert published_index_marker(data_dir) != previous
        assert (data_dir / "index.lock").stat().st_ino == lock_inode
        assert index.hybrid("Original", limit=1)[0].chunk.file == "old.md"
    with open_index(data_dir, new_profile) as rebuilt:
        assert not rebuilt.chunks_for(["old.md"])
        assert rebuilt.hybrid("Replacement", limit=1)[0].chunk.file == "new.md"
    with pytest.raises(ArchivistError, match="retry the rebuild"):
        rebuild_index(data_dir, profile, _docs(), expected_marker=previous)


def test_rebuild_can_replace_a_malformed_pointer_with_an_empty_index(data_dir, profile):
    data_dir.mkdir(parents=True)
    pointer = data_dir / "index.json"
    pointer.write_bytes(b"\xff malformed")
    marker = published_index_marker(data_dir)
    assert marker == hashlib.sha256(pointer.read_bytes()).hexdigest()
    with pytest.raises(IndexCompatibilityError):
        open_index(data_dir, profile)
    rebuild_index(data_dir, profile, [], expected_marker=marker)
    assert published_index_marker(data_dir) != marker
    with open_index(data_dir, profile) as index:
        assert index.hybrid("nothing", limit=1) == ()


def test_failed_update_keeps_published_and_open_state(data_dir, profile):
    with open_index(data_dir, profile) as index:
        index.update(_docs(), [])
        expected = index.hybrid("Grimble", limit=5)
        pointer = (data_dir / "index.json").read_bytes()
        entries = _tree(data_dir)
        profile.fail = True
        with pytest.raises(RuntimeError, match="embedding backend failed"):
            index.update([doc("campaign/grimble.md", "Grimble moved away.")], ["lore/harbour.md"])
        assert (data_dir / "index.json").read_bytes() == pointer
        assert _tree(data_dir) == entries
        assert index.chunks_for(["lore/harbour.md"]) != ()
        profile.fail = False
        assert index.hybrid("Grimble", limit=5) == expected
    with open_index(data_dir, profile) as index:
        assert index.hybrid("Grimble", limit=5) == expected


def test_update_does_not_change_process_temp_settings(data_dir, profile):
    def temp_settings():
        with closing(sqlite3.connect(":memory:")) as conn:
            return tempfile.tempdir, conn.execute("PRAGMA temp_store_directory").fetchone()

    expected = temp_settings()

    class InspectingProfile(WordProfile):
        def embed(self, text):
            assert temp_settings() == expected
            return super().embed(text)

    profile = InspectingProfile(input_limit=profile.input_limit, prefix_headroom=profile.prefix_headroom)
    with open_index(data_dir, profile) as index:
        index.update(_docs(), [])
        assert index.hybrid("Grimble", limit=1)
    assert temp_settings() == expected


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="needs Linux fd paths")
def test_fsync_generation_and_pointer_before_publication(data_dir, profile, monkeypatch):
    fsync = os.fsync
    replace = os.replace
    events = []

    def record_fsync(fd):
        events.append(("fsync", Path(os.readlink(f"/proc/self/fd/{fd}"))))
        return fsync(fd)

    def record_replace(src, dst):
        if Path(dst) == data_dir / "index.json":
            stage = data_dir / json.loads(Path(src).read_text())["generation"]
            expected = {p for p in stage.rglob("*")} | {stage, Path(src)}
            synced = {path for event, path in events if event == "fsync"}
            assert expected <= synced, f"unflushed before publish: {expected - synced}"
            events.append(("publish", Path(dst)))
        return replace(src, dst)

    monkeypatch.setattr(os, "fsync", record_fsync)
    monkeypatch.setattr(os, "replace", record_replace)
    with open_index(data_dir, profile) as index:
        index.update(_docs(), [])
    published = events.index(("publish", data_dir / "index.json"))
    assert ("fsync", data_dir) in events[published + 1:]


@pytest.mark.parametrize("directory_sync", [1, 2])
def test_directory_fsync_failure_does_not_delete_a_reachable_generation(
    data_dir, profile, monkeypatch, directory_sync
):
    pointer = data_dir / "index.json"
    syncs = 0
    sync_dir = index_module._fsync_dir

    def fail_dir_sync(path):
        nonlocal syncs
        if path == data_dir:
            syncs += 1
            if syncs == directory_sync:
                raise OSError("injected directory sync failure")
        return sync_dir(path)

    with open_index(data_dir, profile) as index:
        index.update([doc("old.md", "Old.")], [])
        previous = json.loads(pointer.read_text())["generation"]
        monkeypatch.setattr(index_module, "_fsync_dir", fail_dir_sync)
        with pytest.raises(OSError, match="injected directory sync failure"):
            index.update([doc("new.md", "New.")], [])
        expected = {"old.md"} if directory_sync == 1 else {"old.md", "new.md"}
        assert {hit.chunk.file for hit in index.chunks_for(sorted(expected))} == expected
    current = json.loads(pointer.read_text())["generation"]
    assert {p.name for p in data_dir.glob("gen-*")} == {previous, current}
    with open_index(data_dir, profile) as index:
        assert {hit.chunk.file for hit in index.chunks_for(["old.md", "new.md"])} == expected


def test_many_updates_compact_and_stay_correct(data_dir, profile):
    with open_index(data_dir, profile) as index:
        for round_ in range(6):
            index.update([doc(f"n{i}.md", f"round{round_} note{i} marker") for i in range(3)], [])
        hits = index.hybrid("round5 marker", limit=10)
        assert {h.chunk.file for h in hits} == {"n0.md", "n1.md", "n2.md"}
        assert all("round5" in h.chunk.text for h in hits)
        assert index.hybrid("round2", limit=10) == () or all(
            "round2" not in h.chunk.text for h in index.hybrid("round2", limit=10)
        )


def test_closed_index_rejects_calls(data_dir, profile):
    index = open_index(data_dir, profile)
    index.close()
    index.close()
    with pytest.raises(ValueError):
        index.hybrid("x", limit=1)
    with pytest.raises(ValueError):
        index.update([], [])


# --- file safety (D22, P-94) -----------------------------------------------------------

_WATCH = {"active": False, "events": []}


def _audit(event, args):
    if not _WATCH["active"]:
        return
    if event == "open":
        path, mode, flags = args
        writing = (isinstance(mode, str) and any(m in mode for m in "wax+")) or (
            isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)
        )
        if writing and isinstance(path, (str, bytes, os.PathLike)):
            _WATCH["events"].append((event, os.fsdecode(path)))
    elif event in {"os.remove", "os.rmdir"} and args[-1] not in (None, -1):
        return  # relative to a dir_fd opened by shutil.rmtree, whose root is checked
    elif event in {"os.mkdir", "os.remove", "os.rmdir", "os.unlink", "shutil.rmtree",
                   "shutil.copytree", "tempfile.mkstemp", "tempfile.mkdtemp"}:
        _WATCH["events"].append((event, os.fsdecode(args[0])))
    elif event in {"os.rename", "os.replace"}:
        _WATCH["events"].append((event, os.fsdecode(args[0])))
        _WATCH["events"].append((event, os.fsdecode(args[1])))
    elif event == "sqlite3.connect":
        db = os.fsdecode(args[0])
        if db.startswith("file:"):
            db = url2pathname(urlsplit(db).path)
        _WATCH["events"].append((event, db))


sys.addaudithook(_audit)


def _tree(root):
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


def test_index_writes_only_under_data_dir_and_never_the_vault(tmp_path):
    vault_before = _tree(FIXTURES)
    data_dir = tmp_path / "app-data"
    profile = WordProfile(input_limit=48, prefix_headroom=16)
    kinds = {
        "session-03.md": ("note", "markdown"),
        "grimble.md": ("entity", "markdown"),
        "report.pdf.md": ("companion", "page"),
        "recording.mp3.md": ("companion", "timestamp"),
    }
    docs = []
    for name, (kind, marker) in kinds.items():
        text = (FIXTURES / "campaign" / name).read_text(encoding="utf-8")
        docs.append(IndexDocument(file=f"campaign/{name}", kind=kind, text=text, marker_kind=marker,
                                  targets=("campaign/grimble.md",) if name == "session-03.md" else ()))
    _WATCH["events"].clear()
    _WATCH["active"] = True
    try:
        index = open_index(data_dir, profile)
        index.update(docs, [])
        hits = index.hybrid("harbour tax", limit=2)
        index.update([], ["campaign/grimble.md"])
        index.close()
        index = open_index(data_dir, profile)
        index.hybrid("innkeeper missing", limit=2)
        index.close()
    finally:
        _WATCH["active"] = False
    assert hits[0].chunk.location == Location(page=1)
    root = str(data_dir.resolve())
    outside = [
        (event, path) for event, path in _WATCH["events"]
        if path not in ("", ":memory:", os.devnull) and not (str(Path(path).resolve()) + os.sep).startswith(root + os.sep)
    ]
    assert outside == [], outside
    assert _WATCH["events"], "audit hook saw no writes at all"
    assert _tree(FIXTURES) == vault_before


def test_fixture_companions_chunk_by_page_and_time():
    profile = WordProfile(input_limit=48, prefix_headroom=16)
    pdf = chunk_document(IndexDocument(
        file="campaign/report.pdf.md", kind="companion", marker_kind="page",
        text=(FIXTURES / "campaign" / "report.pdf.md").read_text(encoding="utf-8")), profile)
    assert [(c.location, c.text) for c in pdf] == [
        (Location(), "# report.pdf"),
        (Location(page=1), "The harbour tax rose to nine silver."),
        (Location(page=2), "Smugglers avoid the harbour at night."),
    ]
    audio = chunk_document(IndexDocument(
        file="campaign/recording.mp3.md", kind="companion", marker_kind="timestamp",
        text=(FIXTURES / "campaign" / "recording.mp3.md").read_text(encoding="utf-8")), profile)
    assert [(c.location, c.text) for c in audio][1:] == [
        (Location(timestamp="00:00:00"), "Welcome back to the campaign."),
        (Location(timestamp="00:01:05"), "Grimble the innkeeper is missing."),
    ]
    assert all(isinstance(c, IndexedChunk) for c in pdf + audio)


_REDIRECTED_RUN = r"""
import hashlib, os, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from archivist.errors import ArchivistError
from archivist.index import IndexDocument, initialize_index_runtime, open_index

def import_ort():
    import onnxruntime
    return onnxruntime.__name__

concurrent_imports = []
def audit(event, args):
    if event == 'import' and args[0] == 'txtai.embeddings' and not concurrent_imports:
        with ThreadPoolExecutor(max_workers=1) as pool:
            concurrent_imports.append(pool.submit(import_ort).result(timeout=30))

sys.addaudithook(audit)

class Profile:
    profile_id, input_limit, prefix_headroom = "fake-redirect", 48, 16
    def count_tokens(self, prepared):
        return len(re.findall(r"\w+|[^\w\s]", prepared))
    def embed(self, text):
        out = []
        for item in text:
            v = [0.05] + [0.0] * 31
            for w in re.findall(r"\w+", item.lower()):
                v[1 + hashlib.sha256(w.encode()).digest()[0] % 31] += 1.0
            out.append(v)
        return out

with open_index(Path(sys.argv[1]), Profile()) as index:
    index.update([IndexDocument(file="a.md", kind="note", text="# A\nGrimble the innkeeper.",
                                targets=("b.md",)),
                  IndexDocument(file="b.md", kind="note", text="Zorblax quest.")], [])
    assert index.hybrid("Grimble", limit=2)
    index.update([], ["b.md"])
with open_index(Path(sys.argv[1]), Profile()) as index:
    assert index.hybrid("innkeeper", limit=2)
assert concurrent_imports == ["onnxruntime"], concurrent_imports
cache = Path(sys.argv[1]) / "tmp" / "torchinductor"
initialize_index_runtime(cache)
try:
    initialize_index_runtime(cache.with_name("other"))
except ArchivistError:
    pass
else:
    raise AssertionError("startup cache must not change after initialization")
assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(cache)
print("ok")
"""


def test_import_update_hybrid_write_nothing_outside_data_dir(tmp_path):
    """Fresh process with HOME/XDG/TMPDIR redirected: only data_dir gains files.

    Regression: onnxruntime (imported via txtai) wrote telemetry under
    XDG_CACHE_HOME and a `.ses` file into TMPDIR.
    """
    import subprocess

    redirected = {
        "HOME": tmp_path / "home",
        "XDG_CACHE_HOME": tmp_path / "xdg_cache",
        "XDG_CONFIG_HOME": tmp_path / "xdg_config",
        "XDG_DATA_HOME": tmp_path / "xdg_data",
        "TMPDIR": tmp_path / "tmp",
    }
    for folder in redirected.values():
        folder.mkdir()
    data_dir = tmp_path / "app-data"
    env = {k: v for k, v in os.environ.items() if k != "TORCHINDUCTOR_CACHE_DIR"}
    env.update({k: str(v) for k, v in redirected.items()})
    env.update(HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", ORT_DISABLE_TELEMETRY="0")
    repo = Path(__file__).resolve().parent.parent
    result = subprocess.run(
        [sys.executable, "-c", _REDIRECTED_RUN, str(data_dir)],
        cwd=tmp_path, env={**env, "PYTHONPATH": str(repo)},
        capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0 and "ok" in result.stdout, result.stderr[-3000:]
    leaked = sorted(
        str(p.relative_to(tmp_path))
        for folder in redirected.values()
        for p in folder.rglob("*")
    )
    assert leaked == [], f"written outside data_dir: {leaked}"
    outside = sorted(
        p.name for p in tmp_path.iterdir() if p.name not in {*(v.name for v in redirected.values()), "app-data"}
    )
    assert outside == [], f"unexpected files next to data_dir: {outside}"
    assert (data_dir / "index.json").is_file()

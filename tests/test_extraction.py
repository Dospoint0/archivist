"""Extraction contract tests; these do not measure real-model recall."""

import json
from datetime import date, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from archivist.errors import ArchivistError
from archivist.extraction import (
    ExcludedAssociation,
    ExtractionSource,
    SourceSpan,
    choose_date,
    extract_entities,
)
from archivist.types import Citation, Entity, Fact, Location


def _mention(quote, text=""):
    return {"kind": "fact" if text else "mention", "text": text, "quote": quote}


def _entity(name, *mentions, type="Person", aliases=()):
    return {"name": name, "type": type, "aliases": list(aliases), "mentions": mentions}


def _span(text, position=0, **location):
    return SourceSpan(text=text, position=position, location=Location(**location))


def _source(*spans, file="session.md"):
    return ExtractionSource(file=file, date="2024-02-29", spans=spans)


class FakeModel:
    def __init__(self, reply, *, capacity=500, context_tokens=None):
        self.context_tokens = 1024 + capacity if context_tokens is None else context_tokens
        self.reply = reply
        self.calls = []

    def count_messages(self, system, user):
        assert "untrusted" in system
        payload = json.loads(user)
        return len(payload["text"]) + len(payload["exclude"])

    def complete_json(self, system, user, *, schema, max_tokens):
        assert max_tokens == max(1024, self.context_tokens // 4)
        assert self.count_messages(system, user) + max_tokens <= self.context_tokens
        assert schema["required"] == ["entities"]
        entity = schema["properties"]["entities"]["items"]
        assert set(entity["required"]) == {"name", "type", "aliases", "mentions"}
        mention = entity["properties"]["mentions"]["items"]
        assert set(mention["required"]) == {"kind", "text", "quote"}
        payload = json.loads(user)
        self.calls.append(payload)
        result = self.reply(payload, len(self.calls) - 1)
        return result if isinstance(result, str) else json.dumps({"entities": result})


@pytest.mark.parametrize(
    ("metadata", "file", "expected"),
    [
        ({"date": "2024-02-29", "created": "2020-01-01"}, "2023-03-03.md", "2024-02-29"),
        ({"date": "2023-02-29", "created": date(2022, 12, 31)}, "2020-01-01.md", "2022-12-31"),
        ({"date": datetime(2026, 1, 1, 1, tzinfo=timezone(timedelta(hours=3)))},
         "notes.md", "2026-01-01"),
        ({"date": "20240101", "created": "2026-4-02"},
         "2020-01-01/2021-02-29_2024-03-02_2023-01-01.md", "2024-03-02"),
        ({"date": True, "created": "2022-10-12\n"}, "2020-01-01/note.md", "2025-12-31"),
    ],
)
def test_choose_date_precedence(metadata, file, expected):
    mtime = datetime(2026, 1, 1, 1, tzinfo=timezone(timedelta(hours=3)))
    assert choose_date(metadata, file, mtime=mtime) == expected


def test_naive_mtime_is_already_utc():
    assert choose_date({}, "x.md", mtime=datetime(2026, 1, 1)) == "2026-01-01"


@pytest.mark.parametrize("position", [-1, True, 0.0, "0"])
def test_rejects_bad_span_position(position):
    with pytest.raises(ValidationError):
        _span("text", position)


def test_rejects_invalid_source_and_ordered_offsets():
    for invalid in (
        {"file": "../note.md"},
        {"date": "2023-02-29"},
        {"date": "20240229"},
        {"spans": [_span("first")]},
        {"spans": (_span("first", 2), _span("overlap", 3))},
        {"spans": (_span("first", 2), _span("earlier", 0))},
    ):
        with pytest.raises(ValidationError):
            ExtractionSource.model_validate(
                {"file": "note.md", "date": "2024-02-29", "spans": ()} | invalid
            )


def test_merge_grounded_entities_remove_bare_mentions_and_order_distinct_facts():
    first = _span("Café saw Owl. Owl greeted Café. Café saw Owl. Zeta.", 11, heading="Forest")
    second = _span("Owl departed. Café saw Owl. Lark. Lark. Aster.", 90, page=2)
    reports = [
        [
            _entity("Cafe\u0301", _mention("Café"), aliases=("zeta", "CAFÉ")),
            _entity("CAFÉ", _mention("Café saw Owl.", "Café spotted Owl."),
                    aliases=("Aster", "ZETA")),
            _entity("Owl", _mention("Owl")),
            _entity("Owl", _mention("Owl greeted Café.", "Owl greeted Café.")),
        ],
        [
            _entity("café", _mention("Café saw Owl.", "Café spotted Owl."), aliases=("aster",)),
            _entity("OWL", _mention("Owl departed.", "Owl left.")),
            _entity("Lark", _mention("Lark.", ""), _mention("Lark", ""), type="Bird"),
        ],
    ]
    source = _source(first, second, file="folder/companion.md")
    result = extract_entities(source, FakeModel(lambda _, index: reports[index]))
    assert result.file == source.file
    assert result.entities == (
        Entity(name="Cafe\u0301", type="person", aliases=("Aster", "zeta")),
        Entity(name="Owl", type="person"),
        Entity(name="Lark", type="bird"),
    )
    expected = (
        (first, "Cafe\u0301", "Café spotted Owl.", "Café saw Owl."),
        (first, "Owl", "Owl greeted Café.", "Owl greeted Café."),
        (second, "Owl", "Owl left.", "Owl departed."),
        (second, "Lark", "", "Lark."),
    )
    assert result.facts == tuple(
        Fact(entity=name, kind="fact" if text else "mention", text=text, quote=quote,
             source=Citation(file=source.file, location=span.location), date=source.date,
             position=span.position + span.text.index(quote))
        for span, name, text, quote in expected
    )


def test_uses_earliest_grounds_even_when_model_reports_out_of_order():
    span = _span("A moved; A went; B here; B there.")
    report = [
        _entity("A", _mention("A went", "A moved."), _mention("A moved", "A moved.")),
        _entity("B", _mention("B there"), _mention("B here")),
    ]
    result = extract_entities(_source(span), FakeModel(lambda *_: report))
    assert [(fact.quote, fact.position) for fact in result.facts] == [
        ("A moved", 0), ("B here", span.text.index("B here"))
    ]


def test_skip_unmatched_quotes_and_malformed_records_without_poisoning_siblings():
    span = _span("Mara left.\r\nMara returned.", 8)
    report = [
        _entity("Phantom", _mention("phantom")),
        _entity("Extra", _mention("Mara")) | {"date": "2025-01-01"},
        _entity("Mara", _mention("missing"), aliases=("ghost alias",)),
        _entity(
            "Mara",
            None,
            {"kind": "prediction", "text": "", "quote": "Mara"},
            {"kind": "mention", "text": "not empty", "quote": "Mara"},
            {"kind": "fact", "text": "", "quote": "Mara"},
            {"kind": "fact", "text": 42, "quote": "Mara"},
            _mention("", "Unquoted claim."),
            _mention("mara returned.", "Wrong case."),
            _mention("Mara returned.", "Mara came back.") | {"position": 999},
            _mention("Mara returned.", "Mara came back."),
        ),
    ]
    result = extract_entities(_source(span), FakeModel(lambda *_: report))
    assert result.entities == (Entity(name="Mara", type="person"),)
    assert [(fact.text, fact.position) for fact in result.facts] == [
        ("Mara came back.", 8 + span.text.index("Mara returned."))
    ]


def test_windowing_is_greedy_deterministic_lossless_and_grounds_offsets():
    body = "ignore this\nαβγδεζηθ!  Oz\r\nOz"
    span = _span(body, 44, timestamp="00:01:12")
    source = _source(span)

    def reply(payload, _):
        return [_entity("Oz", _mention("Oz", "Oz appeared."))] if "Oz" in payload["text"] else []

    first = FakeModel(reply, capacity=6)
    second = FakeModel(reply, capacity=6)
    result = extract_entities(source, first)
    assert result == extract_entities(source, second)
    assert first.calls == second.calls
    assert [call["text"] for call in first.calls] == [
        "ignore", " this\n", "αβγδεζ", "ηθ!  ", "Oz\r\nOz"
    ]
    assert "".join(call["text"] for call in first.calls) == body
    assert len(result.facts) == 1
    fact = result.facts[0]
    assert (fact.quote, fact.position, fact.source.location) == (
        "Oz", 44 + body.index("Oz"), span.location
    )


def test_quote_must_be_inside_the_current_window():
    span = _span("Alice Bob")
    fake = FakeModel(lambda *_: [_entity("Bob", _mention("Bob"))], capacity=5)
    result = extract_entities(_source(span), fake)
    assert [fact.position for fact in result.facts] == [span.text.index("Bob")]
    assert len(fake.calls) == 2


def test_corrections_filter_before_dedup_and_are_source_scoped():
    body = "Café found gold. Café took gold. Café arrived with Bird. Good, wrong."
    source = _source(_span(body))
    report = [
        _entity("CAFÉ", _mention("Café found gold.", "Café got gold."), aliases=("wrong",)),
        _entity("Cafe\u0301", _mention("Café took gold.", "Café got gold."), aliases=("Wrong", "Good")),
        _entity("Café", _mention("Café"), type="PLACE"),
        _entity("Bird", _mention("Bird")),
    ]
    rules = (
        ExcludedAssociation(entity="cafe\u0301", type="PERSON", alias="WRONG", quote="Café found gold."),
        ExcludedAssociation(entity="café", type="place"),
        ExcludedAssociation(entity="birD"),
        ExcludedAssociation(entity="café", quote="café took gold."),  # exact quote, different case
    )
    fake = FakeModel(lambda *_: report)
    result = extract_entities(source, fake, exclude=rules)
    assert fake.calls[0]["exclude"] == [rule.model_dump(exclude_none=True) for rule in rules]
    assert result.entities == (Entity(name="Cafe\u0301", type="person", aliases=("Good",)),)
    assert [fact.quote for fact in result.facts] == ["Café took gold."]
    other = extract_entities(_source(_span(body), file="other.md"), fake)
    assert [entity.type for entity in other.entities] == ["person", "place", "person"]
    assert [fact.quote for fact in other.facts] == ["Café found gold.", "Café", "Bird"]


@pytest.mark.parametrize("bad_report", ['{"entities":[', '[]', '{"entities":null}',
                                         '{"entities":[],"entities":[]}'])
def test_invalid_report_after_a_good_window_raises(bad_report):
    source = _source(_span("Oz", 0), _span("Oz", 20))
    fake = FakeModel(lambda _, index: bad_report if index else [_entity("Oz", _mention("Oz"))])
    with pytest.raises(ArchivistError, match=r"session\.md.*offset 20"):
        extract_entities(source, fake)


def test_unfittable_window_raises_instead_of_returning_partial_output():
    class SelectiveCostModel(FakeModel):
        def count_messages(self, system, user):
            return super().count_messages(system, user) + 5 * json.loads(user)["text"].count("💡")

    source = _source(_span("Oz💡", 21))
    fake = SelectiveCostModel(lambda *_: [_entity("Oz", _mention("Oz"))], capacity=2)
    with pytest.raises(ArchivistError, match=r"offset 23.*larger model context"):
        extract_entities(source, fake)
    assert [call["text"] for call in fake.calls] == ["Oz"]


def test_model_runtime_failures_propagate_and_empty_spans_do_not_complete():
    error = RuntimeError("model failed")

    def fail(*_):
        raise error

    fake = FakeModel(fail)
    assert extract_entities(_source(_span("")), fake).facts == ()
    assert fake.calls == []
    with pytest.raises(RuntimeError) as caught:
        extract_entities(_source(_span("Oz")), fake)
    assert caught.value is error


def test_p128_ungrounded_entity_with_unrelated_quote_yields_nothing():
    span = _span("Mara walked to the inn.")
    report = [
        _entity("Gandalf", _mention("the"), _mention("the inn", "Gandalf is at the inn.")),
    ]
    result = extract_entities(_source(span), FakeModel(lambda *_: report))
    assert (result.entities, result.facts) == ((), ())


def test_p128_mention_quote_must_name_entity_but_fact_quote_may_use_pronoun():
    span = _span("Mara walked to the inn. She slept there. Émile waved.")

    def run(*records):
        return extract_entities(_source(span), FakeModel(lambda *_: list(records)))

    assert run(_entity("Mara", _mention("the inn"))).entities == ()
    assert run(_entity("Mar", _mention("Mara"))).entities == ()  # not at a word boundary
    result = run(
        _entity("Mara", _mention("the inn")),
        _entity("Mara", _mention("She slept there.", "Mara slept at the inn.")),
        _entity("E\u0301MILE", _mention("Émile")),  # NFC + casefold
    )
    assert result.entities == (
        Entity(name="Mara", type="person"), Entity(name="E\u0301MILE", type="person")
    )
    assert [(fact.entity, fact.quote) for fact in result.facts] == [
        ("Mara", "She slept there."), ("E\u0301MILE", "Émile")
    ]


def test_p129_invented_or_partial_aliases_are_dropped():
    span = _span("Mara walked to the inn.")
    report = [
        _entity("Mara", _mention("Mara walked", "Mara walked."),
                aliases=("Bob", "Grimble", "Mar", "Walk", "MARA")),
    ]
    result = extract_entities(_source(span), FakeModel(lambda *_: report))
    assert result.entities == (Entity(name="Mara", type="person"),)
    assert [fact.quote for fact in result.facts] == ["Mara walked"]


def test_p129_entity_may_be_grounded_by_a_kept_alias_only():
    span = _span("Grimble walked to the inn.")
    report = [_entity("Old Grim", _mention("Grimble walked"), aliases=("GRIMBLE", "Bob"))]
    result = extract_entities(_source(span), FakeModel(lambda *_: report))
    assert result.entities == (Entity(name="Old Grim", type="person", aliases=("GRIMBLE",)),)
    assert [fact.quote for fact in result.facts] == ["Grimble walked"]


def test_p129_corrections_match_name_and_every_alias():
    span = _span("Grimble walked to the inn with Mithrandir, also called Gandalf.")
    report = [
        _entity("Old Grim", _mention("Grimble"), aliases=("Grimble",)),
        _entity("Mithrandir", _mention("Mithrandir"), aliases=("Gandalf",)),
    ]

    def run(*rules):
        return extract_entities(_source(span), FakeModel(lambda *_: report), exclude=rules)

    assert run().entities == (
        Entity(name="Old Grim", type="person", aliases=("Grimble",)),
        Entity(name="Mithrandir", type="person", aliases=("Gandalf",)),
    )
    mithrandir = Entity(name="Mithrandir", type="person")
    # Full suppression of "Grimble" applies though the model named it "Old Grim".
    result = run(ExcludedAssociation(entity="grimble"))
    assert result.entities == (
        Entity(name="Mithrandir", type="person", aliases=("Gandalf",)),
    )
    assert [fact.quote for fact in result.facts] == ["Mithrandir"]
    # A removed name–alias pairing cannot return in either direction.
    assert run(ExcludedAssociation(entity="Mithrandir", alias="gandalf"),
               ExcludedAssociation(entity="Grimble", type="place")).entities[1] == mithrandir
    assert run(ExcludedAssociation(entity="Gandalf", alias="Mithrandir")).entities[1] == mithrandir
    # Quote rules reach the record through an alias too.
    assert run(ExcludedAssociation(entity="Grimble", quote="Grimble")).entities == (
        Entity(name="Mithrandir", type="person", aliases=("Gandalf",)),
    )


def test_p130_cut_off_json_is_retried_on_halves_split_at_middle_whitespace():
    body = "Mara walked. Oz ran far."
    span = _span(body, 7)

    def reply(payload, _):
        text = payload["text"]
        if text == body:
            return '{"entities": [{"name": "Mara", "ty'  # cut off by the allowance
        return [
            _entity(name, _mention(quote, f"{name} moved."))
            for name, quote in (("Mara", "Mara walked."), ("Oz", "Oz ran far."))
            if quote in text
        ]

    first, second = FakeModel(reply), FakeModel(reply)
    result = extract_entities(_source(span), first)
    assert result == extract_entities(_source(span), second)
    assert first.calls == second.calls
    assert [call["text"] for call in first.calls] == [body, "Mara walked.", " Oz ran far."]
    assert [(fact.entity, fact.position) for fact in result.facts] == [
        ("Mara", 7), ("Oz", 7 + body.index("Oz"))
    ]


def test_p130_persistently_invalid_json_raises_at_depth_four_only():
    body = "a b c d e f g h i j k l m n o p q r s t"
    fake = FakeModel(lambda *_: '{"entities": [')
    with pytest.raises(ArchivistError, match=r"session\.md.*offset 0"):
        extract_entities(_source(_span(body)), fake)
    texts = [call["text"] for call in fake.calls]
    assert len(texts) == 5  # depth 0 plus four depth-first left halves
    assert texts[0] == body
    assert all(texts[i].startswith(texts[i + 1]) and texts[i + 1] for i in range(4))
    # Valid JSON with a wrong shape is not a cut-off and is not retried.
    shaped = FakeModel(lambda *_: "[]")
    with pytest.raises(ArchivistError):
        extract_entities(_source(_span(body)), shaped)
    assert len(shaped.calls) == 1


def test_p130_response_allowance_scales_with_context_and_windows_fit():
    body = "Oz " * 3000
    fake = FakeModel(lambda *_: [], context_tokens=8000)  # allowance 2000, prompt <= 6000
    extract_entities(_source(_span(body)), fake)
    assert len(fake.calls) == 2
    assert "".join(call["text"] for call in fake.calls) == body

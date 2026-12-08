"""render_generated and WARNING (contract: docs/contracts/generated.md, P-34, P-35)."""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone

import pytest

from gen_helpers import (  # noqa: F401  (fixtures)
    T0,
    T0_STR,
    WARNING_TEXT,
    check,
    check_text,
    check_true,
    gen,
    generated_line,
    q,
)

HASH = "sha256:" + hashlib.sha256(b"report").hexdigest()


def header_lines(text: str) -> list[str]:
    lines = text.split("\n")
    end = lines.index("---", 1)
    return lines[1:end]


def render(gen, **overrides) -> str:
    kw = dict(kind="entity", title="Grimble", body="Body.", model="qwen3-4b", generated=T0)
    kw.update(overrides)
    return gen.render_generated(**kw)


# --------------------------------------------------------------------------- #
def test_warning_constant(gen):
    check("WARNING constant (D58 text)", "archivist.generated.WARNING", WARNING_TEXT, gen.WARNING)


def test_companion_exact_text(gen):
    kw = dict(
        kind="companion",
        title="report.pdf",
        body="Page 1\n\nSome text.",
        model="PyMuPDF 1.26.5",
        generated=T0,
        source="report.pdf",
        source_hash=HASH,
    )
    expected = (
        "---\n"
        "archivist: companion\n"
        "source: report.pdf\n"
        f"source_hash: {HASH}\n"
        "model: PyMuPDF 1.26.5\n"
        f"generated: {T0_STR}\n"
        "---\n"
        f"{WARNING_TEXT}\n"
        "\n"
        "# report.pdf\n"
        "\n"
        "Page 1\n"
        "\n"
        "Some text.\n"
    )
    check_text("companion render", kw, expected, gen.render_generated(**kw))


def test_entity_exact_text_with_aliases_tuple_and_empty_tuple(gen):
    kw = dict(
        kind="entity",
        title="Grimble",
        body="Status: alive.\n\n## Mentions\n- 2026-01-01 met the party",
        model="qwen3-4b",
        generated=T0,
        extra={"aliases": ("Grim", "The Grimble"), "tags": ()},
    )
    expected = (
        "---\n"
        "archivist: entity\n"
        "model: qwen3-4b\n"
        "aliases:\n"
        "  - Grim\n"
        "  - The Grimble\n"
        "tags: []\n"
        f"generated: {T0_STR}\n"
        "---\n"
        f"{WARNING_TEXT}\n"
        "\n"
        "# Grimble\n"
        "\n"
        "Status: alive.\n"
        "\n"
        "## Mentions\n"
        "- 2026-01-01 met the party\n"
    )
    check_text("entity render", kw, expected, gen.render_generated(**kw))


def test_no_source_lines_without_source(gen):
    kw = dict(kind="folder_summary", title="notes", body="Summary.", model="m", generated=T0)
    text = gen.render_generated(**kw)
    keys = [line.split(":", 1)[0] for line in header_lines(text)]
    check("header keys without source/source_hash", kw, ["archivist", "model", "generated"], keys)


@pytest.mark.parametrize("kind", ["companion", "entity", "folder_summary", "aliases"])
def test_marker_line_is_kind(gen, kind):
    # P-51: a companion needs its source fields.
    extra = dict(source="report.pdf", source_hash=HASH) if kind == "companion" else {}
    text = render(gen, kind=kind, **extra)
    check("first two lines", kind, ["---", f"archivist: {kind}"], text.split("\n")[:2])


@pytest.mark.parametrize(
    "extra",
    [
        {"zeta": "z", "alpha": ("a", "b"), "mid": "m"},
        {"mid": "m", "zeta": "z", "alpha": ("a", "b")},
        {"alpha": ("a", "b"), "mid": "m", "zeta": "z"},
    ],
)
def test_extra_key_order_is_given_order(gen, extra):
    text = render(gen, extra=extra)
    hdr = header_lines(text)
    top_keys = [line.split(":", 1)[0] for line in hdr if not line.startswith("  ")]
    expected = ["archivist", "model", *extra.keys(), "generated"]
    check("top-level header key order", extra, expected, top_keys)


def test_string_extra_written_as_key_value(gen):
    extra = {"status": "alive", "aliases": ("Grim",)}
    hdr = header_lines(render(gen, extra=extra))
    check(
        "header lines",
        extra,
        ["archivist: entity", "model: qwen3-4b", "status: alive", "aliases:", "  - Grim",
         f"generated: {T0_STR}"],
        hdr,
    )


def test_title_is_not_yaml_quoted(gen):
    text = render(gen, title="Grimble: the NPC #1")
    check_true("title line present verbatim", "title='Grimble: the NPC #1'",
               "\n# Grimble: the NPC #1\n" in text, "line '# Grimble: the NPC #1'", text)


# --------------------------------------------------------------------------- #
# Datetimes
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "dt, expected",
    [
        (datetime(2026, 12, 8, 11, 0, 0), "2026-12-08T11:00:00Z"),
        (datetime(2026, 12, 8, 11, 0, 0, tzinfo=timezone.utc), "2026-12-08T11:00:00Z"),
        (datetime(2026, 12, 8, 14, 0, 0, tzinfo=timezone(timedelta(hours=3))),
         "2026-12-08T11:00:00Z"),
        (datetime(2026, 12, 31, 22, 30, 15, tzinfo=timezone(timedelta(hours=-5))),
         "2027-01-01T03:30:15Z"),
        (datetime(2026, 3, 1, 0, 15, 9, tzinfo=timezone(timedelta(hours=5, minutes=30))),
         "2026-02-28T18:45:09Z"),
        (datetime(2026, 12, 8, 11, 0, 0, 500), "2026-12-08T11:00:00Z"),
        (datetime(2026, 1, 2, 3, 4, 5), "2026-01-02T03:04:05Z"),
    ],
    ids=["naive", "aware-utc", "aware+03", "aware-05-crosses-year", "aware+0530", "micros",
         "zero-padded"],
)
def test_generated_utc_format(gen, dt, expected):
    text = render(gen, generated=dt)
    check("generated value", dt, expected, generated_line(text))


# --------------------------------------------------------------------------- #
# Body / trailing newline normalisation
# --------------------------------------------------------------------------- #
def _prefix() -> str:
    return (
        "---\narchivist: entity\nmodel: qwen3-4b\n"
        f"generated: {T0_STR}\n---\n{WARNING_TEXT}\n\n# Grimble\n"
    )


@pytest.mark.parametrize(
    "body, expected_tail",
    [
        ("Text", "\nText\n"),
        ("Text\n", "\nText\n"),
        ("Text\n\n\n", "\nText\n"),
        ("a\n\nb", "\na\n\nb\n"),
        ("a\n\nb\n\n", "\na\n\nb\n"),
        ("", ""),
        ("\n", ""),
        ("\n\n\n", ""),
    ],
    ids=["no-nl", "one-nl", "many-nl", "inner-blank", "inner-blank-trailing", "empty",
         "only-nl", "only-many-nl"],
)
def test_body_trailing_newlines(gen, body, expected_tail):
    text = render(gen, body=body)
    check_text("full text", {"body": body}, _prefix() + expected_tail, text)


@pytest.mark.parametrize("body", ["", "x", "x\n", "x\n\n\n", "a\nb\n\n"])
def test_ends_with_exactly_one_newline_and_lf_only(gen, body):
    text = render(gen, body=body)
    check_true("ends with exactly one \\n", body,
               text.endswith("\n") and not text.endswith("\n\n"), "one trailing \\n", text[-10:])
    check("CR characters in output", body, 0, text.count("\r"))


def test_empty_body_title_is_last_line(gen):
    text = render(gen, body="", title="notes")
    check("last line", {"body": ""}, "# notes", text.rstrip("\n").split("\n")[-1])


# --------------------------------------------------------------------------- #
# YAML quoting (P-34, P-35)
# --------------------------------------------------------------------------- #
MUST_QUOTE = [
    "",
    " leading",
    "trailing ",
    "\tleadingtab",
    "a: b",
    "Grimble: the NPC",
    "a #comment",
    "line1\nline2",
    # leading indicator characters  -?:,[]{}#&*!|>'"%@`
    "-dash", "?q", ":colon", ",comma", "[bracket", "]bracket", "{brace", "}brace",
    "#hash", "&anchor", "*alias", "!tag", "|pipe", ">fold", "'single", '"double',
    "%percent", "@at", "`tick",
    # bool / null / number look-alikes, case-insensitive
    "true", "True", "TRUE", "false", "False", "yes", "Yes", "no", "No", "NO",
    "on", "On", "off", "OFF", "null", "Null", "NULL", "~", "1.5", "42", "0", "3.14", "-7",
    # non-ASCII inside quoted values stays unescaped
    "Café: Grimble",
    "ä\nö",
]

SAFE_PLAIN = [
    "PyMuPDF 1.26.5",
    "report.pdf",
    "Grimble the NPC",
    "Café Grimble",
    "日本語のノート",
    "Ærøskøbing – “quoted” inside",
    "C#",
    "a:b",
    "x-y",
    "it's",
    'say "hi"',
    "50%",
    "sha256:" + "0" * 64,
    "Truthful",
    "nothing",
    "v2",
]


@pytest.mark.parametrize("value", MUST_QUOTE)
def test_model_value_quoted(gen, value):
    text = render(gen, model=value)
    hdr = header_lines(text)
    check("model line", {"model": value}, f"model: {q(value)}", hdr[1])


@pytest.mark.parametrize("value", SAFE_PLAIN)
def test_model_value_plain(gen, value):
    text = render(gen, model=value)
    hdr = header_lines(text)
    check("model line", {"model": value}, f"model: {value}", hdr[1])


@pytest.mark.parametrize("value", MUST_QUOTE + SAFE_PLAIN)
def test_string_extra_quoting(gen, value):
    expected = f"status: {q(value)}" if value in MUST_QUOTE else f"status: {value}"
    hdr = header_lines(render(gen, extra={"status": value}))
    check("extra string line", {"extra": {"status": value}}, expected, hdr[2])


def test_tuple_items_quoting(gen):
    items = ("plain", "a: b", "", "true", "Ünïcødé", "-x", "Grimble the NPC", "x\ny")
    hdr = header_lines(render(gen, extra={"aliases": items}))
    expected = [
        "aliases:",
        "  - plain",
        '  - "a: b"',
        '  - ""',
        '  - "true"',
        "  - Ünïcødé",
        '  - "-x"',
        "  - Grimble the NPC",
        '  - "x\\ny"',
    ]
    check("aliases block", {"aliases": items}, expected, hdr[2:2 + len(expected)])


def test_source_value_quoting(gen):
    kw = dict(source="#weird.pdf", source_hash=HASH, kind="companion", title="#weird.pdf")
    hdr = header_lines(render(gen, **kw))
    check("source lines", kw, ['source: "#weird.pdf"', f"source_hash: {HASH}"], hdr[1:3])


def test_non_ascii_source_plain(gen):
    kw = dict(source="Sitzung über Drachen.m4a", source_hash=HASH, kind="companion",
              title="Sitzung über Drachen.m4a")
    hdr = header_lines(render(gen, **kw))
    check("source line", kw, "source: Sitzung über Drachen.m4a", hdr[1])

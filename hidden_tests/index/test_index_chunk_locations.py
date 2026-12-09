"""chunk_document: locations for headings, PDF pages, timestamps, fenced code;
frontmatter and warning stripping (index.md P-91, types.md Location, D78, D82)."""

from __future__ import annotations

from index_helpers import (  # noqa: F401  (fixtures)
    WARNING,
    Location,
    assert_verbatim_in_order,
    chunk,
    chunks_with,
    companion_text,
    doc,
    expect_eq,
    expect_true,
    profile,
    show,
    summary,
    the_chunk_with,
)


# ---------------------------------------------------------------- markdown headings


def test_heading_sets_location_of_following_text(profile):
    text = (
        "Opening line before any heading.\n"
        "\n"
        "# Session Three\n"
        "\n"
        "The party arrived at dusk.\n"
        "\n"
        "## Tavern\n"
        "\n"
        "Grimble served cold stew.\n"
        "\n"
        "### Back Room\n"
        "\n"
        "A hidden ledger lay open.\n"
        "\n"
        "## Market\n"
        "\n"
        "Stalls sold copper trinkets.\n"
    )
    chunks = chunk(doc("session3.md", text), profile)
    cases = [
        ("Opening line before any heading.", Location()),
        ("The party arrived at dusk.", Location(heading="Session Three")),
        ("Grimble served cold stew.", Location(heading="Tavern")),
        ("A hidden ledger lay open.", Location(heading="Back Room")),
        ("Stalls sold copper trinkets.", Location(heading="Market")),
    ]
    for needle, expected in cases:
        c = the_chunk_with(chunks, needle)
        expect_eq((text, needle), expected, c.location)


def test_all_six_heading_levels_recognised(profile):
    lines = []
    for level in range(1, 7):
        lines += [f"{'#' * level} Level{level}", "", f"body of level {level} here", ""]
    text = "\n".join(lines)
    chunks = chunk(doc("levels.md", text), profile)
    for level in range(1, 7):
        c = the_chunk_with(chunks, f"body of level {level} here")
        expect_eq((text, level), Location(heading=f"Level{level}"), c.location)


def test_not_headings_hashtag_and_seven_hashes(profile):
    text = (
        "## Real Heading\n"
        "\n"
        "first paragraph stays here\n"
        "#hashtag without space\n"
        "\n"
        "####### seven hashes is not a heading\n"
        "\n"
        "second paragraph stays here\n"
    )
    chunks = chunk(doc("tags.md", text), profile)
    for needle in ("first paragraph stays here", "second paragraph stays here"):
        c = the_chunk_with(chunks, needle)
        expect_eq((text, needle), Location(heading="Real Heading"), c.location)
    bad = [c.location for c in chunks if c.location.heading not in (None, "Real Heading")]
    expect_eq(text, [], bad)


def test_fenced_code_hash_lines_are_not_headings(profile):
    text = (
        "## Setup\n"
        "\n"
        "Run the script below.\n"
        "\n"
        "```bash\n"
        "# install the thing\n"
        "pip install widget\n"
        "## also not a heading\n"
        "```\n"
        "\n"
        "After the fence the setup continues.\n"
    )
    chunks = chunk(doc("setup.md", text), profile)
    for needle in ("Run the script below.", "pip install widget",
                   "After the fence the setup continues."):
        c = the_chunk_with(chunks, needle)
        expect_eq((text, needle), Location(heading="Setup"), c.location)
    headings = sorted({c.location.heading for c in chunks if c.location.heading})
    expect_eq(text, ["Setup"], headings)
    # The code itself (including its '#' lines) is kept verbatim somewhere.
    for line in ("# install the thing", "## also not a heading"):
        expect_true((text, line), "line kept in some chunk", bool(chunks_with(chunks, line)),
                    summary(chunks))


def test_heading_after_fence_closes_is_recognised(profile):
    text = (
        "# Before\n\nintro words\n\n"
        "```\n# fake\n```\n\n"
        "# After\n\nclosing words\n"
    )
    chunks = chunk(doc("fence.md", text), profile)
    c = the_chunk_with(chunks, "closing words")
    expect_eq(text, Location(heading="After"), c.location)


def test_chunks_never_span_two_sections(profile):
    sections = {
        "Alpha": "alphaword " * 5,
        "Beta": "betaword " * 5,
        "Gamma": "gammaword " * 5,
    }
    text = "".join(f"## {h}\n\n{b.strip()}\n\n" for h, b in sections.items())
    chunks = chunk(doc("sections.md", text), profile)
    for c in chunks:
        present = [h for h, b in sections.items() if b.split()[0] in c.text]
        expect_true((text, c.text), "chunk holds words of at most one section",
                    len(present) <= 1, present)
        if present:
            expect_eq((text, c.text), Location(heading=present[0]), c.location)


# ---------------------------------------------------------------- frontmatter and warning


def test_companion_frontmatter_and_warning_stripped(profile):
    body = "## Notes\n\nThe ferryman demanded two coins.\n"
    text = companion_text("trip.m4a", body)
    chunks = chunk(doc("trip.m4a.md", text, kind="companion", source_file="trip.m4a"), profile)
    joined = "\n".join(c.text for c in chunks)
    for forbidden in ("archivist: companion", "source_hash", "generated: 2026",
                      "App-owned file", "<!--"):
        expect_true((text, forbidden), "not in any chunk", forbidden not in joined, joined)
    c = the_chunk_with(chunks, "The ferryman demanded two coins.")
    expect_eq(text, Location(heading="Notes"), c.location)


def test_user_frontmatter_stripped_and_yaml_comment_not_heading(profile):
    text = (
        "---\n"
        "title: Grimble notes\n"
        "# yaml comment\n"
        "tags: [npc, tavern]\n"
        "---\n"
        "Grimble keeps the tavern.\n"
    )
    chunks = chunk(doc("grimble.md", text), profile)
    joined = "\n".join(c.text for c in chunks)
    for forbidden in ("title: Grimble notes", "tags: [npc, tavern]", "yaml comment"):
        expect_true((text, forbidden), "not in any chunk", forbidden not in joined, joined)
    c = the_chunk_with(chunks, "Grimble keeps the tavern.")
    expect_eq(text, Location(), c.location)


def test_unclosed_frontmatter_is_not_stripped(profile):
    text = "---\nmood: grumpy\nThe innkeeper frowned.\n"
    chunks = chunk(doc("open.md", text), profile)
    joined = "\n".join(c.text for c in chunks)
    for needle in ("mood: grumpy", "The innkeeper frowned."):
        expect_true((text, needle), "kept in a chunk", needle in joined, joined)


def test_frontmatter_only_at_start_is_stripped(profile):
    text = "Intro paragraph here.\n\n---\nkey: value kept\n---\n\nTail paragraph.\n"
    chunks = chunk(doc("mid.md", text), profile)
    joined = "\n".join(c.text for c in chunks)
    for needle in ("Intro paragraph here.", "key: value kept", "Tail paragraph."):
        expect_true((text, needle), "kept in a chunk", needle in joined, joined)


def test_warning_without_frontmatter_is_kept(profile):
    text = f"{WARNING}\n\nUser pasted this comment on purpose.\n"
    chunks = chunk(doc("pasted.md", text), profile)
    joined = "\n".join(c.text for c in chunks)
    expect_true(text, "warning comment kept (only stripped right below frontmatter)",
                "App-owned file" in joined, joined)


def test_frontmatter_only_document_has_no_content_chunks(profile):
    text = "---\narchivist: entity\n---\n" + WARNING + "\n"
    chunks = chunk(doc("_Empty.md", text, kind="entity"), profile)
    expect_eq(text, [], [c.text for c in chunks if c.text.strip()])


# ---------------------------------------------------------------- PDF pages


def test_pdf_page_markers_set_page_and_are_skipped(profile):
    body = (
        "## Page 1\n\nThe charter was signed in spring.\n\n"
        "## Page 2\n\nTaxes rose sharply that autumn.\n\n"
        "## Page 3\n\n"
        "## Page 4\n\nThe archive closed in winter.\n"
    )
    text = companion_text("report.pdf", body)
    d = doc("report.pdf.md", text, kind="companion", source_file="report.pdf",
            marker_kind="page")
    chunks = chunk(d, profile)
    cases = [
        ("The charter was signed in spring.", 1),
        ("Taxes rose sharply that autumn.", 2),
        ("The archive closed in winter.", 4),
    ]
    for needle, page in cases:
        c = the_chunk_with(chunks, needle)
        expect_eq((body, needle), Location(page=page), c.location)
    offenders = [c.text for c in chunks if "## Page" in c.text]
    expect_eq((body, "delimiter lines skipped"), [], offenders)
    assert_verbatim_in_order(text, chunks)


def test_pdf_long_page_splits_but_keeps_page(profile):
    words = [f"pw{i}" for i in range(3 * profile.body_limit + 5)]
    body = "## Page 7\n\n" + " ".join(words) + "\n\n## Page 8\n\nshort tail page\n"
    d = doc("big.pdf.md", body, kind="companion", source_file="big.pdf", marker_kind="page")
    chunks = chunk(d, profile)
    page7 = [c for c in chunks if "pw" in c.text]
    expect_true(body, ">= 4 chunks for page 7", len(page7) >= 4, summary(chunks))
    for c in page7:
        expect_eq((body, c.text[:40]), Location(page=7), c.location)
        expect_true((body, c.text[:40]), "no page-8 text in a page-7 chunk",
                    "short tail page" not in c.text, c.text)
    got = [w for c in page7 for w in c.text.split()]
    expect_eq(body, words, got)
    c = the_chunk_with(chunks, "short tail page")
    expect_eq(body, Location(page=8), c.location)


# ---------------------------------------------------------------- audio timestamps


def test_timestamp_lines_set_timestamp_and_keep_speech(profile):
    body = (
        "[00:00:01] Welcome back to the campaign.\n"
        "[00:00:07] The dragon sleeps under the hill.\n"
        "[01:02:03] We stop here for tonight.\n"
    )
    text = companion_text("session3.m4a", body)
    d = doc("session3.m4a.md", text, kind="companion", source_file="session3.m4a",
            marker_kind="timestamp")
    chunks = chunk(d, profile)
    cases = [
        ("Welcome back to the campaign.", "00:00:01"),
        ("The dragon sleeps under the hill.", "00:00:07"),
        ("We stop here for tonight.", "01:02:03"),
    ]
    needles = [n for n, _ in cases]
    for needle, ts in cases:
        c = the_chunk_with(chunks, needle)
        expect_eq((body, needle), Location(timestamp=ts), c.location)
        others = [o for o in needles if o != needle and o in c.text]
        expect_eq((body, needle, "segments never merged"), [], others)
    assert_verbatim_in_order(text, chunks)


def test_long_timestamp_segment_splits_with_same_timestamp(profile):
    words = [f"sw{i}" for i in range(2 * profile.body_limit + 3)]
    body = "[00:10:00] " + " ".join(words) + "\n[00:12:30] next speaker talks\n"
    d = doc("long.mp3.md", body, kind="companion", source_file="long.mp3",
            marker_kind="timestamp")
    chunks = chunk(d, profile)
    seg = [c for c in chunks if "sw" in c.text]
    expect_true(body, ">= 3 chunks for the long segment", len(seg) >= 3, summary(chunks))
    for c in seg:
        expect_eq((body, c.text[:40]), Location(timestamp="00:10:00"), c.location)
    expect_eq(body, words, [w for c in seg for w in c.text.split() if w.startswith("sw")])
    c = the_chunk_with(chunks, "next speaker talks")
    expect_eq(body, Location(timestamp="00:12:30"), c.location)

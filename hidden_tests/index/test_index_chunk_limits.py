"""chunk_document: verbatim chunks, body token limit, contextual prefix and stable
IDs (index.md P-91, P-92; D16, D48)."""

from __future__ import annotations

import math

from index_helpers import (  # noqa: F401  (fixtures)
    FakeProfile,
    Location,
    assert_verbatim_in_order,
    chunk,
    companion_text,
    doc,
    expect_eq,
    expect_true,
    profile,
    show,
    summary,
)


def words(prefix: str, n: int) -> list[str]:
    return [f"{prefix}{i}" for i in range(n)]


def mixed_text() -> str:
    body = []
    for s in range(4):
        body.append(f"## Part {s}\n")
        para = words(f"p{s}w", 23 + 17 * s)
        # wrap into lines of 7 words to exercise newlines inside spans
        for i in range(0, len(para), 7):
            body.append(" ".join(para[i:i + 7]) + "\n")
        body.append("\n")
    return "".join(body)


# ---------------------------------------------------------------- verbatim / order


def test_chunk_texts_are_verbatim_contiguous_in_source_order(profile):
    text = mixed_text()
    chunks = chunk(doc("mixed.md", text), profile)
    expect_true(text, "at least one chunk", len(chunks) > 0, chunks)
    assert_verbatim_in_order(text, chunks)


def test_no_content_lost_for_plain_text(profile):
    ws = words("t", 150)
    lines = [" ".join(ws[i:i + 9]) for i in range(0, len(ws), 9)]
    text = "\n".join(lines) + "\n"
    chunks = chunk(doc("plain.txt", text), profile)
    assert_verbatim_in_order(text, chunks)
    got = [w for c in chunks for w in c.text.split()]
    expect_eq(text, ws, got)
    for c in chunks:
        expect_eq((text, c.text[:30]), Location(), c.location)


def test_every_chunk_has_content_and_file(profile):
    text = mixed_text()
    chunks = chunk(doc("folder/mixed.md", text), profile)
    for c in chunks:
        expect_true((text, c.id), "non-blank chunk text", bool(c.text.strip()), c.text)
        expect_eq((text, c.id), "folder/mixed.md", c.file)


# ---------------------------------------------------------------- token limits


def test_body_limit_respected_and_fit_maximised(profile):
    n = 100
    ws = words("w", n)
    text = " ".join(ws) + "\n"
    chunks = chunk(doc("long.md", text), profile)
    L = profile.body_limit
    counts = [profile.count_tokens(c.text) for c in chunks]
    expect_true((text, L), f"every chunk <= {L} body tokens", all(k <= L for k in counts), counts)
    expect_eq((text, L), math.ceil(n / L), len(chunks))
    expect_eq((text, L, "all but the last chunk filled"), [L] * (len(chunks) - 1), counts[:-1])
    expect_eq(text, ws, [w for c in chunks for w in c.text.split()])


def test_prepared_within_input_limit_for_various_limits():
    text = mixed_text()
    for limit, headroom in [(16, 6), (25, 10), (40, 12), (200, 30)]:
        p = FakeProfile(input_limit=limit, prefix_headroom=headroom)
        d = doc("deep/folder/mixed.md", text,
                folder_summary="A long folder summary " + "line " * 40)
        chunks = chunk(d, p)
        assert_verbatim_in_order(text, chunks)
        for c in chunks:
            inp = (limit, headroom, c.text[:30])
            expect_true(inp, f"body <= {limit - headroom}",
                        p.count_tokens(c.text) <= limit - headroom, p.count_tokens(c.text))
            expect_true(inp, f"prepared <= {limit}",
                        p.count_tokens(c.prepared) <= limit, p.count_tokens(c.prepared))


# ---------------------------------------------------------------- prefix


def split_prepared(c):
    assert c.prepared.endswith(c.text), show(c.text, "prepared ends with raw text", c.prepared)
    return c.prepared[: len(c.prepared) - len(c.text)]


def test_prefix_exact_for_nested_file(profile):
    d = doc("campaign/sessions/s3.md", "## Tavern\n\nGrimble poured ale.\n",
            folder_summary="Session logs.")
    chunks = chunk(d, profile)
    expected = "campaign/sessions/s3.md | campaign/sessions | Session logs.\n"
    for c in chunks:
        expect_eq((d.file, d.folder_summary, c.text), expected, split_prepared(c))


def test_prefix_exact_for_root_file_with_empty_folder(profile):
    d = doc("root.md", "Plain words at the root.\n")
    chunks = chunk(d, profile)
    expected = "root.md |  | \n"
    for c in chunks:
        expect_eq((d.file, c.text), expected, split_prepared(c))


def test_prefix_only_in_prepared_not_text(profile):
    d = doc("lore/places.md", "The mill burned down.\n", folder_summary="Lore of the realm.")
    for c in chunk(d, profile):
        for piece in ("lore/places.md", "Lore of the realm."):
            expect_true((d.file, piece), "prefix piece absent from chunk.text",
                        piece not in c.text, c.text)


def test_long_prefix_truncated_to_headroom(profile):
    summ = "This folder holds " + " ".join(words("s", 60)) + " end."
    d = doc("lore/places.md", "The mill burned down.\n", folder_summary=summ)
    full = f"lore/places.md | lore | {summ}\n"
    chunks = chunk(d, profile)
    expect_true(d, "one chunk", len(chunks) == 1, summary(chunks))
    for c in chunks:
        pre = split_prepared(c)
        expect_true((summ, pre), f"prefix <= {profile.prefix_headroom} tokens",
                    profile.count_tokens(pre) <= profile.prefix_headroom,
                    profile.count_tokens(pre))
        core = pre[:-1] if pre.endswith("\n") else pre
        expect_true((full, pre), "truncated prefix is a leading part of the full prefix",
                    bool(core) and full.startswith(core), pre)
        expect_true(pre, "prefix starts with the file path", pre.startswith("lore/places.md"),
                    pre)


# ---------------------------------------------------------------- IDs


def test_ids_stable_across_calls_and_unique(profile):
    text = mixed_text()
    a = chunk(doc("m.md", text), profile)
    b = chunk(doc("m.md", text), profile)
    expect_eq(text, [c.id for c in a], [c.id for c in b])
    expect_eq(text, a, b)
    ids = [c.id for c in a]
    expect_eq(text, len(ids), len(set(ids)))


def test_ids_depend_on_file_and_ordinal_not_text(profile):
    v1 = "one two three\n\n## H\n\nfour five six\n"
    v2 = "uno dos tres\n\n## H\n\ncuatro cinco seis\n"
    a = chunk(doc("same.md", v1), profile)
    b = chunk(doc("same.md", v2), profile)
    expect_eq((v1, v2), len(a), len(b))
    expect_eq((v1, v2, "same file + ordinal -> same id"), [c.id for c in a], [c.id for c in b])
    c = chunk(doc("other.md", v1), profile)
    overlap = sorted(set(x.id for x in a) & set(x.id for x in c))
    expect_eq(("same.md vs other.md", v1), [], overlap)


def test_ids_unambiguous_between_file_and_ordinal(profile):
    # "n.md" ordinal 12 must not collide with "n.md1" ordinal 2 (or any other mix).
    text = "\n\n".join(f"# H{i}\n\nsection {i}" for i in range(15)) + "\n"
    all_ids: dict[str, str] = {}
    clashes = []
    for f in ("n.md", "n.md1", "n.md12", "n.m", "n.md/1"):
        for c in chunk(doc(f, text), profile):
            if c.id in all_ids:
                clashes.append((all_ids[c.id], f, c.id))
            all_ids[c.id] = f
    expect_eq(("files n.md, n.md1, n.md12, n.m, n.md/1 x 15 chunks", text), [], clashes)


def test_companion_end_to_end_constraints(profile):
    body = "## Page 1\n\n" + " ".join(words("x", 70)) + "\n\n## Page 2\n\nfinal words\n"
    text = companion_text("doc.pdf", body)
    d = doc("papers/doc.pdf.md", text, kind="companion", source_file="papers/doc.pdf",
            marker_kind="page", folder_summary="Scanned papers.")
    chunks = chunk(d, profile)
    assert_verbatim_in_order(text, chunks)
    for c in chunks:
        expect_true(c.text[:30], "body within limit",
                    profile.count_tokens(c.text) <= profile.body_limit,
                    profile.count_tokens(c.text))
        expect_eq(c.text[:30], "papers/doc.pdf.md | papers | Scanned papers.\n",
                  split_prepared(c))

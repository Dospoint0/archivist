"""Black-box tests for the PDF text converter.

Contract: docs/contracts/pdf.md and docs/contracts/common.md
(SPEC D2, D10, D11, D38, D44, D62; provisional P-18 .. P-23).

Public interface under test (imported lazily so the module always collects):
    archivist.convert.pdf.convert_pdf(path) -> archivist.convert.ConvertedText
    archivist.errors.ConversionError (subclass of archivist.errors.ArchivistError)

All fixture PDFs are built at test time under tmp_path with PyMuPDF, writing
short lines one ``insert_text`` call per line so no test depends on PyMuPDF's
line wrapping. Special characters (decomposed accents, ligatures, control
characters) are injected through a ToUnicode CMap on the page font.
"""

from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from pathlib import Path

import pytest

pymupdf = pytest.importorskip("pymupdf")
pydantic = pytest.importorskip("pydantic")


# --------------------------------------------------------------------------
# Access to the module under test (lazy, so a missing module fails each test
# with a clear message instead of breaking collection).
# --------------------------------------------------------------------------


def _convert_pdf():
    from archivist.convert.pdf import convert_pdf

    return convert_pdf


def _converted_text_cls():
    from archivist.convert import ConvertedText

    return ConvertedText


def _errors():
    from archivist import errors

    return errors


# --------------------------------------------------------------------------
# Assertion helpers: every failure prints input, expected and actual.
# --------------------------------------------------------------------------


def _msg(what: str, inp, expected, actual) -> str:
    return (
        f"{what}\n"
        f"  input:    {inp}\n"
        f"  expected: {expected!r}\n"
        f"  actual:   {actual!r}"
    )


def check_eq(actual, expected, inp, what="value mismatch"):
    assert actual == expected, _msg(what, inp, expected, actual)


def check_true(cond: bool, inp, expected, actual, what):
    assert cond, _msg(what, inp, expected, actual)


def expect_conversion_error(path, inp):
    """Call convert_pdf(path) and require archivist.errors.ConversionError."""
    convert_pdf = _convert_pdf()
    ConversionError = _errors().ConversionError
    try:
        result = convert_pdf(path)
    except ConversionError as exc:
        return exc
    except Exception as exc:  # wrong exception type
        pytest.fail(
            _msg(
                "wrong exception type",
                inp,
                "archivist.errors.ConversionError",
                f"{type(exc).__module__}.{type(exc).__name__}: {exc}",
            )
        )
    pytest.fail(_msg("no exception raised", inp, "ConversionError", result))


def assert_clean_body(body: str, inp):
    """Generic text-hygiene properties every body must satisfy (P-18..P-20a)."""
    check_true(isinstance(body, str), inp, "str", type(body).__name__, "body is not a str")
    check_true("\r" not in body, inp, "no CR characters (LF only)", body, "CR found in body")
    check_true("\x0c" not in body, inp, "no form feeds", body, "form feed found in body")
    check_true("\x00" not in body, inp, "no NUL characters", body, "NUL found in body")
    check_true(
        unicodedata.is_normalized("NFC", body),
        inp,
        unicodedata.normalize("NFC", body),
        body,
        "body is not Unicode NFC",
    )
    bad = [ln for ln in body.split("\n") if ln != ln.rstrip()]
    check_true(not bad, inp, "no line with trailing whitespace", bad, "trailing whitespace")
    check_true(body.endswith("\n"), inp, "body ends with '\\n'", body[-40:], "missing final newline")
    check_true(
        not body.endswith("\n\n"),
        inp,
        "exactly one trailing '\\n'",
        body[-40:],
        "more than one trailing newline",
    )
    check_true(
        "\n\n\n" not in body,
        inp,
        "no runs of more than one blank line",
        body,
        "run of blank lines found",
    )


def markers(body: str) -> list[str]:
    return re.findall(r"^## Page \d+$", body, flags=re.M)


def expected_body(pages_text: list[list[str]]) -> str:
    """Expected body (P-18, P-20a): a page without text is its marker alone."""
    sections = [
        f"## Page {i}\n\n" + "\n".join(lines) if lines else f"## Page {i}"
        for i, lines in enumerate(pages_text, 1)
    ]
    return "\n\n".join(sections) + "\n"


# --------------------------------------------------------------------------
# Fixture builders.
# --------------------------------------------------------------------------

X0, Y0, STEP, SIZE = 72, 72, 16, 11


def _needs_cjk_font(text: str) -> bool:
    try:
        text.encode("cp1252")
        return False
    except UnicodeEncodeError:
        return True


def _draw_lines(page, lines, y=Y0):
    """Draw each line separately, one line per baseline."""
    for line in lines:
        if _needs_cjk_font(line):
            tw = pymupdf.TextWriter(page.rect)
            tw.append((X0, y), line, font=pymupdf.Font("cjk"), fontsize=SIZE)
            tw.write_text(page)
        else:
            page.insert_text((X0, y), line, fontname="helv", fontsize=SIZE)
        y += STEP
    return y


def _gray_pixmap(w=60, h=40):
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, w, h), False)
    pix.clear_with(150)
    return pix


def make_pdf(path: Path, pages) -> Path:
    """pages: list of specs. A spec is a list of lines, or a dict with keys
    'lines' (list[str], optional) and 'image' (bool, optional)."""
    doc = pymupdf.open()
    for spec in pages:
        if isinstance(spec, dict):
            lines, image = spec.get("lines", []), spec.get("image", False)
        else:
            lines, image = spec, False
        page = doc.new_page()
        y = Y0
        if image:
            page.insert_image(pymupdf.Rect(X0, Y0, X0 + 300, Y0 + 200), pixmap=_gray_pixmap())
            y = Y0 + 230
        _draw_lines(page, lines, y)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))
    doc.close()
    return path


def make_pdf_with_tounicode(path: Path, lines: list[str], mapping: dict[int, str]) -> Path:
    """One page, Helvetica text; the font gets a ToUnicode CMap that maps the
    given single-byte codes to arbitrary Unicode strings."""
    doc = pymupdf.open()
    page = doc.new_page()
    _draw_lines(page, lines)
    fonts = page.get_fonts()
    assert len(fonts) == 1, f"fixture builder: expected one font, got {fonts!r}"
    font_xref = fonts[0][0]
    entries = "\n".join(
        "<%02X> <%s>" % (code, "".join("%04X" % ord(ch) for ch in uni))
        for code, uni in sorted(mapping.items())
    )
    cmap = (
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        "/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n"
        "1 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
        f"{len(mapping)} beginbfchar\n{entries}\nendbfchar\n"
        "endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n"
    ).encode("ascii")
    sx = doc.get_new_xref()
    doc.update_object(sx, "<<>>")
    doc.update_stream(sx, cmap)
    doc.xref_set_key(font_xref, "ToUnicode", f"{sx} 0 R")
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))
    doc.close()
    return path


def snapshot_dir(folder: Path) -> dict[str, tuple[str, int]]:
    """Relative path -> (sha256, mtime_ns) for every entry under folder."""
    snap = {}
    for p in sorted(folder.rglob("*")):
        rel = p.relative_to(folder).as_posix()
        if p.is_file():
            snap[rel] = (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
        else:
            snap[rel] = ("<dir>", 0)
    return snap


# --------------------------------------------------------------------------
# Body layout (P-18)
# --------------------------------------------------------------------------

ONE_PAGE = [["Hello world from page one", "The quick brown fox jumps"]]

THREE_PAGES = [
    ["Alpha line one of the first page", "Alpha line two"],
    ["Bravo only line on page two here"],
    ["Charlie line one on page three", "Charlie line two", "Charlie line three"],
]


def test_one_page_exact_body(tmp_path):
    pdf = make_pdf(tmp_path / "src" / "one.pdf", ONE_PAGE)
    inp = f"1-page PDF, lines={ONE_PAGE!r}"
    result = _convert_pdf()(pdf)
    expected = "## Page 1\n\nHello world from page one\nThe quick brown fox jumps\n"
    check_eq(result.body, expected, inp, "body mismatch")
    check_eq(result.pages_without_text, (), inp, "pages_without_text mismatch")
    assert_clean_body(result.body, inp)


def test_three_pages_exact_body(tmp_path):
    pdf = make_pdf(tmp_path / "src" / "three.pdf", THREE_PAGES)
    inp = f"3-page PDF, lines={THREE_PAGES!r}"
    result = _convert_pdf()(pdf)
    expected = (
        "## Page 1\n\n"
        "Alpha line one of the first page\nAlpha line two\n"
        "\n"
        "## Page 2\n\n"
        "Bravo only line on page two here\n"
        "\n"
        "## Page 3\n\n"
        "Charlie line one on page three\nCharlie line two\nCharlie line three\n"
    )
    check_eq(result.body, expected, inp, "body mismatch")
    check_eq(result.body, expected_body(THREE_PAGES), inp, "body mismatch (helper)")
    check_eq(result.pages_without_text, (), inp, "pages_without_text mismatch")
    check_eq(markers(result.body), ["## Page 1", "## Page 2", "## Page 3"], inp, "markers")
    assert_clean_body(result.body, inp)


def test_page_order_is_physical_order_not_creation_order(tmp_path):
    # Create pages out of order, inserting each at a chosen physical position.
    doc = pymupdf.open()
    p = doc.new_page()  # will end up as physical page 3
    _draw_lines(p, ["Third physical page text here"])
    p = doc.new_page(pno=0)  # physical page 1
    _draw_lines(p, ["First physical page text here"])
    p = doc.new_page(pno=1)  # physical page 2
    _draw_lines(p, ["Second physical page text here"])
    pdf = tmp_path / "src" / "order.pdf"
    pdf.parent.mkdir()
    doc.save(str(pdf))
    doc.close()
    inp = "3-page PDF whose pages were created in order 3, 1, 2"
    result = _convert_pdf()(pdf)
    expected = expected_body(
        [
            ["First physical page text here"],
            ["Second physical page text here"],
            ["Third physical page text here"],
        ]
    )
    check_eq(result.body, expected, inp, "page order mismatch")


def test_accepts_str_and_pathlike(tmp_path):
    pdf = make_pdf(tmp_path / "src" / "paths.pdf", ONE_PAGE)
    convert_pdf = _convert_pdf()
    as_path = convert_pdf(pdf)
    as_str = convert_pdf(str(pdf))
    check_eq(as_str, as_path, f"{pdf} passed as str vs pathlib.Path", "results differ")


def test_returns_converted_text_instance(tmp_path):
    pdf = make_pdf(tmp_path / "src" / "type.pdf", ONE_PAGE)
    ConvertedText = _converted_text_cls()
    result = _convert_pdf()(pdf)
    inp = "1-page PDF"
    check_eq(type(result), ConvertedText, inp, "return type")
    check_eq(type(result.pages_without_text), tuple, inp, "pages_without_text type")
    check_eq(type(result.model), str, inp, "model type")


# --------------------------------------------------------------------------
# Text clean-up (P-19)
# --------------------------------------------------------------------------


def test_trailing_whitespace_and_blank_line_runs(tmp_path):
    lines = [
        " ",  # leading whitespace-only line -> leading blank line, removed
        "Alpha",
        " ",
        " ",
        " ",  # three blank lines -> one
        "Beta with trailing spaces   ",
        " ",
        "Gamma delta epsilon zeta",
        " ",
        " ",  # trailing blank lines, removed
    ]
    pdf = make_pdf(tmp_path / "src" / "ws.pdf", [lines])
    inp = f"1-page PDF, lines={lines!r}"
    result = _convert_pdf()(pdf)
    expected = "## Page 1\n\nAlpha\n\nBeta with trailing spaces\n\nGamma delta epsilon zeta\n"
    check_eq(result.body, expected, inp, "clean-up mismatch")
    assert_clean_body(result.body, inp)


def test_blank_line_runs_collapsed_on_every_page(tmp_path):
    pages = [
        ["Page one first line text", " ", " ", "Page one after gap"],
        [" ", " ", "Page two first line text", " ", " ", " ", " ", "Page two after gap", " "],
    ]
    pdf = make_pdf(tmp_path / "src" / "ws2.pdf", pages)
    inp = f"2-page PDF, lines={pages!r}"
    result = _convert_pdf()(pdf)
    expected = (
        "## Page 1\n\nPage one first line text\n\nPage one after gap\n"
        "\n"
        "## Page 2\n\nPage two first line text\n\nPage two after gap\n"
    )
    check_eq(result.body, expected, inp, "clean-up mismatch")
    assert_clean_body(result.body, inp)


def test_form_feed_and_nul_removed(tmp_path):
    # '^' renders as text "A<FF>B", '|' as "A<NUL>B" in the text layer.
    lines = ["Form x^y feed line", "Null x|y char line"]
    mapping = {ord("^"): "A\x0cB", ord("|"): "A\x00B"}
    pdf = make_pdf_with_tounicode(tmp_path / "src" / "ctrl.pdf", lines, mapping)
    inp = "1-page PDF; text layer: 'Form xA\\x0cBy feed line' / 'Null xA\\x00By char line'"
    result = _convert_pdf()(pdf)
    expected = "## Page 1\n\nForm xABy feed line\nNull xABy char line\n"
    check_eq(result.body, expected, inp, "control characters not removed")
    assert_clean_body(result.body, inp)


def test_carriage_returns_normalised_to_lf(tmp_path):
    # '`' renders as text "A<CR><LF>B", '~' as "A<CR>B" in the text layer.
    lines = ["Carriage x`y return line", "Lone x~y carriage line"]
    mapping = {ord("`"): "A\r\nB", ord("~"): "A\rB"}
    pdf = make_pdf_with_tounicode(tmp_path / "src" / "cr.pdf", lines, mapping)
    inp = "1-page PDF; text layer contains CRLF and lone CR inside lines"
    result = _convert_pdf()(pdf)
    body = result.body
    check_true("\r" not in body, inp, "no '\\r' in body", body, "CR survived")
    for frag in ("Carriage xA", "By return line", "Lone xA", "By carriage line"):
        check_true(frag in body, inp, f"body containing {frag!r}", body, "text lost around CR")
    check_true(body.startswith("## Page 1\n\nCarriage xA"), inp, "starts with marker", body, "layout")
    assert_clean_body(body, inp)


def test_nfc_normalisation_of_decomposed_text(tmp_path):
    # 0xE9 is mapped to the decomposed sequence 'e' + U+0301 COMBINING ACUTE.
    lines = ["Ren\xe9 Descartes wrote this", "Caf\xe9 au lait for everyone"]
    mapping = {0xE9: "e\u0301"}
    pdf = make_pdf_with_tounicode(tmp_path / "src" / "nfd.pdf", lines, mapping)
    inp = "1-page PDF whose text layer holds 'Rene\\u0301 Descartes ...' (NFD)"
    result = _convert_pdf()(pdf)
    expected = "## Page 1\n\nRen\u00e9 Descartes wrote this\nCaf\u00e9 au lait for everyone\n"
    check_eq(result.body, expected, inp, "text not NFC-normalised")
    assert_clean_body(result.body, inp)


def test_non_ascii_names_survive(tmp_path):
    lines = [
        "Zo\u00eb Bront\u00eb met Jos\u00e9 N\u00fa\u00f1ez",
        "\u0141ukasz \u017b\u00f3\u0142\u0107 \u0395\u03bb\u03bb\u03b7\u03bd\u03b9\u03ba\u03ac",
        "Ma\u00eftre Fran\u00e7ois \u00c5ngstr\u00f6m",
    ]
    pdf = make_pdf(tmp_path / "src" / "names.pdf", [lines])
    inp = f"1-page PDF, lines={lines!r}"
    result = _convert_pdf()(pdf)
    expected = "## Page 1\n\n" + "\n".join(lines) + "\n"
    check_eq(result.body, expected, inp, "non-ASCII text mismatch")
    assert_clean_body(result.body, inp)


def test_ligatures_expanded(tmp_path):
    # '~' maps to U+FB01 LATIN SMALL LIGATURE FI and must come out as "fi";
    # '{' maps to the two letters "fi" (how TeX PDFs often encode the glyph).
    lines = ["Lig ~nancial of~ce text", "Pair {ve {sh in the sea"]
    mapping = {ord("~"): "\ufb01", ord("{"): "fi"}
    pdf = make_pdf_with_tounicode(tmp_path / "src" / "lig.pdf", lines, mapping)
    inp = "1-page PDF; text layer 'Lig \\ufb01nancial of\\ufb01ce text' / 'Pair five fish in the sea'"
    result = _convert_pdf()(pdf)
    expected = "## Page 1\n\nLig financial office text\nPair five fish in the sea\n"
    check_eq(result.body, expected, inp, "ligatures not expanded")
    check_true("\ufb01" not in result.body, inp, "no U+FB01 in body", result.body, "ligature kept")
    assert_clean_body(result.body, inp)


# --------------------------------------------------------------------------
# Pages without a text layer (P-20)
# --------------------------------------------------------------------------


def test_blank_and_image_only_pages_listed_and_marked(tmp_path):
    first = ["First page has plenty of real text"]
    last = ["Fourth page also has plenty of text"]
    pages = [first, {"image": True}, [], last]
    pdf = make_pdf(tmp_path / "src" / "mixed.pdf", pages)
    inp = "4-page PDF: text / image-only / blank / text"
    result = _convert_pdf()(pdf)
    check_eq(result.pages_without_text, (2, 3), inp, "pages_without_text mismatch")
    check_eq(
        markers(result.body),
        ["## Page 1", "## Page 2", "## Page 3", "## Page 4"],
        inp,
        "every page keeps its marker, in order",
    )
    expected = (
        "## Page 1\n\nFirst page has plenty of real text\n"
        "\n"
        "## Page 2\n"
        "\n"
        "## Page 3\n"
        "\n"
        "## Page 4\n\nFourth page also has plenty of text\n"
    )
    check_eq(result.body, expected, inp, "body mismatch (P-20a: empty page = marker alone)")
    assert_clean_body(result.body, inp)


def test_single_blank_page_pdf_is_not_an_error(tmp_path):
    pdf = make_pdf(tmp_path / "src" / "blank.pdf", [[]])
    inp = "1-page PDF with a blank page"
    result = _convert_pdf()(pdf)
    check_eq(result.pages_without_text, (1,), inp, "pages_without_text mismatch")
    check_eq(result.body, "## Page 1\n", inp, "blank page body")


def test_two_blank_pages(tmp_path):
    pdf = make_pdf(tmp_path / "src" / "blank2.pdf", [[], []])
    inp = "2-page PDF, both pages blank"
    result = _convert_pdf()(pdf)
    check_eq(result.pages_without_text, (1, 2), inp, "pages_without_text mismatch")
    check_eq(result.body, "## Page 1\n\n## Page 2\n", inp, "body mismatch (contract example)")


def test_whitespace_only_page_is_empty_section(tmp_path):
    pages = [["Opening page with enough text"], [" ", " ", " "], ["Closing page with enough text"]]
    pdf = make_pdf(tmp_path / "src" / "wsonly.pdf", pages)
    inp = f"3-page PDF, lines={pages!r}"
    result = _convert_pdf()(pdf)
    check_eq(result.pages_without_text, (2,), inp, "pages_without_text mismatch")
    expected = (
        "## Page 1\n\nOpening page with enough text\n\n"
        "## Page 2\n\n"
        "## Page 3\n\nClosing page with enough text\n"
    )
    check_eq(result.body, expected, inp, "body mismatch")
    assert_clean_body(result.body, inp)


def test_image_only_single_page(tmp_path):
    pdf = make_pdf(tmp_path / "src" / "scan.pdf", [{"image": True}])
    inp = "1-page PDF holding only an image"
    result = _convert_pdf()(pdf)
    check_eq(result.pages_without_text, (1,), inp, "pages_without_text mismatch")
    check_eq(result.body, "## Page 1\n", inp, "image-only page body")


def test_blank_last_page(tmp_path):
    pages = [["Opening page with enough text"], []]
    pdf = make_pdf(tmp_path / "src" / "blanklast.pdf", pages)
    inp = "2-page PDF: text / blank"
    result = _convert_pdf()(pdf)
    check_eq(result.pages_without_text, (2,), inp, "pages_without_text mismatch")
    expected = "## Page 1\n\nOpening page with enough text\n\n## Page 2\n"
    check_eq(result.body, expected, inp, "body mismatch")
    assert_clean_body(result.body, inp)


def test_blank_first_page(tmp_path):
    pages = [[], ["Second page with enough text"]]
    pdf = make_pdf(tmp_path / "src" / "blankfirst.pdf", pages)
    inp = "2-page PDF: blank / text"
    result = _convert_pdf()(pdf)
    check_eq(result.pages_without_text, (1,), inp, "pages_without_text mismatch")
    expected = "## Page 1\n\n## Page 2\n\nSecond page with enough text\n"
    check_eq(result.body, expected, inp, "body mismatch")
    assert_clean_body(result.body, inp)


def test_image_page_with_short_caption_keeps_text(tmp_path):
    pages = [{"image": True, "lines": ["Figure 1 caption"]}]  # 14 non-ws chars
    pdf = make_pdf(tmp_path / "src" / "caption.pdf", pages)
    inp = "1-page PDF: image plus caption 'Figure 1 caption'"
    result = _convert_pdf()(pdf)
    check_eq(result.pages_without_text, (1,), inp, "pages_without_text mismatch")
    check_eq(result.body, "## Page 1\n\nFigure 1 caption\n", inp, "text found must be kept")


def test_image_page_with_enough_text_not_listed(tmp_path):
    caption = "Figure 2 shows the whole castle"
    pdf = make_pdf(tmp_path / "src" / "caption2.pdf", [{"image": True, "lines": [caption]}])
    inp = f"1-page PDF: image plus caption {caption!r}"
    result = _convert_pdf()(pdf)
    check_eq(result.pages_without_text, (), inp, "pages_without_text mismatch")
    check_eq(result.body, f"## Page 1\n\n{caption}\n", inp, "body mismatch")


THRESHOLD_CASES = [
    # (lines, non-whitespace count, listed?)
    (["abcdefghij klmnopqrs"], 19, True),
    (["abcdefghij klmnopqrst"], 20, False),
    (["abcdefghijklmnopqrs"], 19, True),
    (["abcdefghijklmnopqrst"], 20, False),
    (["abcdefghij", "klmnopqrs"], 19, True),
    (["abcdefghij", "klmnopqrst"], 20, False),
    (["a b c d e f g h i j k l m n o p q r s"], 19, True),
    (["a b c d e f g h i j k l m n o p q r s t"], 20, False),
    (["abcdefghijklmnopqrstu"], 21, False),
]


@pytest.mark.parametrize(
    "lines,count,listed", THRESHOLD_CASES, ids=[f"{c[1]}chars-{i}" for i, c in enumerate(THRESHOLD_CASES)]
)
def test_twenty_character_threshold(tmp_path, lines, count, listed):
    assert sum(not ch.isspace() for ch in "".join(lines)) == count  # fixture sanity
    pdf = make_pdf(tmp_path / "src" / "thr.pdf", [lines])
    inp = f"1-page PDF, lines={lines!r} ({count} non-whitespace chars)"
    result = _convert_pdf()(pdf)
    check_eq(result.pages_without_text, (1,) if listed else (), inp, "threshold (<20 listed)")
    check_eq(result.body, "## Page 1\n\n" + "\n".join(lines) + "\n", inp, "text must be kept")


def test_threshold_across_multipage_document(tmp_path):
    pages = [lines for lines, _, _ in THRESHOLD_CASES]
    want = tuple(i for i, (_, _, listed) in enumerate(THRESHOLD_CASES, 1) if listed)
    pdf = make_pdf(tmp_path / "src" / "thr_multi.pdf", pages)
    inp = f"{len(pages)}-page PDF, pages={pages!r}"
    result = _convert_pdf()(pdf)
    check_eq(result.pages_without_text, want, inp, "pages_without_text mismatch")
    check_eq(result.body, expected_body(pages), inp, "body mismatch")


def test_threshold_counts_text_after_ligature_expansion(tmp_path):
    # Ten U+FB01 glyphs: 10 raw characters, 20 after expansion -> not listed.
    lines = ["~~~~~~~~~~"]
    pdf = make_pdf_with_tounicode(tmp_path / "src" / "lig20.pdf", lines, {ord("~"): "\ufb01"})
    inp = "1-page PDF whose only text is 10 x U+FB01 (20 chars once expanded)"
    result = _convert_pdf()(pdf)
    check_eq(result.pages_without_text, (), inp, "threshold must count cleaned-up text")
    check_eq(result.body, "## Page 1\n\n" + "fi" * 10 + "\n", inp, "body mismatch")


def test_threshold_counts_text_after_nul_removal(tmp_path):
    # 19 letters followed by three NULs in the text layer: 22 raw
    # non-whitespace characters, 19 after clean-up -> listed.
    lines = ["abcdefghijklmnopqrs|"]
    pdf = make_pdf_with_tounicode(tmp_path / "src" / "nul19.pdf", lines, {ord("|"): "\x00\x00\x00"})
    inp = "1-page PDF; text layer 'abcdefghijklmnopqrs\\x00\\x00\\x00' (19 chars once cleaned)"
    result = _convert_pdf()(pdf)
    check_eq(result.pages_without_text, (1,), inp, "threshold must count cleaned-up text")
    check_eq(result.body, "## Page 1\n\nabcdefghijklmnopqrs\n", inp, "body mismatch")


# --------------------------------------------------------------------------
# Model field (P-21) and determinism
# --------------------------------------------------------------------------


def test_model_field(tmp_path):
    pdf = make_pdf(tmp_path / "src" / "model.pdf", ONE_PAGE)
    result = _convert_pdf()(pdf)
    check_eq(result.model, "PyMuPDF " + pymupdf.VersionBind, "1-page PDF", "model field")


def test_deterministic_repeat_calls(tmp_path):
    pages = THREE_PAGES + [[], {"image": True}]
    pdf = make_pdf(tmp_path / "src" / "det.pdf", pages)
    convert_pdf = _convert_pdf()
    first = convert_pdf(pdf)
    second = convert_pdf(pdf)
    check_eq(second, first, "5-page PDF converted twice", "results differ between calls")


def test_same_bytes_different_path_same_result(tmp_path):
    pdf = make_pdf(tmp_path / "a" / "det.pdf", THREE_PAGES)
    copy = tmp_path / "b" / "renamed copy.pdf"
    copy.parent.mkdir()
    copy.write_bytes(pdf.read_bytes())
    convert_pdf = _convert_pdf()
    check_eq(convert_pdf(copy), convert_pdf(pdf), f"{pdf} vs byte copy {copy}", "results differ")


# --------------------------------------------------------------------------
# Errors (P-22)
# --------------------------------------------------------------------------


def _check_names_file(exc, path: Path, inp):
    text = str(exc)
    check_true(path.name in text, inp, f"message naming {path.name!r}", text, "message")


def test_conversion_error_is_archivist_error():
    errors = _errors()
    check_true(
        issubclass(errors.ConversionError, errors.ArchivistError),
        "archivist.errors",
        "ConversionError subclass of ArchivistError",
        errors.ConversionError.__mro__,
        "exception hierarchy",
    )


def test_encrypted_pdf_user_password(tmp_path):
    pdf = tmp_path / "src" / "locked.pdf"
    pdf.parent.mkdir()
    doc = pymupdf.open()
    _draw_lines(doc.new_page(), ["Secret text that must not be read"])
    doc.save(
        str(pdf),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="user-secret",
        owner_pw="owner-secret",
    )
    doc.close()
    inp = f"AES-256 encrypted PDF with a user password: {pdf}"
    exc = expect_conversion_error(pdf, inp)
    _check_names_file(exc, pdf, inp)


def test_corrupt_bytes(tmp_path):
    pdf = tmp_path / "src" / "corrupt.pdf"
    pdf.parent.mkdir()
    pdf.write_bytes(b"%PDF-1.7\n" + bytes(range(256)) * 20)
    inp = f"%PDF header followed by garbage bytes: {pdf}"
    exc = expect_conversion_error(pdf, inp)
    _check_names_file(exc, pdf, inp)


def test_random_bytes_without_header(tmp_path):
    pdf = tmp_path / "src" / "noise.pdf"
    pdf.parent.mkdir()
    pdf.write_bytes(bytes((i * 37 + 11) % 256 for i in range(4000)))
    inp = f"4000 pseudo-random bytes named .pdf: {pdf}"
    exc = expect_conversion_error(pdf, inp)
    _check_names_file(exc, pdf, inp)


def test_zero_byte_file(tmp_path):
    pdf = tmp_path / "src" / "empty.pdf"
    pdf.parent.mkdir()
    pdf.write_bytes(b"")
    inp = f"0-byte file: {pdf}"
    exc = expect_conversion_error(pdf, inp)
    _check_names_file(exc, pdf, inp)


def test_zero_page_pdf(tmp_path):
    pdf = tmp_path / "src" / "nopages.pdf"
    pdf.parent.mkdir()
    pdf.write_bytes(
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n"
        b"trailer\n<< /Root 1 0 R /Size 3 >>\n%%EOF\n"
    )
    inp = f"structurally valid PDF with 0 pages: {pdf}"
    exc = expect_conversion_error(pdf, inp)
    _check_names_file(exc, pdf, inp)


def test_text_file_renamed_pdf(tmp_path):
    pdf = tmp_path / "src" / "notes.pdf"
    pdf.parent.mkdir()
    pdf.write_text("Hello, this is plain text.\nNot a PDF at all.\n", encoding="utf-8")
    inp = f"plain-text file renamed to .pdf: {pdf}"
    exc = expect_conversion_error(pdf, inp)
    _check_names_file(exc, pdf, inp)


def test_nonexistent_path(tmp_path):
    pdf = tmp_path / "src" / "missing.pdf"
    inp = f"path that does not exist: {pdf}"
    exc = expect_conversion_error(pdf, inp)
    _check_names_file(exc, pdf, inp)
    check_true(not pdf.exists(), inp, "file still absent", pdf.exists(), "file was created")


def test_directory_path(tmp_path):
    folder = tmp_path / "src" / "folder.pdf"
    folder.mkdir(parents=True)
    inp = f"path is a directory: {folder}"
    exc = expect_conversion_error(folder, inp)
    _check_names_file(exc, folder, inp)


@pytest.mark.parametrize(
    "permissions",
    [None, "print-only"],
    ids=["owner-pw-default-perms", "owner-pw-print-only"],
)
def test_owner_password_only_pdf_converts(tmp_path, permissions):
    pdf = tmp_path / "src" / "owner_only.pdf"
    pdf.parent.mkdir()
    doc = pymupdf.open()
    for lines in THREE_PAGES:
        _draw_lines(doc.new_page(), lines)
    kwargs = {"encryption": pymupdf.PDF_ENCRYPT_AES_256, "owner_pw": "owner-secret", "user_pw": ""}
    if permissions == "print-only":
        kwargs["permissions"] = pymupdf.PDF_PERM_PRINT
    doc.save(str(pdf), **kwargs)
    doc.close()
    probe = pymupdf.open(str(pdf))  # fixture sanity: encrypted, but no password needed
    assert probe.is_encrypted or probe.metadata.get("encryption"), "fixture not encrypted"
    assert not probe.needs_pass, "fixture unexpectedly needs a password"
    probe.close()
    inp = f"3-page PDF with owner password only (permissions={permissions}), lines={THREE_PAGES!r}"
    result = _convert_pdf()(pdf)
    check_eq(result.body, expected_body(THREE_PAGES), inp, "owner-only PDF must convert normally")
    check_eq(result.pages_without_text, (), inp, "pages_without_text mismatch")


def _uncompressed_xref_pdf_bytes(pages) -> bytes:
    """PDF bytes with a classic 'xref' table (no object/xref streams)."""
    doc = pymupdf.open()
    for lines in pages:
        _draw_lines(doc.new_page(), lines)
    data = doc.tobytes(garbage=0, deflate=False)
    doc.close()
    assert b"\nxref\n" in data and b"trailer" in data, "fixture: no classic xref table"
    return data


TRUNC_PAGES = [[f"Page {p} line {j} with several words" for j in range(5)] for p in (1, 2, 3)]


@pytest.mark.parametrize("fraction", [0.3, 0.5, 0.7])
def test_truncated_pdf(tmp_path, fraction):
    data = _uncompressed_xref_pdf_bytes(TRUNC_PAGES)
    cut = data[: int(len(data) * fraction)]
    # Fixture sanity: the truncation really damaged content (not only the
    # xref): PyMuPDF either fails to open it or cannot recover all text.
    intact_text = "".join(pg.get_text() for pg in pymupdf.open(stream=data, filetype="pdf"))
    try:
        damaged = pymupdf.open(stream=cut, filetype="pdf")
        damaged_text = "".join(pg.get_text() for pg in damaged)
    except Exception:
        damaged_text = None
    assert damaged_text != intact_text, f"fixture: cut at {fraction} left content intact"
    pdf = tmp_path / "src" / "truncated.pdf"
    pdf.parent.mkdir()
    pdf.write_bytes(cut)
    inp = f"3-page PDF truncated to {len(cut)} of {len(data)} bytes ({fraction:.0%}): {pdf}"
    exc = expect_conversion_error(pdf, inp)
    _check_names_file(exc, pdf, inp)


def _break_xref(data: bytes, how: str) -> bytes:
    x = data.rindex(b"\nxref\n")
    t = data.rindex(b"trailer")
    if how == "bogus-offsets":
        table = re.sub(rb"\d{10} 00000 n", b"0000000099 00000 n", data[x:t])
        return data[:x] + table + data[t:]
    if how == "bogus-startxref":
        out, n = re.subn(rb"startxref\s+\d+", b"startxref\n12", data)
        assert n == 1, "fixture: startxref not found"
        return out
    if how == "xref-table-removed":
        return data[:x] + b"\n" + data[t:]
    raise ValueError(how)


@pytest.mark.parametrize("how", ["bogus-offsets", "bogus-startxref", "xref-table-removed"])
def test_broken_xref_with_intact_content_converts(tmp_path, how):
    data = _break_xref(_uncompressed_xref_pdf_bytes(THREE_PAGES), how)
    pdf = tmp_path / "src" / "brokenxref.pdf"
    pdf.parent.mkdir()
    pdf.write_bytes(data)
    inp = f"3-page PDF with a broken xref table ({how}), content intact, lines={THREE_PAGES!r}"
    convert_pdf = _convert_pdf()
    try:
        result = convert_pdf(pdf)
    except Exception as exc:
        pytest.fail(_msg("broken-xref PDF raised", inp, "a normal conversion", f"{type(exc).__name__}: {exc}"))
    check_eq(result.body, expected_body(THREE_PAGES), inp, "body mismatch")
    check_eq(result.pages_without_text, (), inp, "pages_without_text mismatch")
    check_eq(result.model, "PyMuPDF " + pymupdf.VersionBind, inp, "model field")


# --------------------------------------------------------------------------
# Safety (D8, P-23): read-only on the source, nothing written next to it
# --------------------------------------------------------------------------


def test_source_unchanged_and_nothing_written(tmp_path):
    folder = tmp_path / "notes"
    pdf = make_pdf(folder / "report.pdf", THREE_PAGES + [[], {"image": True}])
    before = snapshot_dir(folder)
    raw_before = pdf.read_bytes()
    _convert_pdf()(pdf)
    inp = f"5-page PDF in otherwise empty folder {folder}"
    check_eq(pdf.read_bytes() == raw_before, True, inp, "source PDF bytes changed")
    check_eq(snapshot_dir(folder), before, inp, "folder contents changed")


@pytest.mark.parametrize(
    "name,data",
    [
        ("corrupt.pdf", b"%PDF-1.7\n" + bytes(range(256)) * 4),
        ("empty.pdf", b""),
        ("text.pdf", b"just some text\n"),
    ],
)
def test_nothing_written_on_error(tmp_path, name, data):
    folder = tmp_path / "notes"
    folder.mkdir()
    pdf = folder / name
    pdf.write_bytes(data)
    before = snapshot_dir(folder)
    inp = f"{name} ({len(data)} bytes) in folder {folder}"
    expect_conversion_error(pdf, inp)
    check_eq(snapshot_dir(folder), before, inp, "folder contents changed after error")


def test_encrypted_source_unchanged(tmp_path):
    folder = tmp_path / "notes"
    folder.mkdir()
    pdf = folder / "locked.pdf"
    doc = pymupdf.open()
    _draw_lines(doc.new_page(), ["Secret text that must not be read"])
    doc.save(str(pdf), encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="u", owner_pw="o")
    doc.close()
    before = snapshot_dir(folder)
    inp = f"encrypted PDF {pdf}"
    expect_conversion_error(pdf, inp)
    check_eq(snapshot_dir(folder), before, inp, "folder contents changed after error")


# --------------------------------------------------------------------------
# Typed object (common.md: strict, frozen, extra forbidden)
# --------------------------------------------------------------------------

VALID = {"body": "## Page 1\n\nHello\n", "model": "PyMuPDF 1.0.0", "pages_without_text": (1,)}


def test_converted_text_valid_construction():
    ConvertedText = _converted_text_cls()
    obj = ConvertedText(**VALID)
    check_eq(
        (obj.body, obj.model, obj.pages_without_text),
        (VALID["body"], VALID["model"], VALID["pages_without_text"]),
        f"ConvertedText(**{VALID!r})",
        "fields",
    )
    default = ConvertedText(body="x\n", model="m")
    check_eq(default.pages_without_text, (), "ConvertedText(body='x\\n', model='m')", "default")


@pytest.mark.parametrize("missing", ["body", "model"])
def test_converted_text_missing_field(missing):
    ConvertedText = _converted_text_cls()
    kwargs = {k: v for k, v in VALID.items() if k != missing}
    try:
        obj = ConvertedText(**kwargs)
    except pydantic.ValidationError:
        return
    pytest.fail(_msg("missing field accepted", f"ConvertedText(**{kwargs!r})", "ValidationError", obj))


@pytest.mark.parametrize(
    "field,value",
    [
        ("body", 1),
        ("body", b"## Page 1\n"),
        ("body", None),
        ("model", None),
        ("model", 1.26),
        ("pages_without_text", [1]),
        ("pages_without_text", ("1",)),
        ("pages_without_text", (1.0,)),
        ("pages_without_text", (True,)),
        ("pages_without_text", 1),
        ("pages_without_text", None),
    ],
)
def test_converted_text_wrong_type(field, value):
    ConvertedText = _converted_text_cls()
    kwargs = dict(VALID, **{field: value})
    try:
        obj = ConvertedText(**kwargs)
    except pydantic.ValidationError:
        return
    pytest.fail(_msg("wrong-typed field accepted", f"ConvertedText(**{kwargs!r})", "ValidationError", obj))


def test_converted_text_extra_field():
    ConvertedText = _converted_text_cls()
    kwargs = dict(VALID, page_count=1)
    try:
        obj = ConvertedText(**kwargs)
    except pydantic.ValidationError:
        return
    pytest.fail(_msg("extra field accepted", f"ConvertedText(**{kwargs!r})", "ValidationError", obj))


@pytest.mark.parametrize("field,value", [("body", "changed"), ("model", "x"), ("pages_without_text", ())])
def test_converted_text_is_frozen(field, value):
    ConvertedText = _converted_text_cls()
    obj = ConvertedText(**VALID)
    try:
        setattr(obj, field, value)
    except (pydantic.ValidationError, TypeError, AttributeError):
        check_eq(getattr(obj, field), VALID[field], f"setattr(obj, {field!r}, {value!r})", "value changed")
        return
    pytest.fail(_msg("assignment allowed", f"setattr(obj, {field!r}, {value!r})", "an exception", obj))


def test_converter_result_is_frozen(tmp_path):
    pdf = make_pdf(tmp_path / "src" / "frozen.pdf", ONE_PAGE)
    result = _convert_pdf()(pdf)
    original = result.body
    try:
        result.body = "tampered"
    except (pydantic.ValidationError, TypeError, AttributeError):
        check_eq(result.body, original, "convert_pdf result; set .body", "value changed")
        return
    pytest.fail(_msg("assignment allowed", "convert_pdf result; set .body", "an exception", result))


# --------------------------------------------------------------------------
# Larger document (no time limit: D36, D61)
# --------------------------------------------------------------------------


def test_two_hundred_pages(tmp_path):
    n = 200
    pages = [[f"Page {i} opening line of text", f"Closing line for page number {i}"] for i in range(1, n + 1)]
    pdf = make_pdf(tmp_path / "src" / "big.pdf", pages)
    inp = f"{n}-page PDF, page i lines = ['Page i opening line of text', 'Closing line for page number i']"
    result = _convert_pdf()(pdf)
    got = markers(result.body)
    check_eq(len(got), n, inp, "number of page markers")
    check_eq(got, [f"## Page {i}" for i in range(1, n + 1)], inp, "marker order")
    check_eq(result.pages_without_text, (), inp, "pages_without_text mismatch")
    check_eq(result.body, expected_body(pages), inp, "body mismatch")
    assert_clean_body(result.body, inp)

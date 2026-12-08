"""Tests for archivist.convert.pdf (docs/contracts/pdf.md). Fixtures are built under tmp_path."""

from pathlib import Path

import pydantic
import pymupdf
import pytest

from archivist.convert import ConvertedText
from archivist.convert.pdf import _normalise, convert_pdf
from archivist.errors import ConversionError

MODEL = f"PyMuPDF {pymupdf.VersionBind}"
LONG1 = "The quest giver was an old man named Grimble."
LONG2 = "Page two talks about the ruined tower in the north."


def make_pdf(path: Path, pages: list[list[str]], **save_kwargs) -> Path:
    """Write a PDF with one page per entry; each entry is a list of text lines."""
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page()
        for i, line in enumerate(lines):
            page.insert_text((72, 72 + 20 * i), line)
    doc.save(path, **save_kwargs)
    doc.close()
    return path


def snapshot(folder: Path) -> dict[str, bytes]:
    return {str(p): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def test_two_pages_exact_body(tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", [[LONG1], [LONG2, "Second line."]])
    result = convert_pdf(pdf)
    assert isinstance(result, ConvertedText)
    expected = f"## Page 1\n\n{LONG1}\n\n## Page 2\n\n{LONG2}\nSecond line.\n"
    assert result.body == expected, (expected, result.body)
    assert result.model == MODEL
    assert result.pages_without_text == ()


def test_accepts_str_and_pathlike(tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", [[LONG1]])
    assert convert_pdf(str(pdf)) == convert_pdf(pdf)


def test_pages_without_text(tmp_path):
    pdf = make_pdf(
        tmp_path / "a.pdf",
        [[LONG1], [], ["x" * 19], [" ".join("y" * 20)], [LONG2]],
    )
    result = convert_pdf(pdf)
    assert result.pages_without_text == (2, 3), result.pages_without_text
    assert result.body == (
        f"## Page 1\n\n{LONG1}\n\n"
        "## Page 2\n\n"
        f"## Page 3\n\n{'x' * 19}\n\n"
        f"## Page 4\n\n{' '.join('y' * 20)}\n\n"
        f"## Page 5\n\n{LONG2}\n"
    ), result.body


def test_all_pages_blank(tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", [[], []])
    result = convert_pdf(pdf)
    assert result.body == "## Page 1\n\n## Page 2\n", repr(result.body)
    assert result.pages_without_text == (1, 2)


def test_reading_order_is_top_to_bottom(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 300), "Lower line written first in the stream.")
    page.insert_text((72, 100), "Upper line written second in the stream.")
    doc.save(tmp_path / "a.pdf")
    body = convert_pdf(tmp_path / "a.pdf").body
    assert body.index("Upper") < body.index("Lower"), body


def test_ligatures_expanded(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_htmlbox(pymupdf.Rect(72, 72, 500, 300), "<p>official fluffy fish</p>")
    doc.save(tmp_path / "a.pdf")
    # Sanity check: the fixture really contains ligature glyphs.
    with pymupdf.open(tmp_path / "a.pdf") as check:
        assert "\ufb01" in check[0].get_text()
    body = convert_pdf(tmp_path / "a.pdf").body
    assert "official fluffy fish" in body, body
    assert not any("\ufb00" <= ch <= "\ufb06" for ch in body), body


def test_nfc(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_htmlbox(
        pymupdf.Rect(72, 72, 500, 300), "<p>Cafe\u0301 au lait and cre\u0300me brulee</p>"
    )
    doc.save(tmp_path / "a.pdf")
    body = convert_pdf(tmp_path / "a.pdf").body
    assert "Caf\u00e9" in body and "cr\u00e8me" in body, ascii(body)


def test_deterministic(tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", [[LONG1], [], [LONG2]])
    assert convert_pdf(pdf) == convert_pdf(pdf)


def test_writes_no_files(tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", [[LONG1], [LONG2]])
    before = snapshot(tmp_path)
    convert_pdf(pdf)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("a  \r\nb\t\rc", "a\nb\nc"),
        ("a\fb\x00c", "abc"),
        ("\n  \n\na\n\n\n   \n\nb\n\n", "a\n\nb"),
        ("  indented\nnot-re-flow-\ned", "  indented\nnot-re-flow-\ned"),
        ("e\u0301", "\u00e9"),
        ("", ""),
    ],
)
def test_normalise(raw, expected):
    assert _normalise(raw) == expected, (raw, expected, _normalise(raw))


# --- errors -----------------------------------------------------------------


def assert_conversion_error(path):
    with pytest.raises(ConversionError) as info:
        convert_pdf(path)
    assert Path(path).name in str(info.value), str(info.value)


def test_password_protected(tmp_path):
    pdf = make_pdf(
        tmp_path / "secret.pdf",
        [[LONG1]],
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="user",
        owner_pw="owner",
    )
    assert_conversion_error(pdf)


def test_garbage_with_pdf_header(tmp_path):
    path = tmp_path / "garbage.pdf"
    path.write_bytes(b"%PDF-1.7\n" + bytes(range(256)) * 4)
    assert_conversion_error(path)


def test_truncated(tmp_path):
    good = make_pdf(tmp_path / "good.pdf", [[LONG1], [LONG2]])
    data = good.read_bytes()
    for cut in (len(data) // 2, 40):
        path = tmp_path / f"truncated{cut}.pdf"
        path.write_bytes(data[:cut])
        assert_conversion_error(path)


def test_damaged_xref_but_complete_content_is_accepted(tmp_path):
    data = make_pdf(tmp_path / "good.pdf", [[LONG1]]).read_bytes()
    cut = data.rfind(b"startxref")
    path = tmp_path / "badxref.pdf"
    path.write_bytes(data[:cut] + b"startxref\n12\n%%EOF\n")
    assert convert_pdf(path).body == f"## Page 1\n\n{LONG1}\n"


def test_not_a_pdf(tmp_path):
    text = tmp_path / "notes.pdf"
    text.write_text("just some text, not a pdf\n")
    assert_conversion_error(text)
    png = tmp_path / "picture.png"
    pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 10, 10), 0).save(png)
    assert_conversion_error(png)


def test_empty_file(tmp_path):
    path = tmp_path / "empty.pdf"
    path.write_bytes(b"")
    assert_conversion_error(path)


def test_zero_pages(tmp_path):
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [] /Count 0 >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    path = tmp_path / "zero.pdf"
    path.write_bytes(bytes(out))
    assert_conversion_error(path)


def test_missing_file_and_directory(tmp_path):
    assert_conversion_error(tmp_path / "missing.pdf")
    folder = tmp_path / "folder.pdf"
    folder.mkdir()
    assert_conversion_error(folder)


# --- typed object -------------------------------------------------------------


def test_converted_text_is_strict_and_frozen():
    ok = ConvertedText(body="## Page 1\n", model=MODEL)
    assert ok.pages_without_text == ()
    with pytest.raises(pydantic.ValidationError):
        ConvertedText(body="x", model=MODEL, extra=1)
    with pytest.raises(pydantic.ValidationError):
        ConvertedText(body="x")
    with pytest.raises(pydantic.ValidationError):
        ConvertedText(body="x", model=MODEL, pages_without_text=[1])
    with pytest.raises(pydantic.ValidationError):
        ConvertedText(body="x", model=MODEL, pages_without_text=("1",))
    with pytest.raises(pydantic.ValidationError):
        ok.body = "changed"

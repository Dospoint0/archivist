"""Contract tests for raster and scanned PDF conversion, using a fake vision handle."""

from collections.abc import Sequence
from pathlib import Path

import pymupdf
import pytest
from PIL import Image
from pydantic import ValidationError

from archivist.convert import ConvertedText
from archivist.convert.image import VisionResult, convert_image, fill_scanned_pages
from archivist.convert.pdf import _LOCK, convert_pdf
from archivist.errors import ConversionError


class FakeVision:
    model_id = "fake-vision"

    def __init__(self, *results: VisionResult | Exception):
        self.results = iter(results)
        self.inputs: list[tuple[str, tuple[int, int], tuple[int, ...]]] = []
        self.images: list[Image.Image] = []

    def transcribe(self, image: Image.Image) -> VisionResult:
        assert _LOCK.acquire(blocking=False), "PDF lock was held during model inference"
        _LOCK.release()
        # The preceding frame must be closed before another reaches the model.
        if self.images:
            assert_closed(self.images[-1])
        self.images.append(image)
        self.inputs.append((image.mode, image.size, image.getpixel((0, 0))))
        result = next(self.results)
        if isinstance(result, Exception):
            raise result
        return result


def assert_closed(image: Image.Image) -> None:
    with pytest.raises(ValueError, match="closed"):
        image.getpixel((0, 0))


def make_pdf(path: Path, pages: Sequence[str], **save_options) -> Path:
    with pymupdf.open() as doc:
        for n, text in enumerate(pages, 1):
            page = doc.new_page(width=72 * n, height=72)
            if text:
                page.insert_text((5, 20), text, fontsize=7)
        doc.save(path, **save_options)
    return path


def test_transparency_and_transcript_cleanup(tmp_path):
    path = tmp_path / "alpha.PNG"
    with Image.new("RGBA", (2, 1), (255, 0, 0, 128)) as image:
        image.save(path)
    before = path.read_bytes()
    model = FakeVision(
        VisionResult(text="\r \t\r\n  # Heading  \r\n\n\rx\t\r\n  \r", description="Unused")
    )

    result = convert_image(str(path), model)

    assert model.inputs == [("RGB", (2, 1), (255, 127, 127))]
    assert result == ConvertedText(body="  # Heading  \n\n\nx\t\n", model="fake-vision")
    assert_closed(model.images[0])
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == before


def test_palette_transparency_and_first_frame(tmp_path):
    path = tmp_path / "animation.gif"
    with Image.new("P", (2, 3), 0) as first, Image.new("P", (2, 3), 1) as second:
        for image in (first, second):
            image.putpalette([255, 0, 0, 0, 128, 0] + [0] * 762)
        first.save(path, save_all=True, append_images=[second], transparency=0)
    model = FakeVision(VisionResult(text="\t\n", description=" A\n small\t drawing. "))

    result = convert_image(path, model)

    assert model.inputs == [("RGB", (2, 3), (255, 255, 255))]
    assert result.body == "## Description\n\nA small drawing.\n"


def test_exif_orientation(tmp_path):
    path = tmp_path / "rotated.jpg"
    with Image.new("RGB", (16, 24), "red") as image:
        image.paste((0, 0, 255), (0, 16, 16, 24))
        exif = image.getexif()
        exif[274] = 6  # 90 degrees clockwise; original bottom-left is now top-left.
        image.save(path, exif=exif)
    model = FakeVision(VisionResult(text="ok"))

    convert_image(path, model)

    mode, size, (red, green, blue) = model.inputs[0]
    assert mode == "RGB" and size == (24, 16)
    assert red < 10 and green < 10 and blue > 245


@pytest.mark.parametrize("suffix", [".heic", ".heif", ".png"])
def test_unsupported_or_broken_input(tmp_path, suffix):
    path = tmp_path / f"broken{suffix}"
    if suffix == ".png":
        path.write_bytes(b"not a PNG")
    else:
        with Image.new("RGB", (1, 1)) as image:
            image.save(path, format="PNG")
    model = FakeVision()

    with pytest.raises(ConversionError, match=path.name):
        convert_image(path, model)
    assert model.inputs == []


def test_blank_and_failed_inference_close_the_image(tmp_path):
    path = tmp_path / "blank.bmp"
    with Image.new("RGB", (2, 1)) as image:
        image.save(path)
    blank = FakeVision(VisionResult(text=" ", description="\n\t"))
    failed = FakeVision(RuntimeError("inference failed"))

    with pytest.raises(ConversionError, match=path.name):
        convert_image(path, blank)
    with pytest.raises(RuntimeError, match="inference failed"):
        convert_image(path, failed)
    assert_closed(blank.images[0])
    assert_closed(failed.images[0])


def test_vision_result_is_strict_frozen_and_forbids_extra_fields():
    for fields in ({}, {"text": 10}, {"text": "ok", "unknown": 1}):
        with pytest.raises(ValidationError):
            VisionResult(**fields)
    with pytest.raises(ValidationError):
        VisionResult(text="ok").text = "different"


def test_fill_renders_only_requested_pages_in_ascending_order(tmp_path):
    original_line = "Typed content stays exactly the same."
    path = make_pdf(tmp_path / "mixed.pdf", ["x", original_line, ""])
    original = convert_pdf(path)
    assert original.pages_without_text == (1, 3)
    text = ConvertedText(body=original.body, model=original.model, pages_without_text=(3, 1))
    before = path.read_bytes()
    model = FakeVision(
        VisionResult(text="Page one\r\n\r\n## Page 3\r\n\r\nThis is a literal heading."),
        VisionResult(text="", description=" Third page scene. "),
    )

    result = fill_scanned_pages(path, text, model, dpi=36)

    assert model.inputs == [
        ("RGB", (36, 36), (255, 255, 255)),
        ("RGB", (108, 36), (255, 255, 255)),
    ]
    assert result == ConvertedText(
        body=(
            "## Page 1\n\nPage one\n\n## Page 3\n\nThis is a literal heading.\n\n"
            f"## Page 2\n\n{original_line}\n\n"
            "## Page 3\n\n## Description\n\nThird page scene.\n"
        ),
        model=f"{original.model} + fake-vision",
    )
    assert_closed(model.images[-1])
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == before


def test_unrelated_inner_page_like_headings_are_preserved(tmp_path):
    path = make_pdf(tmp_path / "nested.pdf", ["", "", ""])
    text = ConvertedText(
        body=(
            "## Page 1\n\n## Page 3\n\nThis is inner text in page one.\n\n"
            "## Page 40\n\nAlso inner text.\n\n"
            "## Page 2\n\n## Page 3\n\nLast page text.\n\n## Page 2\n\nInner text.\n"
        ),
        model="original",
        pages_without_text=(2,),
    )
    model = FakeVision(VisionResult(text="New text"))

    result = fill_scanned_pages(path, text, model, dpi=72)

    assert result.body == text.body.replace(
        "## Page 2\n\n## Page 3", "## Page 2\n\nNew text\n\n## Page 3"
    )
    assert len(model.inputs) == 1


@pytest.mark.parametrize("typed_page", [1, 2])
def test_pdf_extraction_disambiguates_duplicate_physical_heading(tmp_path, typed_page):
    path = tmp_path / "literal-marker.pdf"
    lines = ("Unchanged typed page introduction.", "## Page 2", "Still on the typed page.")
    with pymupdf.open() as doc:
        doc.new_page()
        doc.new_page()
        page = doc[typed_page - 1]
        for y, line in zip((20, 45, 70), lines, strict=True):
            page.insert_text((20, y), line, fontsize=10)
        doc.save(path)
    scanned_page = 3 - typed_page
    sections = ["## Page 1", "## Page 2"]
    sections[typed_page - 1] += "\n\n" + "\n\n".join(lines)
    original = convert_pdf(path)
    assert original.body == "\n\n".join(sections) + "\n"
    assert original.pages_without_text == (scanned_page,)
    model = FakeVision(VisionResult(text="New transcription."))

    result = fill_scanned_pages(path, original, model, dpi=36)

    sections[scanned_page - 1] += "\n\nNew transcription."
    assert result.body == "\n\n".join(sections) + "\n"
    assert len(model.inputs) == 1


def test_noop_does_not_read_path_or_validate_dpi(tmp_path):
    text = ConvertedText(body="Markdown\n", model="original")
    model = FakeVision()
    assert fill_scanned_pages(tmp_path / "missing.pdf", text, model, dpi=0) is text
    assert model.inputs == []


@pytest.mark.parametrize("dpi", [0, -1, True, 72.0, "72"])
def test_bad_dpi(tmp_path, dpi):
    path = tmp_path / "unopened.pdf"
    text = ConvertedText(body="## Page 1\n", model="original", pages_without_text=(1,))
    with pytest.raises(ConversionError, match="DPI.*unopened.pdf"):
        fill_scanned_pages(path, text, FakeVision(), dpi=dpi)


@pytest.mark.parametrize(
    ("pages", "body"),
    [
        ((0,), "## Page 1\n\n## Page 2\n"),
        ((1, 1), "## Page 1\n\n## Page 2\n"),
        ((3,), "## Page 1\n\n## Page 2\n"),
        ((1,), "## Page 2\n\n## Page 1\n"),
        ((1,), "## Page 1\n"),
        ((1,), "## Page 1\n## Page 2\n"),
        ((1,), "## Page 1\n\n## Page 2\n\nLiteral heading?\n\n## Page 2\n"),
    ],
)
def test_bad_page_list_or_body_fails_before_inference(tmp_path, pages, body):
    path = make_pdf(tmp_path / "invalid.pdf", ["", ""])
    text = ConvertedText(body=body, model="original", pages_without_text=pages)
    model = FakeVision()

    with pytest.raises(ConversionError, match=path.name):
        fill_scanned_pages(path, text, model, dpi=72)
    assert model.inputs == []


def test_unreadable_pdfs(tmp_path):
    missing = tmp_path / "missing.pdf"
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.7\ntruncated")
    protected = make_pdf(
        tmp_path / "protected.pdf", [""], encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="password", owner_pw="owner",
    )
    text = ConvertedText(body="## Page 1\n", model="original", pages_without_text=(1,))
    model = FakeVision()
    for path in (missing, broken, protected):
        with pytest.raises(ConversionError, match=path.name):
            fill_scanned_pages(path, text, model, dpi=72)
    assert model.inputs == []


def test_broken_image_resource_in_unrepaired_pdf_never_reaches_model(tmp_path):
    path = tmp_path / "broken-image.pdf"
    with pymupdf.open() as doc:
        doc.new_page(width=72, height=72)
        page = doc.new_page(width=72, height=72)
        pix = pymupdf.Pixmap(pymupdf.csRGB, 2, 2, b"\xff\x00\x00" * 4, False)
        xref = page.insert_image(page.rect, pixmap=pix)
        doc.update_stream(xref, b"not a JPEG")
        doc.xref_set_key(xref, "Filter", "/DCTDecode")
        doc.save(path)
    with pymupdf.open(path) as doc:
        assert not doc.is_repaired
    original = convert_pdf(path)
    assert original.pages_without_text == (1, 2)
    model = FakeVision(VisionResult(text="First page"), VisionResult(text="Degraded"))

    with pytest.raises(ConversionError, match=r"Cannot render PDF .*broken-image\.pdf.*, page 2"):
        fill_scanned_pages(path, original, model, dpi=72)

    assert len(model.inputs) == 1
    assert_closed(model.images[0])
    with _LOCK:
        assert not pymupdf.TOOLS.mupdf_warnings(reset=True)


def test_failed_second_transcription_does_not_publish_a_partial_result(tmp_path):
    path = make_pdf(tmp_path / "failed.pdf", ["", ""])
    original = convert_pdf(path)
    model = FakeVision(VisionResult(text="First success"), VisionResult(text=" "))

    with pytest.raises(ConversionError, match="failed.pdf, page 2"):
        fill_scanned_pages(path, original, model, dpi=72)
    assert len(model.inputs) == 2
    assert_closed(model.images[-1])
    assert original == convert_pdf(path)

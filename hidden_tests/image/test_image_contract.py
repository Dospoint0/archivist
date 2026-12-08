"""D46: exercise conversion mechanics, not a real model's OCR quality."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pymupdf
import pytest
from PIL import Image
from pydantic import ValidationError

from archivist.convert import ConvertedText
from archivist.convert.image import VisionResult, convert_image, fill_scanned_pages
from archivist.errors import ConversionError


@dataclass(frozen=True)
class SeenImage:
    mode: str
    size: tuple[int, int]
    samples: tuple[Any, ...]


class FakeVision:
    model_id = "fixture-vision-v1"

    def __init__(self, *results: VisionResult) -> None:
        self.results = results
        self.calls: list[SeenImage] = []

    def transcribe(self, image: Image.Image) -> VisionResult:
        width, height = image.size
        locations = ((0, 0), (width // 2, height // 2), (width - 1, height - 1))
        index = len(self.calls)
        self.calls.append(SeenImage(image.mode, image.size, tuple(map(image.getpixel, locations))))
        if index < len(self.results):
            return self.results[index]
        return VisionResult(text="unexpected extra model call")


def expect(input_: object, expected: object, actual: object) -> None:
    assert actual == expected, f"input={input_!r}\nexpected={expected!r}\nactual={actual!r}"


def expect_error(
    input_: object,
    operation: Callable[[], object],
    kind: type[Exception] = ConversionError,
    *,
    filename: str | None = None,
) -> None:
    expected = kind.__name__ if filename is None else f"{kind.__name__} naming {filename!r}"
    try:
        result = operation()
    except Exception as exc:
        assert isinstance(exc, kind) and (filename is None or filename in str(exc)), (
            f"input={input_!r}\nexpected={expected}\nactual={type(exc).__name__}: {exc}"
        )
    else:
        pytest.fail(f"input={input_!r}\nexpected={expected}\nactual=returned {result!r}")


@pytest.fixture
def fixtures_dir() -> Iterator[Path]:
    root = Path(__file__).resolve().parents[2] / "tests" / "tmp"
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="image-contract-", dir=root) as folder:
        yield Path(folder)


def snapshot(folder: Path) -> dict[str, object]:
    entries: dict[str, object] = {}
    for path in folder.rglob("*"):
        stat = path.stat()
        content = sha256(path.read_bytes()).hexdigest() if path.is_file() else "directory"
        entries[path.relative_to(folder).as_posix()] = (content, stat.st_ino, stat.st_mtime_ns)
    return entries


@pytest.fixture
def alpha_png(fixtures_dir: Path) -> Path:
    path = fixtures_dir / "alpha.png"
    with Image.new("RGBA", (3, 1)) as image:
        image.putdata([(1, 2, 3, 0), (255, 0, 0, 128), (0, 20, 70, 255)])
        image.save(path)
    return path


def test_png_transcript_is_markdown_and_alpha_is_composited_on_white(alpha_png: Path) -> None:
    result = VisionResult(
        text="\r\n\t\r\n## Notes\r- café  \r\n\r\n    code\r\n\r\n",
        description="Must not appear when there is text.",
    )
    model = FakeVision(result)
    before = snapshot(alpha_png.parent)
    converted = convert_image(alpha_png, model)

    expect((alpha_png.name, result), ConvertedText(
        body="## Notes\n- café  \n\n    code\n", model=model.model_id,
    ), converted)
    expect(alpha_png.name, [SeenImage("RGB", (3, 1), (
        (255, 255, 255), (255, 127, 127), (0, 20, 70),
    ))], model.calls)
    expect((alpha_png.name, "files after conversion"), before, snapshot(alpha_png.parent))


def test_exif_orientation_rotates_jpeg_pixels_before_inference(fixtures_dir: Path) -> None:
    path = fixtures_dir / "rotate.jpg"
    with Image.new("RGB", (24, 12), (255, 0, 0)) as image:
        image.paste((0, 0, 255), (12, 0, 24, 12))
        exif = Image.Exif()
        exif[274] = 6  # Display by rotating the stored pixels 90° clockwise.
        image.save(path, exif=exif, quality=100, subsampling=0)

    model = FakeVision(VisionResult(text="seen"))
    before = snapshot(path.parent)
    converted = convert_image(str(path), model)
    expect(path.name, ConvertedText(body="seen\n", model=model.model_id), converted)
    expect(path.name, [("RGB", (12, 24))], [(call.mode, call.size) for call in model.calls])
    samples = model.calls[0].samples
    # JPEG is lossy: distinguish red and blue by the dominant channels.
    colors = tuple(tuple(255 if channel >= 128 else 0 for channel in rgb) for rgb in samples)
    expect((path.name, "orientation=6", samples), ((255, 0, 0), (0, 0, 255), (0, 0, 255)), colors)
    expect((path.name, "files after conversion"), before, snapshot(path.parent))


def test_animated_png_uses_only_first_frame(fixtures_dir: Path) -> None:
    path = fixtures_dir / "animated.png"
    first = (40, 80, 120)
    with Image.new("RGB", (10, 6), first) as cover, Image.new("RGB", (10, 6), "red") as later:
        cover.save(path, save_all=True, append_images=[later], duration=100, loop=0)
    with Image.open(path) as fixture:
        expect(path.name, 2, fixture.n_frames)

    model = FakeVision(VisionResult(text="first frame"))
    converted = convert_image(path, model)
    expect(path.name, ConvertedText(body="first frame\n", model=model.model_id), converted)
    expect(path.name, [SeenImage("RGB", (10, 6), (first,) * 3)], model.calls)


def test_image_without_text_uses_one_description_paragraph(alpha_png: Path) -> None:
    result = VisionResult(text="\r\n\t  ", description="  A\tred   sign\r\n\n on snow.  ")
    model = FakeVision(result)
    converted = convert_image(alpha_png, model)
    expect((alpha_png.name, result), ConvertedText(
        body="## Description\n\nA red sign on snow.\n", model=model.model_id,
    ), converted)
    expect(alpha_png.name, 1, len(model.calls))


@pytest.mark.parametrize("response", [VisionResult(text=""), VisionResult(text=" \n", description="\t ")])
def test_image_with_blank_model_output_raises_without_writes(alpha_png: Path, response: VisionResult) -> None:
    model = FakeVision(response)
    before = snapshot(alpha_png.parent)
    expect_error((alpha_png.name, response), lambda: convert_image(alpha_png, model))
    expect((alpha_png.name, response), 1, len(model.calls))
    expect((alpha_png.name, "files after failed conversion"), before, snapshot(alpha_png.parent))


@pytest.mark.parametrize("kind", ["corrupt", "missing", "directory", "heic"])
def test_unreadable_or_unsupported_image_names_file_and_never_calls_model(fixtures_dir: Path, kind: str) -> None:
    suffix = ".heic" if kind == "heic" else ".png"
    path = fixtures_dir / (kind + suffix)
    if kind == "corrupt":
        path.write_bytes(b"\x89PNG\r\n\x1a\ntruncated!")
    elif kind == "directory":
        path.mkdir()
    elif kind == "heic":
        path.write_bytes(b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic")
    model = FakeVision()
    before = snapshot(fixtures_dir)
    expect_error(path.name, lambda: convert_image(path, model), filename=path.name)
    expect(path.name, [], model.calls)
    expect((path.name, "files after failed conversion"), before, snapshot(fixtures_dir))


@pytest.mark.parametrize("fields", [{}, {"text": 1}, {"text": "x", "description": None}, {"text": "x", "extra": "y"}])
def test_vision_result_rejects_missing_wrong_type_and_extra_fields(fields: dict[str, object]) -> None:
    expect_error(fields, lambda: VisionResult(**fields), ValidationError)


def test_vision_result_is_frozen() -> None:
    result = VisionResult(text="original")
    expect_error((result, "text=changed"), lambda: setattr(result, "text", "changed"), ValidationError)


@pytest.fixture
def mixed_pdf(fixtures_dir: Path) -> Path:
    path = fixtures_dir / "mixed.pdf"
    sizes = [(60, 40), (72, 36), (80, 42), (36, 72), (64, 44)]
    with BytesIO() as buffer, Image.new("RGB", (4, 4), (40, 80, 120)) as raster:
        raster.save(buffer, format="PNG")
        png = buffer.getvalue()
    with pymupdf.open() as doc:
        for number, (width, height) in enumerate(sizes, start=1):
            page = doc.new_page(width=width, height=height)
            if number in (2, 4):
                page.insert_image(page.rect, stream=png, keep_proportion=False)
            else:
                page.insert_text((2, 12), f"Typed text from physical page {number}", fontsize=4)
        doc.save(path)
    return path


TYPED_FIRST = "## Page 1\n\nTyped text from physical page 1"
TYPED_MIDDLE = "## Page 3\n\nTyped text from physical page 3\n\n## Page 42\n\nAn inner heading"
TYPED_LAST = "## Page 5\n\nTyped text from physical page 5"
MIXED_BODY = "\n\n".join((TYPED_FIRST, "## Page 2\n\nstub", TYPED_MIDDLE, "## Page 4", TYPED_LAST)) + "\n"
MIXED_TEXT = ConvertedText(body=MIXED_BODY, model="fixture-text-v1", pages_without_text=(2, 4))


def test_fill_updates_only_target_sections_in_physical_order(mixed_pdf: Path) -> None:
    model = FakeVision(
        VisionResult(text="\r\nScan two  \r\n\r\n## Page 4\rInner heading from scan two.\r\n"),
        VisionResult(text="\t", description="A   fold\n in the paper."),
    )
    before = snapshot(mixed_pdf.parent)
    filled = fill_scanned_pages(mixed_pdf, MIXED_TEXT, model, dpi=144)

    expected_body = "\n\n".join((
        TYPED_FIRST,
        "## Page 2\n\nScan two  \n\n## Page 4\nInner heading from scan two.",
        TYPED_MIDDLE,
        "## Page 4\n\n## Description\n\nA fold in the paper.",
        TYPED_LAST,
    )) + "\n"
    expect((mixed_pdf.name, MIXED_TEXT, model.results, 144), ConvertedText(
        body=expected_body, model=f"{MIXED_TEXT.model} + {model.model_id}", pages_without_text=(),
    ), filled)
    expect((mixed_pdf.name, MIXED_TEXT.pages_without_text, 144), [
        ("RGB", (144, 72)), ("RGB", (72, 144)),
    ], [(call.mode, call.size) for call in model.calls])
    expect((mixed_pdf.name, "files after filling"), before, snapshot(mixed_pdf.parent))


def test_fill_with_no_targets_is_noop_even_without_source(fixtures_dir: Path) -> None:
    path = fixtures_dir / "not-needed.pdf"
    text = ConvertedText(body="## Page 1\n\nExisting text\n", model="fixture-text-v1")
    model = FakeVision()
    before = snapshot(fixtures_dir)
    expect((path.name, text, 0), text, fill_scanned_pages(path, text, model, dpi=0))
    expect((path.name, text.pages_without_text), [], model.calls)
    expect((path.name, "files after no-op"), before, snapshot(fixtures_dir))


@pytest.mark.parametrize("dpi", [0, -72, 72.5, "72", True])
def test_fill_rejects_invalid_dpi_without_model_calls(mixed_pdf: Path, dpi: Any) -> None:
    model = FakeVision()
    expect_error((mixed_pdf.name, dpi), lambda: fill_scanned_pages(mixed_pdf, MIXED_TEXT, model, dpi=dpi))
    expect((mixed_pdf.name, dpi), [], model.calls)


@pytest.mark.parametrize(
    ("pages", "body"),
    [
        pytest.param((0, 2), MIXED_BODY, id="zero-page"),
        pytest.param((-1,), MIXED_BODY, id="negative-page"),
        pytest.param((2, 2), MIXED_BODY, id="duplicate-page"),
        pytest.param((2, 6), MIXED_BODY + "\n## Page 6\n", id="beyond-end-of-pdf"),
        pytest.param((2, 4), MIXED_BODY.replace("## Page 2\n\n", ""), id="missing-target-marker"),
        pytest.param((2, 4), MIXED_BODY.replace("\n\n" + TYPED_LAST, ""), id="missing-untargeted-marker"),
    ],
)
def test_fill_rejects_inconsistent_page_inputs(mixed_pdf: Path, pages: tuple[int, ...], body: str) -> None:
    text = ConvertedText(body=body, model=MIXED_TEXT.model, pages_without_text=pages)
    model = FakeVision(VisionResult(text="would fill"), VisionResult(text="would also fill"))
    before = snapshot(mixed_pdf.parent)
    expect_error((mixed_pdf.name, text), lambda: fill_scanned_pages(mixed_pdf, text, model, dpi=72))
    expect((mixed_pdf.name, text, "files after failed fill"), before, snapshot(mixed_pdf.parent))


@pytest.mark.parametrize("kind", ["missing", "corrupt", "password-protected"])
def test_fill_rejects_unreadable_pdf(fixtures_dir: Path, kind: str) -> None:
    path = fixtures_dir / (kind + ".pdf")
    if kind == "corrupt":
        path.write_bytes(b"%PDF-1.7\nnot a PDF document\n")
    elif kind == "password-protected":
        with pymupdf.open() as doc:
            doc.new_page()
            doc.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256,
                     owner_pw="fixture-owner", user_pw="fixture-reader")
    text = ConvertedText(body="## Page 1\n", model="fixture-text-v1", pages_without_text=(1,))
    model = FakeVision()
    before = snapshot(fixtures_dir)
    expect_error(path.name, lambda: fill_scanned_pages(path, text, model, dpi=72))
    expect(path.name, [], model.calls)
    expect((path.name, "files after failed fill"), before, snapshot(fixtures_dir))


def test_fill_does_not_return_partial_result_when_second_transcript_is_blank(mixed_pdf: Path) -> None:
    model = FakeVision(VisionResult(text="first success"), VisionResult(text=" \n", description="\t"))
    original = MIXED_TEXT.model_copy(deep=True)
    before = snapshot(mixed_pdf.parent)
    expect_error((mixed_pdf.name, original, model.results),
                 lambda: fill_scanned_pages(mixed_pdf, MIXED_TEXT, model, dpi=72))
    expect((mixed_pdf.name, "calls before failure"), [(72, 36), (36, 72)], [call.size for call in model.calls])
    expect((mixed_pdf.name, "original input after failure"), original, MIXED_TEXT)
    expect((mixed_pdf.name, "files after failed fill"), before, snapshot(mixed_pdf.parent))

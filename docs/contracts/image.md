# Image and scanned-PDF conversion

SPEC D10, D46, D67, D78–D79, D86–D87 and sweep S-1/S-2. Python `archivist.convert.image`, approved Pillow and PyMuPDF, stdlib and pydantic. Model is benchmark-selected (D67), injected here. This layer does not write files, download assets or load a model.

`ConvertedText` is public at `archivist.convert.ConvertedText`, with strict fields `body: str`, `model: str`, and `pages_without_text: tuple[int, ...] = ()`. Errors are `archivist.errors.ConversionError`.

```python
class VisionResult(BaseModel):  # common strict, frozen, extra forbidden
    text: str  # visible text transcribed, preserving Markdown/body line breaks
    description: str = ""  # short paragraph used only if `text` is blank

class VisionModel(Protocol):
    model_id: str
    def transcribe(self, image: PIL.Image.Image) -> VisionResult: ...

def convert_image(path: str | os.PathLike, model: VisionModel) -> ConvertedText: ...
def fill_scanned_pages(path: str | os.PathLike, text: ConvertedText, model: VisionModel, *, dpi: int) -> ConvertedText: ...
```

- P-77: Load raster images with Pillow; apply EXIF orientation; use only the first frame if animated/multi-frame; send an RGB image to the model (transparent pixels composite on white). HEIC unsupported; malformed/unreadable input raises `ConversionError` naming the file. Other format policy follows Scan. The converter makes one model call and closes image resources even on failure.
- P-78: Return transcript as Markdown, normalizing CRLF/CR and outer blank lines but leaving interior text untouched. When no visible text is returned, use `## Description\n\n<paragraph>\n` (collapse description whitespace); if both fields are blank, raise `ConversionError` instead of inventing content. Nonempty body ends in one LF, model field is `model.model_id`.
- P-79: `fill_scanned_pages` is a no-op when `text.pages_without_text` is empty. Otherwise require positive integer DPI; render only the listed 1-based physical pages in PyMuPDF, one at a time, as RGB. Make calls in ascending page order. Replace just those sections with the transcription (or description if no text); keep each `## Page N` marker and every non-replaced section's text intact, remove page IDs from `pages_without_text` on success, and use `<original model> + <vision model id>` as model field. Invalid or inconsistent page lists/body or unreadable PDF raises `ConversionError`; never return a partial update. PyMuPDF calls share the existing PDF conversion lock, but do not keep that lock over model inference. Treat actual page markers as the ordered physical page headings emitted by the text converter, not arbitrary inner headings in the transcription.
- P-80: VLM portability/runtime adapters and real benchmark are separate from the injected converter. Tests validate image-shaped input, page mapping and file safety with fixture raster images / synthetic PDF and fake `VisionModel`; no real handwriting-quality assertion per D46. Benchmark accuracy first, then speed, using only licensed models meeting 4 GB at actual measured usage.

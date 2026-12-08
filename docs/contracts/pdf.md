# PDF text converter — contract

Module: `archivist.convert.pdf` (Python, PyMuPDF; D62). Read docs/contracts/common.md first.
SPEC: D2, D10, D11, D38, D44, D62. Provisional items: P-18 to P-23 in PROGRESS.md. The page-marker format is pending owner review (PROGRESS.md, Q-PDF-1); build it as below.

## Typed objects (pydantic, per common.md; defined in `archivist/convert/__init__.py`)

```python
class ConvertedText(BaseModel):
    body: str                           # companion body: everything after the "# <title>" line
    model: str                          # value for the YAML `model` field
    pages_without_text: tuple[int, ...] = ()  # 1-based pages to hand to the image/scan converter
```

## Function

```python
def convert_pdf(path: str | os.PathLike) -> ConvertedText
```

## Behaviour
- **Pages and markers (P-18).** One section per physical page, 1-based, in order. Each starts with the heading `## Page N`, then a blank line, then the page's text. Sections are separated by one blank line. The body ends with exactly one `\n`.
- **Text (P-19).** The text-layer text PyMuPDF returns for the page in reading order (`page.get_text("text", sort=True)` or equivalent). Line endings normalised to LF, trailing whitespace stripped from each line, form feeds and NUL removed, runs of more than one blank line collapsed to one, leading and trailing blank lines of the page removed. No de-hyphenation or re-flowing. Unicode NFC. Ligatures expanded (PyMuPDF default flags).
- **Pages without a text layer (P-20).** A page with fewer than 20 non-whitespace characters is listed in `pages_without_text`. Its section keeps the marker and whatever text was found (possibly none: the marker followed by an empty line). Converting those pages is the image and scan converter's job.
- **Model field (P-21).** `"PyMuPDF <version>"`, using the installed `pymupdf.VersionBind`.
- **Errors (P-22).** An encrypted (password-protected), corrupt, empty (0 pages) or non-PDF file raises `archivist.errors.ConversionError` with a message naming the file. No file is written by this module at all (P-23): it only reads the PDF.
- Deterministic: the same PDF always gives the same `ConvertedText`.

## Libraries
`pymupdf` (AGPL-3.0, D62), pydantic, stdlib. Add `pymupdf` to `pyproject.toml` dependencies. If installing it pulls in heavy optional ML packages (e.g. onnxruntime) as hard requirements, stop and tell the lead. Any other dependency: stop and ask the lead.

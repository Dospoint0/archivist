# Common contract (all modules)

Written by the lead. SPEC.md wins on any conflict. Items marked P-n are provisional (see PROGRESS.md) and may change after owner review.

## Environment
- Python 3.12 only (D64), venv at `.venv/`. Install: `UV_CACHE_DIR=$PWD/.uv-cache uv pip install --python .venv/bin/python -e '.[test]'`. When building Rust, set `CARGO_HOME=$PWD/target/cargo-home` and `TMPDIR=$PWD/target/tmp` (the home dir is read-only).
- Typed objects are pydantic v2 models with `model_config = ConfigDict(strict=True, frozen=True, extra="forbid")` (D47, D51, P-1). A missing, extra or wrong-typed field raises `pydantic.ValidationError`. Sequence fields are tuples.
- Exceptions live in `archivist/errors.py`: `ArchivistError` (base), `ManifestError`, `StateError`, `ConversionError` (P-2). Typed-object validation errors are never caught.

## Paths (P-3)
Paths inside typed objects, the manifest and state files are relative to the notes root, use `/` separators, are Unicode NFC, keep their case, and have no leading `./`. The notes root itself is the empty string `""`. Lists of paths are sorted ascending (Python string order) without duplicates.

## Hashes (D52, P-4)
SHA-256 of the raw file bytes, written `sha256:` + 64 lowercase hex digits.

## Generated files (D11, D15, D54, D58, D60; layout P-5)
UTF-8 without BOM, LF line endings, exactly one trailing newline:

```
---
archivist: companion
source: report.pdf
source_hash: sha256:<64 hex>
model: PyMuPDF 1.26.5
generated: 2026-12-08T11:00:00Z
---
<!-- App-owned file. You may correct it; your corrections are kept, but the app may rewrite other parts. -->

# report.pdf

<body>
```

- `archivist:` is the marker that identifies an app-owned file; its value is the kind: `companion`, `entity`, `folder_summary`, `aliases`.
- `source` and `source_hash` appear only on single-source files (companions); `source` is relative to the companion's folder.
- `generated` is ISO 8601 UTC with seconds, `Z` suffix (P-6).
- The comment line holds the D58 warning text verbatim.
- The title line is `# <source file name>` for companions.
- Header, warning and title are added by one shared helper (`archivist.generated`, built after Scan, P-7). Converters return only the body and the model string.

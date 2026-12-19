# Archivist

A local notes assistant. The Python package is built with maturin and includes a
PyO3 Rust extension; the initial front end is a Typer CLI.

Use Python 3.12. In a development checkout, run `uv sync --extra test`, then
`.venv/bin/archivist --help` and `.venv/bin/python -m pytest`. The `uv` source
configuration selects the official llama-cpp-python CUDA 12.4 wheel. Loading
that wheel requires a compatible NVIDIA driver **and** CUDA 12 runtime libraries
(`libcudart.so.12` and `libcublas.so.12`); GPU visibility alone is not sufficient.

## Local setup

The pinned default targets Linux x86-64 with a compatible NVIDIA GPU and at least
4,000,000,000 free VRAM bytes. CPU retrieval and two CPU readers leave Qwen3.5
4B resident during questions. Full sync uses Qwen 2B for extraction and summaries,
Qwen 0.8B with a projector for images and scans, and faster-whisper small for audio.

```sh
.venv/bin/archivist probe
.venv/bin/archivist setup
.venv/bin/archivist sync /path/to/notes
.venv/bin/archivist ask /path/to/notes "Where did I put the spare keys?"
.venv/bin/archivist chat /path/to/notes
```

Setup shows a download plan before consent. A fresh store requires 20 files
(7,272,147,241 bytes). Set `ARCHIVIST_MODELS_DIR` to an absolute path for an
existing read-only store. Sync writes generated files in the notes folder.
Use chat to amortize model startup. Answers show checked indexed excerpts with
citations. Review [the selection study and complex-answer runbook](docs/research/no-switch.md)
for measured tradeoffs, limitations and the next experiment.

Avoid starting your own note filenames with `_`. Archivist uses that prefix
for generated note names and adds underscores when a name is already taken.

This project is licensed under AGPL-3.0-only.

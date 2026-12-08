# Archivist

A local notes assistant. The Python package is built with maturin and includes a
PyO3 Rust extension; the initial front end is a Typer CLI.

Use Python 3.12. In a development checkout, run `uv sync --extra test`, then
`.venv/bin/archivist --help` and `.venv/bin/python -m pytest`. The `uv` source
configuration selects the official llama-cpp-python CUDA 12.4 wheel. Loading
that wheel requires a compatible NVIDIA driver **and** CUDA 12 runtime libraries
(`libcudart.so.12` and `libcublas.so.12`); GPU visibility alone is not sufficient.

Avoid starting your own note filenames with `_`. Archivist uses that prefix
for generated note names and adds underscores when a name is already taken.

This project is licensed under AGPL-3.0-only.

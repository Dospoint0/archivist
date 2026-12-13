# Offline Engine/CLI integration

Run from the repository root with installed project dependencies:

```sh
scratch=$(mktemp -d "$PWD/tests/tmp/integration-run.XXXXXX")
TMPDIR="$scratch" XDG_CACHE_HOME="$scratch/cache" HF_HOME="$scratch/hf" \
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider \
  --basetemp="$scratch/pytest" -q hidden_tests/integration
```

The default cases take subsets of the fixed reference vault, with app-data and
vault copies under `tests/tmp/`. The text case copies chapter I of each book;
the synthetic mixed-media case copies chapter III of each book, replaces
chapter I with local PCM tones and fake speech output, and uses tiny text-layer
excerpts in place of chapter II. The real PyAV/PyMuPDF converters and txtai index
run with injected model doubles. No corresponding chapters are indexed twice.
These are system-interface tests, not corpus accuracy, WER, or GPU evidence.

The distinct LibriVox decode smoke test is skipped by default. To opt in, use
`scripts/prepare_evaluation_media.py --fetch-audio` to prepare
`tests/tmp/evaluation-media-mixed/` and set `ARCHIVIST_TEST_LIBRIVOX=1` when
running pytest. The test checks source size and published checksum before use;
it does not acquire media or infer real transcripts itself.

Open seam detail: P-99 requires resident ask group reuse in chat, but the
`ModelSet.ask()` contract does not specify one borrow per session versus one
borrow per question from a resident group. The test checks that a resident
fake is not closed/reloaded between turns and that the real index opens only
once; it deliberately does not prescribe context-entry count or claim physical
residency of an unfaked model.

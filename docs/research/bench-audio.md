# Local CUDA audio benchmark (D61, D63, D81–D85)

**Status: not measured; no default selected.** This slice adds the runner only. No model files, bounded fixture spans, CUDA fit, WER or timing results were produced. Unit tests use doubles and are not benchmark evidence.

## Prepare the same reference audio for both backends

- Lewis Carroll, *Alice's Adventures in Wonderland*: [LibriVox recording](https://librivox.org/alices-adventures-in-wonderland-by-lewis-carroll/) and [Project Gutenberg #11](https://www.gutenberg.org/ebooks/11).
- Andrew Lang, *The Gold of Fairnilee*: [LibriVox recording](https://librivox.org/the-gold-of-fairnilee-by-andrew-lang/) and [Project Gutenberg #21934](https://www.gutenberg.org/ebooks/21934).

These links identify sources, not selected spans. Follow each LibriVox catalog entry to a specific public-domain chapter track. Record the LibriVox project ID, exact track/archival file identifier and URL, and credited reader (for machine-readable IDs, see the [LibriVox API](https://librivox.org/api/info)). Verify the recording and text rights for your jurisdiction before redistributing clips. Match what the reader says to the linked text edition; if that edition differs, find the reading's actual source or choose another span. Before inspecting any recognizer output, choose complete passages bounded by audible pauses; exclude announcements and credits not present in the book. Use a local editor's waveform and listening to mark actual start (inclusive) and end (exclusive) positions in seconds from the original track. Export precisely that selection to WAV without time stretching or trimming words. Listen back to the clip and verify its exact first/last words and all spoken text against the reference. Record the text edition/revision, chapter and paragraph or line bounds, and opening/closing phrases so someone else can find the same span. Do not use ASR as the reference or edit references between candidates. Keep local assets under the repository; for a repeatable run, archive the manifest with SHA-256 hashes of the source tracks, exported clips and checkpoints (all files for checkpoint directories), plus the CUDA build details and repository revision.

## Manifest and invocation

The JSON object has `fixtures` and `candidates` arrays. Paths are local paths relative to the manifest's directory (absolute paths also work); the runner never downloads audio or checkpoints. Include at least one fixture from each book and one candidate for each backend. Each ID must be unique in its array. Put the fixed warm-up fixture first; the same fixture is also scored in the timed run. Use sufficiently long spans that NVML can observe CUDA work; a sample shorter than the telemetry window may not qualify.

This is a **template**, not a valid measurement manifest. Replace the `null` timestamps and all angle-bracket placeholders with verified values. Add more clips/configurations as needed, then freeze the matrix before running. Optional `compute_type` is for faster-whisper only (default `float16`). `checkpoint_path` points to a local CTranslate2 directory for faster-whisper and a local checkpoint file for pywhispercpp. Before any future checkpoint download, follow `AGENTS.md`: add the URL, byte size and purpose to `models/DOWNLOADS.md`, enforce the 30 GB cap, and place assets under `models/`.

```json
{
  "fixtures": [
    {
      "id": "alice-span",
      "book": "alice",
      "audio_path": "<local Alice WAV>",
      "reference_text": "<exact matching book passage>",
      "provenance": {
        "librivox_url": "https://librivox.org/alices-adventures-in-wonderland-by-lewis-carroll/",
        "recording_id": "<LibriVox project ID>",
        "track_url": "<original track URL>",
        "track_id": "<track or archive file identifier>",
        "reader": "<credited reader>",
        "start_seconds": null,
        "end_seconds": null,
        "text_url": "https://www.gutenberg.org/ebooks/11",
        "text_edition": "<matching edition and revision>",
        "text_span": "<chapter, bounds, first and last phrases>"
      }
    },
    {
      "id": "fairnilee-span",
      "book": "fairnilee",
      "audio_path": "<local Fairnilee WAV>",
      "reference_text": "<exact matching book passage>",
      "provenance": {
        "librivox_url": "https://librivox.org/the-gold-of-fairnilee-by-andrew-lang/",
        "recording_id": "<LibriVox project ID>",
        "track_url": "<original track URL>",
        "track_id": "<track or archive file identifier>",
        "reader": "<credited reader>",
        "start_seconds": null,
        "end_seconds": null,
        "text_url": "https://www.gutenberg.org/ebooks/21934",
        "text_edition": "<matching edition and revision>",
        "text_span": "<chapter, bounds, first and last phrases>"
      }
    }
  ],
  "candidates": [
    {
      "id": "ct2-candidate",
      "backend": "faster-whisper",
      "checkpoint_path": "../../models/<local CTranslate2 directory>",
      "model_id": "<model and quantization ID>",
      "source_url": "<checkpoint source URL>",
      "revision": "<pinned checkpoint revision>",
      "compute_type": "float16"
    },
    {
      "id": "cpp-candidate",
      "backend": "pywhispercpp",
      "checkpoint_path": "../../models/<local whisper.cpp file>",
      "model_id": "<model and quantization ID>",
      "source_url": "<checkpoint source URL>",
      "revision": "<pinned checkpoint revision>"
    }
  ]
}
```

From the repository root with Python 3.12, both CUDA backends (including a CUDA-enabled pywhispercpp build), PyAV, JiWER, nvidia-ml-py, and a working NVIDIA driver already available:

```bash
export TMPDIR="$PWD/tests/tmp"
flock -w 60 models/.gpu.lock .venv/bin/python -B scripts/benchmark_audio.py \
  tests/tmp/audio-manifest.json --gpu-index 0 --output tests/tmp/bench-audio.json
```

Keep the `flock` wrapper for the entire invocation; this example waits up to 60 seconds for the lock. `--gpu-index` is the physical NVML index (default 0); workers expose only its UUID to CUDA, replacing any inherited `CUDA_VISIBLE_DEVICES`. The runner compares configurations sequentially, each from a fresh process. A worker that exceeds 30 minutes is killed along with its sampler and counts as incomplete. Worker scratch and package cache locations are under `tests/tmp`; the harness forces offline Hugging Face operation and disables the CUDA disk cache. Omit `--output` to write JSON to stdout. Otherwise use an existing parent directory under `tests/tmp` or `docs`. Exit status from the script itself is 0 for a winner, 1 for no winner (with report), and 2 for invalid input or a CLI/file error.

## Read the report

- A separate NVML sampler follows the **candidate PID** starting before backend import/model load, polling about every 20 ms and at phase boundaries. It reports process and whole-device peak used bytes plus sample counts for load, warm-up and timed run. Fit uses the highest **process** peak across those phases, inclusive of the CUDA context, model and working buffers: at most **4,000,000,000 bytes** (decimal 4 GB, inclusive; CAT-3/P-106). The whole-device peak is context for desktop/other allocations, not credited to the candidate. Close other GPU workloads before testing. Sampled peaks can miss allocations shorter than the polling interval.
- The worker also requires NVML process SM activity for its own PID in both warm-up and timed run, in addition to observed worker VRAM in both phases. Allocation alone does not prove that inference ran on CUDA. The runner allows a short untimed settling period after load, warm-up and run for coarse NVML activity reporting. Unsupported activity telemetry, CPU-only operation, or insufficient evidence leaves the comparison incomplete; there is no CPU substitute.
- Timing sums wall-clock `convert_audio` calls on the same local clips, including PyAV decoding and transcript formatting, but not loading, warm-up, telemetry settling or scoring. Audio uses auto-detected language and transcription, not translation. The `[HH:MM:SS]` prefixes do not enter WER.
- Both reference and hypothesis use Unicode NFKC, casefolding, punctuation as word delimiters, and whitespace splitting. JiWER supplies word-level substitutions, deletions and insertions. Sum those edits and normalized reference word counts per book and across both books; WER is total edits divided by total reference words, not a mean of ratios. A valid empty transcript counts all reference words as deletions. There is no absolute WER bar.
- No candidate is selected unless every listed configuration has complete comparable CUDA data on both books. A fully measured over-budget configuration is excluded from ranking, not treated as missing. Among the fits, lowest exact pooled WER wins; ties use lowest summed time. An exact tie on both leaves no winner. Once a complete real run is available, record its fixture provenance, versions/build, per-book and pooled WER, peak VRAM, elapsed time and selection here. Keep that result as the baseline for D84 when evaluating later checkpoints.

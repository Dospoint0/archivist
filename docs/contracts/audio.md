# Audio converter and speech benchmark

[Current CLI preset](../research/no-switch.md#runtime-contract) (2026-12-19). The fixed preset provisions faster-whisper small FP16 for the audio batch. The comparison below remains research history.

SPEC D61, D63, D76, D81–D85. Module `archivist.convert.audio`, Python. See common.md. D63 chooses the default speech backend only after measurement; both adapters remain testable. No model downloads, disk writes or child processes in the converter or adapters. Engine passes previously downloaded local assets.

```python
class Segment(BaseModel):  # common strict/frozen configuration
    start: float  # seconds; finite and non-negative
    text: str

class Transcription(BaseModel):
    language: str  # lowercase detected language code, nonempty
    segments: tuple[Segment, ...]  # input order on equal starts

class AudioText(ConvertedText):
    language: str  # Writers pass this as a `language:` frontmatter extra; pages_without_text=()

class SpeechModel(Protocol):
    model_id: str
    def transcribe(self, pcm: numpy.ndarray) -> Transcription: ...

def convert_audio(path: str | os.PathLike, model: SpeechModel) -> AudioText: ...

def open_faster_whisper(model_path: str | os.PathLike, *, model_id: str, compute_type: str = "float16",
                        device_index: int = 0, files: Mapping[str, Path] | None = None) -> SpeechModel: ...
def open_pywhispercpp(model_path: str | os.PathLike, *, model_id: str,
                     device_index: int = 0) -> SpeechModel: ...
# Native adapter instances additionally expose idempotent close().
```

- P-73: Decode the first audio stream with PyAV, resample to mono 16 kHz normalized `float32` PCM, include the resampler tail, and pass a contiguous 1-D array to the adapter. Mixed silence/content is the model's job; if the input cannot be opened/decoded or has no decodable samples, raise `ConversionError` naming the source. For a valid audio stream with no recognized speech, the body is empty.
- P-74: Stable sort segments by start time; floor timestamps to whole seconds, pad hours to at least two digits. For each non-blank segment strip and collapse whitespace in text, write `[HH:MM:SS] text`; preserve spoken language and do not translate. Nonempty body ends in exactly one LF. Model field is the supplied `model_id`.
- P-75: Lazily import backend bindings. Faster-whisper receives a local directory, `local_files_only=True`, device CUDA, the specified compute type, task transcribe and no fixed language. Iterate lazy segments before returning. Pywhispercpp receives an existing local file path (no symbolic model names), GPU on, auto language, no translation; convert integer centiseconds into seconds. Look up the detected language using the installed binding's API. No CPU fallback in either adapter. Verify reported CUDA placement/ordinal, and accept descriptor-pinned verified inputs (the optional CTranslate2 file map is exact; never probe missing siblings in that mode). The resident adapter closes native resources deterministically. Disable ONNX Runtime telemetry and the CUDA driver disk cache before native dependency startup. Surface an intelligible error on GPU/runtime failure (chain cause); benchmark verifies actual GPU use independently.
- P-76: Integration tests use a small generated WAV and a fake `SpeechModel` (no model files needed). Unit tests cover decoding, shape/sample rate, formatting, ordering, error handling, and both adapters using library doubles where GPU testing is unavailable.

## Benchmark

Benchmark actual local assets for both CUDA backends on matching public-domain LibriVox spans from D85 whose audio IDs, start/end timestamps, corresponding text edition/span, and provenance are recorded. Run each candidate separately with the repo GPU lock, warmed, measuring peak VRAM including load/runtime and inference elapsed time. Use consistent WER normalization (Unicode normalized, casefolded, punctuation to delimiters, collapsed whitespace, no reference editing to favor a model); report per-book and pooled WER from summed edits and reference words. Only GPU configurations within the 4 GB budget are eligible. Pick lowest pooled WER, then lowest elapsed time, in `docs/research/bench-audio.md`. No fake measurements or selection if a benchmark is incomplete. Stage the harness separately so a missing runtime does not block converters using fakes.

# Historical Qwen preset and frozen replay instructions

The [Intern preset](intern-gate.md) supersedes this configuration. The [completed replay](complex-v1.md) covers all 338 local outputs. The instructions below preserve the original Qwen baseline.

As of 2026-12-19 the default for `archivist ask` and `chat` is **qwen_all_check**. The returned text comes from the published index. Qwen chooses evidence and checks relevance. Complex answer generation is a separate experiment awaiting its first run with this gate.

## Why this combination

1. [Retrieval experiments](retrieval-benchmark.md) compared sparse and dense search, parallel candidates, reranking, supplements, context order, source boundaries and CPU extraction. Retrieving every premise and choosing the right passage are separate problems.
2. [Placement, strict scoring and excerpt trials](bench-gguf-results.md#placement-comparison-2026-12-19) compared resident 2B, CPU retrieval with 4B, and GPU switching. The legacy 4B pipeline delivered complete evidence on 14/48 answerable questions. A separate short-answer task got 39/48 with citations. The different prompts, output constraints and scoring prevent attributing the whole gap to one cause. Quote copying, schema compliance and verification all add ways to lose good evidence. Counting `UNKNOWN [1]` changes 4B abstentions from 0/24 to 19/24 only in the diagnostic.
3. [Reader and decision comparisons](reader-comparison.md) paired MiniLM, TinyRoBERTa and DeBERTa with the same search results. DeBERTa averaged 534 ms versus MiniLM's 123 ms on the original set. Both found 43/48 complete answers. DeBERTa correctly declined 16/24 versus 7/24. Most of its extra value here came from discrimination, with further gains on corrections and paraphrases in the bigger vaults. MiniLM remained competitive on the original questions.
4. [Reviewer order and all policy results](reviewer-order.md) cover reader votes, Qwen hints, disagreement review, checking agreements, rescue, alternative hints, retries, Jev and Intern. Two readers followed by Qwen scored 144/180 clean direct passages and 168/180 correct declines. Checking the shortlist first tied the 312/360 total but took 476 versus 328 reviewer calls. Intern first gained two net successes at the cost of GPU swaps. The selected policy scored 40/48 direct and 23/24 missing on the original set. Those original trials used a narrower prompt. Scaled trials reuse 20 project templates at three sizes. These are exploratory comparisons on previously inspected data.

## Runtime contract

* Search once with CPU Qwen3-Embedding-0.6B Q8 and Jina tiny Q8. Keep both on CPU throughout indexing and asking. Both SQuAD2 readers use four CPU threads over the same ranked passages, up to eight. Windows have 384 tokens, stride 96 and spans up to 30 tokens. For each nonblank question line, both best spans must beat their respective null scores.
* On agreement keep the common candidate. On disagreement show the ranked list and TinyRoBERTa hint to Qwen3.5 4B Q4_K_M. Among the endorsed candidates prefer DeBERTa, then TinyRoBERTa. Invalid, truncated, out-of-range and duplicate selections cannot admit evidence.
* Independently check each surviving passage alone with the same resident Qwen. Require a positive 1 minus 0 logit margin after direction controls. No backup reviewer or generated quotation. Reject reserved control markup. Report context overflow as an error. The CLI uses the 4,096-token placement profile with 3,584 input tokens available. Research replay uses its separate 6,144-token context.
* Copy the entire original passage and citation, deduplicate shared passage IDs and display once. In JSON, claim text and quote are identical and summary repeats the first excerpt. Verified means each line passed evidence selection. Partial means only some passed. Zero survivors returns not_found with the closest note when available. Relevance can still be wrong. Injected groups without a selector retain draft, verify and retry.
* Setup uses [the pinned catalog](../../archivist/_catalog.json) and [execution settings](../../archivist/_release.json). The ten reader assets are auxiliary files on the answer bundle. Only the GGUF goes to llama.cpp. Readers open verified local descriptors, using safetensors with remote code disabled. Hardware admission requires 4,000,000,000 free VRAM bytes for GPU work. This conservative reservation is distinct from measured peak. Ranked catalogs retain their evidence requirements. The preset contains no fabricated benchmark rows.
* Full sync loads faster-whisper small FP16, Qwen3.5 0.8B Q8 with F16 projector for images and scans at 150 dpi, and Qwen3.5 2B Q4_K_M for extraction and summaries in separate ingest batches. No swapping during an ask. GPU and build checks still apply. The installed builds were checked on Linux x86-64, Python 3.12 and CUDA 12.4 llama.cpp. A changed build can fail verification.
* On the RTX 4070 Laptop, a monitored smoke run loaded the ingest adapters and then the default query group. Repeated retrieval, one absent detail and a separate wide review peaked at 3,604,873,216 attributable bytes. A separate ask-only run took 12.73 s for the first question after file verification and 0.57 and 0.43 s for the next two. A fresh process also verifies the store. These timings cover a single synthetic note. Adapter loading checks neither transcription quality nor OCR accuracy. No full scaled run of the integrated CLI has been scored.

## Reconstruct the complex-answer benchmark

Use the existing checkout and ignored scratch files. Keep the GPU idle. Start from the repository root. The [scaled fixtures](bench-gguf-results.md#scaled-note-fixtures-2026-12-19), [paired replays](reader-comparison.md#local-reproduction) and [review decisions](reviewer-order.md#reproduce) describe reconstruction on a fresh machine. Do not overwrite the original traces.

```sh
out=tests/tmp/readers
db="$out/complex-v1.sqlite3"
.venv/bin/python - answer "$db" --reader tiny <<'PY'
from collections import Counter
from scripts.score_reader_replay import arguments, checked_gate, requests
args = arguments()
gate = checked_gate(args.directory)
counts = Counter()
for row, prompt in requests(args):
    n, invalid = gate[row["trial"], row["key"], row["question"]]
    counts[bool(row.get("supplemented")), bool(n) and not invalid] += 1
print(counts)
assert counts == {(False, True):211, (False, False):29, (True, True):91, (True, False):7}
PY
.venv/bin/python -m scripts.reader_replay answer "$db" --reader tiny
.venv/bin/python -m scripts.score_reader_replay answer "$db" --reader tiny
```

The preflight was checked without generation. The first module verifies the 4B weights, locks and monitors the GPU, and resumes identical prompts from SQLite. Use a fresh database name for changed settings. The second writes a new adjacent JSONL file and refuses overwrite. The tiny argument chooses the hint used for disagreement review. The scorer joins the actual **two-reader plus Qwen** gate in `final-traces.jsonl` by document count, question ID and exact question. Generation sees all ranked excerpts and the tiny hint. Gate decisions and labels stay out of that prompt.

Report all 240 natural trials across 100, 500 and 2,000 notes separately from the 98 supplemented controls. The gate admitted 120/142 with all premises and 91/98 missing premises. Score the ungated answers and a gated simulation where blocked rows decline. A single selected passage cannot establish multi-note sufficiency. Keep the original gate flag on controls only for paired diagnostics.

Review calculation, projection, inference and synthesis per size and split. Compare raw prose to the target and actual supplied evidence. Check arithmetic, units, direction, assumptions, qualifications, unsupported additions and abstention. Score complete and exclusive citation coverage separately using the exported citation fields. Preserve invalid or truncated answers as their own failures. Count a missing premise as a retrieval miss and evaluate whether the model declined appropriately. Compare supplemented cases against the same natural trials to isolate reasoning failures. Report paired gains and losses, warm latency and measured peak. Keep raw responses local and publish aggregate results with examples from synthetic notes.

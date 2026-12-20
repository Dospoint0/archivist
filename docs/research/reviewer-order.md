# Evidence reviewer order, 2026-12-19

The [previous preset](no-switch.md) used `qwen_all_check`. The [current CLI](intern-gate.md) uses `intern_all_check`.

## Findings

The [paired reader comparison](reader-comparison.md) exposed three distinct problems. TinyRoBERTa blocked good evidence, DeBERTa proposed answers to missing questions, and Qwen's wider review sometimes returned extraneous passages. Here the system returns at most one original indexed passage for each question line. We tested proposals, vetoes and replacements using those same recorded inputs. No explanations or complex answers were generated.

* **Best scaled score.** Require proposals from both TinyRoBERTa and DeBERTa. If they agree, Intern-Decision-4B checks that passage. Otherwise it checks each proposal independently. If any survive, Qwen 4B reviews all eight passages with the TinyRoBERTa hint. Choose the first surviving proposal Qwen endorsed, preferring DeBERTa. This gave 143 clean direct answers and 171 correct declines. Of the remaining 37 answerable trials, 34 were declined and 3 got wrong passages.
* **Best scaled score without swaps.** Use the same readers. When they disagree, ask Qwen to review all eight first. Keep the first reader proposal it endorsed, preferring DeBERTa. For both agreement and disagreement, show Qwen the chosen passage alone for a binary check. The result was 144 clean answers and 168 correct declines, with 28 false declines and 8 wrong passages on answerable questions. Reversing the checks tied that total with 148 more calls.
* **Paired differences.** The first route gained seven and lost five against the second. Both got 307 right and 41 wrong. Requiring both GPU models on 64 of 360 simple trials bought two net successes. Neither beat the original MiniLM and Qwen result of 46 / 21 on the old questions. Selecting on these repeated templates is exploratory. The four validation events were already included in previous aggregate comparisons.
* **Repeating a check.** Asking Qwen again with the other hint gained four declines and lost four clean answers against a single wider vote. Checking TinyRoBERTa's different proposal after Intern rejected DeBERTa's increased clean answers from 140 to 146 but reduced declines from 160 to 156 when all agreements were also checked. No policy repeats an unchanged prompt within a question line.
* **Complex gate only.** Intern first admitted 136/142 fully supported and 43/98 incomplete complex trials. Qwen alone with wide review first admitted 120/142 and 91/98 respectively. The complex cases are excluded from the selection score. Admission is no guarantee that a single chosen passage supports synthesis.

## Placement and time

Run each model in a separate monitored pass and join checks by trial, case, question line and passage number. Reuse 1,081 existing Jev binary decisions and add 505 checks for new candidates. Run the same 1,586 passage checks independently with Qwen and Intern. Reuse the earlier eight-passage Qwen calls. Binary checks use the same support question, each model's own prompt and positive yes-minus-no logit margin, with no fitted thresholds. Intern uses the original binary schema and a single symbol before the decision marker. Positive temperature rescaling does not change the sign. The tokenizer matched the GGUF on every prompt. Sampled peaks were below the 4,000,000,000-byte limit, with the largest new peak at 3,619,553,280 bytes. No two GPU models were resident together.

The handoff test closed the previous model, rechecked the next file, loaded it and ran direction controls before the next decision. Two serial round trips per measured pair used the same proposal. Initial Qwen load is excluded. Times below are seconds. The final column isolates release plus model construction from the measured intervals, excluding hashing and scorer setup. It is not a measured end-to-end cached implementation.

| Handoff | Ready, first | Ready, second | Release plus construction |
|---|---:|---:|---:|
| Qwen → Intern | 7.66 | 4.88 | 1.29, 1.96 |
| Intern → Qwen | 3.74 | 4.60 | 1.43, 1.72 |
| Qwen → Jev | 1.85 | 1.78 | 0.71, 0.79 |
| Jev → Qwen | 3.25 | 3.51 | 1.00, 1.41 |

Separate binary calls averaged 60 ms for Qwen and 116 ms for Intern. Handoffs dwarf these calls. The quality replays do not measure end-to-end latency, subsequent requests or restoring another model after a response.

## Policies

Names beginning with `jev`, `intern` or `qwen` specify the binary judge. Jev is the existing Jev-style 2B. Qwen is the existing Qwen3.5 4B in binary mode. All wider reviews use Qwen3.5 4B with TinyRoBERTa's suggestion unless indicated. Except for solo and rescue variants, stop if either reader declines. Prefer DeBERTa when both proposals qualify.

| Rule | Why and when to run it |
|---|---|
| wide_vote | Resolve disagreement by intersecting the wider selection with the two proposals. Accept agreement. |
| wide_alternate | Change the hint to DeBERTa's to measure dependence on the initial reader. |
| repeat | Confirm the wider vote using a different reader hint. |
| wide_rescue | Also let a wider review with the abstaining reader's hint restore a sole proposal. |
| solo | Check DeBERTa's proposal even if TinyRoBERTa declines. |
| screen | Require both readers to propose, then check DeBERTa's choice. |
| screen_retry | After a veto, check TinyRoBERTa's different proposal. |
| tie | Accept agreement, otherwise check DeBERTa's choice. |
| majority | First use MiniLM to resolve disagreement if it agrees with a reader. Otherwise use tie. |
| rescue | Allow a binary check on a sole proposal. Otherwise use tie. |
| retry | Use tie, then try TinyRoBERTa's different proposal after rejection. |
| confirm, challenge | On disagreement let Qwen's independent binary decision confirm a positive judgment, or reconsider a negative one, respectively. |
| wide_first | On disagreement use the wider selection first. Check its candidates in reader priority order, then remaining selected IDs until one passes. |
| replace | After a veto, ask wider Qwen for other candidates and check distinct alternatives in its order. |
| verify_vote | After a wider vote on disagreement, check its winner in isolation. |
| agreement_check | Like wide_vote but independently check agreements, since both readers can share a mistake. |
| all_check | Check the winner in isolation whether the readers agreed or needed a wider vote. |
| checked_rescue | Add an isolated check to wide_rescue for all final proposals. |
| narrow_first | Check each distinct proposal first. On disagreement ask wider Qwen to endorse a survivor. |
| break_tie | Use narrow_first, skipping wider review when just one proposal survives. |

## Results

Original is complete /48 and correct declines /24 on the first ranked pass. Clean and Declines are each out of 180 across the scaled snapshots. Total is out of 360. Validation is the subset of 72 scaled trials from four events. Each size is out of 120. The same 120 questions recur across three sizes. Calls include binary and wider reviews on simple trials. Dual counts simple trials requiring both GPU models within the question, excluding transitions across questions. Supported and Incomplete count admitted complex trials with all premises retrieved /142 and missing premises /98 respectively. Lower incomplete admission is preferable. Invalid selection text receives no abstention credit.

| Policy | Original | Clean | Declines | Total | Validation | 100 | 500 | 2,000 | Calls | Dual | Supported | Incomplete |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `intern_narrow_first` | 39 / 24 | 143 | 171 | 314 | 62 | 103 | 104 | 107 | 457 | 64 | 136 | 43 |
| `intern_checked_rescue` | 43 / 23 | 142 | 171 | 313 | 62 | 102 | 104 | 107 | 443 | 90 | 128 | 43 |
| `qwen_all_check` | 40 / 23 | 144 | 168 | 312 | 64 | 100 | 105 | 107 | 328 | 0 | 120 | 91 |
| `qwen_narrow_first` | 40 / 23 | 144 | 168 | 312 | 64 | 100 | 105 | 107 | 476 | 0 | 132 | 97 |
| `intern_all_check` | 39 / 24 | 139 | 171 | 310 | 62 | 101 | 103 | 106 | 328 | 67 | 128 | 43 |
| `qwen_verify_vote` | 40 / 20 | 144 | 163 | 307 | 61 | 99 | 103 | 105 | 199 | 0 | 126 | 91 |
| `qwen_agreement_check` | 40 / 23 | 150 | 156 | 306 | 63 | 101 | 104 | 101 | 261 | 0 | 134 | 98 |
| `intern_verify_vote` | 40 / 20 | 142 | 164 | 306 | 59 | 99 | 102 | 105 | 199 | 67 | 130 | 83 |
| `intern_agreement_check` | 39 / 24 | 147 | 158 | 305 | 63 | 102 | 103 | 100 | 261 | 0 | 138 | 58 |
| `intern_break_tie` | 39 / 24 | 146 | 158 | 304 | 62 | 98 | 102 | 104 | 398 | 5 | 138 | 43 |
| `qwen_checked_rescue` | 44 / 21 | 147 | 156 | 303 | 61 | 96 | 104 | 103 | 443 | 0 | 120 | 91 |
| `jev_verify_vote` | 40 / 20 | 143 | 160 | 303 | 60 | 98 | 101 | 104 | 199 | 67 | 132 | 87 |
| `jev_narrow_first` | 39 / 22 | 143 | 160 | 303 | 60 | 98 | 101 | 104 | 468 | 75 | 138 | 55 |
| `intern_screen_retry` | 39 / 24 | 146 | 156 | 302 | 61 | 96 | 102 | 104 | 342 | 0 | 138 | 43 |
| `wide_vote` | 40 / 20 | 150 | 151 | 301 | 60 | 100 | 102 | 99 | 132 | 0 | 140 | 98 |
| `repeat` | 40 / 20 | 146 | 155 | 301 | 61 | 100 | 101 | 100 | 199 | 0 | 136 | 97 |
| `intern_screen` | 38 / 24 | 140 | 160 | 300 | 61 | 94 | 102 | 104 | 261 | 0 | 115 | 43 |
| `jev_all_check` | 39 / 22 | 140 | 160 | 300 | 60 | 97 | 100 | 103 | 328 | 67 | 131 | 52 |
| `intern_wide_first` | 40 / 20 | 152 | 147 | 299 | 55 | 103 | 91 | 105 | 246 | 102 | 140 | 83 |
| `intern_retry` | 40 / 20 | 149 | 149 | 298 | 58 | 94 | 101 | 103 | 213 | 0 | 140 | 83 |
| `jev_agreement_check` | 39 / 22 | 147 | 151 | 298 | 60 | 99 | 101 | 98 | 261 | 0 | 139 | 63 |
| `qwen_screen` | 39 / 23 | 146 | 151 | 297 | 64 | 88 | 104 | 105 | 261 | 0 | 104 | 91 |
| `intern_tie` | 39 / 20 | 143 | 153 | 296 | 58 | 92 | 101 | 103 | 132 | 0 | 117 | 83 |
| `intern_confirm` | 39 / 20 | 143 | 153 | 296 | 58 | 92 | 101 | 103 | 183 | 51 | 109 | 83 |
| `wide_alternate` | 40 / 20 | 150 | 145 | 295 | 61 | 99 | 101 | 95 | 132 | 0 | 139 | 98 |
| `intern_solo` | 42 / 23 | 143 | 151 | 294 | 59 | 89 | 101 | 104 | 342 | 0 | 115 | 43 |
| `qwen_break_tie` | 40 / 23 | 147 | 147 | 294 | 64 | 89 | 102 | 103 | 402 | 0 | 134 | 98 |
| `qwen_tie` | 39 / 20 | 146 | 146 | 292 | 61 | 87 | 102 | 103 | 132 | 0 | 110 | 91 |
| `jev_challenge` | 39 / 20 | 146 | 146 | 292 | 61 | 87 | 102 | 103 | 203 | 71 | 124 | 91 |
| `intern_challenge` | 39 / 20 | 146 | 146 | 292 | 61 | 87 | 102 | 103 | 213 | 81 | 118 | 91 |
| `jev_tie` | 39 / 20 | 143 | 148 | 291 | 58 | 88 | 101 | 102 | 132 | 0 | 124 | 88 |
| `jev_confirm` | 39 / 20 | 143 | 148 | 291 | 58 | 88 | 101 | 102 | 193 | 61 | 110 | 88 |
| `intern_rescue` | 43 / 19 | 146 | 144 | 290 | 56 | 87 | 100 | 103 | 224 | 0 | 117 | 83 |
| `qwen_screen_retry` | 40 / 23 | 146 | 144 | 290 | 63 | 86 | 102 | 102 | 320 | 0 | 134 | 98 |
| `intern_replace` | 40 / 20 | 153 | 137 | 290 | 53 | 95 | 91 | 104 | 266 | 81 | 142 | 83 |
| `jev_checked_rescue` | 43 / 20 | 143 | 146 | 289 | 57 | 92 | 99 | 98 | 443 | 90 | 131 | 52 |
| `qwen_wide_first` | 40 / 20 | 150 | 138 | 288 | 57 | 100 | 85 | 103 | 242 | 0 | 142 | 97 |
| `jev_screen` | 38 / 22 | 140 | 148 | 288 | 58 | 87 | 100 | 101 | 261 | 0 | 123 | 53 |
| `jev_wide_first` | 40 / 20 | 150 | 137 | 287 | 56 | 101 | 84 | 102 | 243 | 102 | 141 | 91 |
| `jev_break_tie` | 39 / 22 | 144 | 142 | 286 | 58 | 89 | 98 | 99 | 420 | 27 | 139 | 56 |
| `qwen_retry` | 40 / 20 | 146 | 139 | 285 | 60 | 85 | 100 | 100 | 191 | 0 | 140 | 98 |
| `jev_retry` | 39 / 20 | 146 | 138 | 284 | 57 | 86 | 99 | 99 | 203 | 0 | 140 | 91 |
| `wide_rescue` | 44 / 18 | 153 | 131 | 284 | 55 | 95 | 100 | 89 | 224 | 0 | 140 | 98 |
| `jev_screen_retry` | 38 / 22 | 143 | 138 | 281 | 57 | 85 | 98 | 98 | 332 | 0 | 139 | 56 |
| `qwen_replace` | 40 / 20 | 148 | 123 | 271 | 56 | 86 | 84 | 101 | 229 | 0 | 142 | 98 |
| `jev_replace` | 39 / 20 | 147 | 124 | 271 | 54 | 89 | 83 | 99 | 249 | 71 | 142 | 92 |
| `qwen_solo` | 43 / 22 | 149 | 119 | 268 | 58 | 74 | 98 | 96 | 342 | 0 | 104 | 91 |
| `qwen_rescue` | 43 / 18 | 149 | 114 | 263 | 55 | 73 | 96 | 94 | 224 | 0 | 110 | 91 |
| `jev_rescue` | 43 / 18 | 146 | 106 | 252 | 52 | 73 | 90 | 89 | 224 | 0 | 124 | 88 |
| `jev_solo` | 42 / 21 | 143 | 106 | 249 | 52 | 72 | 89 | 88 | 342 | 0 | 123 | 53 |
| `intern_majority` | 39 / 18 | 120 | 101 | 221 | 39 | 68 | 72 | 81 | 16 | 0 | 126 | 98 |
| `jev_majority` | 39 / 18 | 120 | 100 | 220 | 39 | 67 | 72 | 81 | 16 | 0 | 126 | 98 |
| `qwen_majority` | 39 / 18 | 120 | 99 | 219 | 39 | 66 | 72 | 81 | 16 | 0 | 126 | 98 |

## Reproduce

Begin with the [reader replays and decisions](reader-comparison.md#local-reproduction). Use fresh review output paths in the same local directory. Store [Intern-Decision-4B-Q4_K_M.gguf](https://huggingface.co/yeaay/Intern-Decision-4B-GGUF/tree/096d322bdcad37bd69f7db54bedb8bd6671449bf) directly under tests/tmp/readers. Under its intern/ subdirectory store [the original tokenizer.json, tokenizer_config.json, chat_template.jinja and inference.py](https://huggingface.co/internlm/Intern-Decision-4B/tree/38c9dafbbef52dd04bae943c0c6ac918419adfd5). The harness checks file hashes and reads the system prompt as a literal without executing downloaded Python.

```sh
out=tests/tmp/readers
for model in jev qwen intern; do
  .venv/bin/python -m scripts.review_candidates "$out" "$model" || exit 1
done
for model in intern jev; do
  .venv/bin/python -m scripts.review_switch "$out" "$model" || exit 1
done
.venv/bin/python -m scripts.score_review "$out" "$out/final-traces.jsonl"
```

The score command prints counts grouped by trial and policy. The JSONL trace stores individual decisions and ordered calls. Positive indices denote independent checks on that passage, 0 denotes the wider TinyRoBERTa hint, and −1 the wider DeBERTa hint. In the result field `number`, 0 denotes no returned passage. Keep the separate invalid flag when counting declines.

# Complex answers recovered on 2026-12-20

The 2026-12-19 local replay finished all 338 requests after PR #3. Rebuilding the export from SQLite using `scripts.score_reader_replay.results` reproduced every row. The old scratch verdicts were stale, including 27 projection failures where only one projection missed the target. The [reviewed labels](../../scripts/report_complex.py) bind to the exact export digest. Raw model outputs and weights remain local.

**Keep the CLI extractive.** When all three inventory facts were supplied to the generator, only 5 of 60 opening-day comparisons gave a consistent answer and only 2 cited every premise without extra passages. The evidence gate decides whether one passage is relevant. It cannot certify a multi-note conclusion.

## Method

The same 20 synthetic projects recur in nested 100, 500 and 2,000 note vaults. Each has four questions. Development and validation have 16 and four projects respectively per size. Both have been inspected. These are paired diagnostics with repeated examples. The 4B generator saw ranked passages and the TinyRoBERTa hint in a 6,144-token context. Gate decisions and gold labels stayed outside the prompt. For each incomplete retrieval a control added missing premises. The later gate simulation treats rejection as a decline and leaves accepted prose untouched.

Target matches require the correct quantity and unit, or both requested details for synthesis. Projections use the assumption in the question. Inference requires both direction and difference, with no contradictory explanation. For example, the response claiming a shortage of two timers based on needing 38 and having 31 fails even though the final shortage matches the gold after a delivery of five. A receipt of four sewing kits in the explanation for a correct surplus of two is legitimate. These are reviewed answer labels, with numeric and word matching as aids. They do not establish entailment of every incidental phrase.

Coverage requires trailing citations spanning every annotated premise in its source file. Exact citations also exclude irrelevant passages. A joint pass requires target match, complete retrieval and exact citations. Lucky guesses count only for target match. One truncated natural inference failed. No natural response declined on its own.

| Natural trials | N | All premises | Target | Coverage | Exact citations | Joint | Joint after Qwen | Joint after Intern |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Projection | 60 | 60 | 59 | 60 | 55 | 54 | 40 | 46 |
| Synthesis | 60 | 60 | 60 | 56 | 56 | 56 | 51 | 55 |
| Calculation | 60 | 20 | 15 | 18 | 18 | 14 | 13 | 13 |
| Inference | 60 | 2 | 2 | 1 | 1 | 0 | 0 | 0 |
| **Total** | **240** | **142** | **136** | **135** | **130** | **124** | **104** | **114** |
| 100 notes | 80 | 62 | 54 | 58 | 57 | 51 | 43 | 46 |
| 500 notes | 80 | 40 | 42 | 40 | 36 | 36 | 27 | 31 |
| 2,000 notes | 80 | 40 | 40 | 37 | 37 | 37 | 34 | 37 |
| Development | 192 | 114 | 110 | 109 | 105 | 101 | 84 | 94 |
| Validation | 48 | 28 | 26 | 26 | 25 | 23 | 20 | 20 |

The old `qwen_all_check` admitted 120/142 complete and 91/98 incomplete cases. The new `intern_all_check` admitted 128/142 and 43/98. That means 55 appropriate declines on incomplete inputs versus seven. Intern preserved ten more joint passes and lost none, all gains on development. It still admitted every incomplete calculation. In the [direct evidence study](reviewer-order.md) the change costs five clean direct selections and gains three correct declines. The separate Intern-first policy has different ordering and scores.

| Supplemented controls | N | Target | Coverage | Exact citations | Joint |
|---|---:|---:|---:|---:|---:|
| Calculation | 40 | 28 | 16 | 14 | 12 |
| Inference | 58 | 5 | 19 | 19 | 2 |
| Total | 98 | 33 | 35 | 33 | 14 |
| 100 / 500 / 2,000 notes | 18 / 40 / 40 | 3 / 16 / 14 | 8 / 15 / 12 | 8 / 13 / 12 | 1 / 6 / 7 |
| Development / validation | 78 / 20 | 28 / 5 | 29 / 6 | 28 / 5 | 12 / 2 |

Supplementation gained 31 target matches and lost one versus the paired natural rows. It gained 14 joint passes and lost none. The natural gate has no authority over changed evidence. Excluding the first generation, median latency was 0.757 s and p95 was 1.149 s. The logged peak was 3,699,245,056 bytes. These costs exclude retrieval and reviewer swaps.

## Reproduction

Use the [frozen replay instructions](no-switch.md) and run `.venv/bin/python -m scripts.report_complex` in the original checkout. The report includes each size × split × kind. Row labels are specific to these exact outputs. Regrade a changed export independently. A fresh clone contains the aggregate results, code and fixture builders. The raw SQLite cache, traces and responses under `tests/tmp/readers/` are ignored.

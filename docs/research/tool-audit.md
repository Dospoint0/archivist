# Local notes assistant audit, 2026-12-20

This compares documented workflows with Archivist's CLI and its [measured results](complex-v1.md). There was no head-to-head run of other products on the synthetic vaults. Priority reflects the risk of a wrong answer and frequency in those trials.

## 1. Make incomplete evidence visible

[AnythingLLM's Query mode](https://docs.anythingllm.com/features/chat-modes) restricts answers to documents and can report that no relevant information was found. Archivist already declines missing details and copies exact excerpts. Its current `verified` label tells a user that a passage passed relevance checks. One passage can still omit facts needed for the question. Intern admitted 43 of 98 incomplete complex inputs, including all 40 incomplete inventory calculations.

Add a separate explanation of the evidence status in CLI and JSON while retaining the existing status for clients. For multi-note questions, track which facts are required and which cited passages supply each one. If a fact is absent, show the relevant excerpts and identify the gap without presenting a conclusion. Test all 98 misses alongside the 142 complete cases and count false declines. Preserve exact quote and location checks.

## 2. Recover missing premises before generating prose

[Khoj supports file, word and date filters](https://docs.khoj.dev/miscellaneous/query-filters/). Archivist's ask interface takes a vault and question. At 500 and 2,000 notes, the top passages supplied all premises for zero of 40 calculations or opening-day comparisons per size. A reader can agree on an irrelevant opening requirement when the opening balance is absent.

Add an optional path scope and an evidence search command that shows ranked source locations. Try a second retrieval pass for the specific missing fact within the same project, keeping dates, units and similarly named projects distinct. Compare complete premise recall, extra passages, latency and direct accuracy by vault size. Add unseen projects before tuning. Filters must apply before ranking and never allow paths outside the vault.

## 3. Check arithmetic and expose the supporting sources

[GPT4All LocalDocs](https://docs.gpt4all.io/gpt4all_desktop/localdocs.html) exposes source files and collection readiness. Archivist already provides quotes with file and location metadata. Build on that by linking each quantity in an optional calculation to its own exact source. Check compatible units, time periods, corrections and double counting before computing the difference. Decline conflicting inputs. Keep generated interpretations separate from copied evidence.

Even after supplementation, only 2/58 inference controls passed both answer and citation checks. Test shortage, surplus, equality, ambiguous units, corrected deliveries and missing opening balances. Add a negative case where the stated shortage happens to match but the explanation contradicts the numbers.

## 4. Surface latency and maintenance costs

The [isolated swap test](intern-gate.md) took over eight seconds for a forced disagreement versus 0.42 seconds for a repeated lookup. Show a delayed progress message on interactive stderr during model changes. Keep JSON stdout clean. Measure p50 and p95 over real disagreements, and test batching disagreements within multi-line queries under the same GPU cap. Report changed file count, index age and the last successful sync in a single diagnostic view. Keep the prior published index available after a failed sync.

## 5. Prevent lost benchmark history

Store a small, versioned run summary with the code revision, fixture and prompt digests, model identities, counts by split, latency and peak telemetry. Check it in with the matching report. Keep private content, generated responses, caches and weights outside Git. Fail scoring on mismatched inputs. The recovered run shows why a stale verdict file should never be treated as a completed review.

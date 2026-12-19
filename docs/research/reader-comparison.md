# Paired reader comparison

## Scope

The reader runs the same extractive question answering operation across eight passages. For each reader, the highest start plus end logit margin over its no-answer score wins. The hard gate skips Qwen when this margin is nonpositive. Otherwise the reader proposes a passage number and text span to Qwen3.5 4B Q4_K_M. The selector may reject the suggestion or choose different evidence. A suggestion alone is never a verified answer.

The original 72 cases use the [CPU placement search](bench-gguf-results.md#placement-comparison-2026-12-19) and [single-passage selection](bench-gguf-results.md#indexed-excerpt-selection-2026-12-19), with 84 question lines per pass. The reader sees two identical rankings and one seeded shuffle. Both parts of a pair must be correct. Accept single bare or bracketed positive IDs and bare 0 for a decline.

The [scaled fixtures](bench-gguf-results.md#scaled-note-fixtures-2026-12-19) share 200 questions across three snapshots. Rebuild the application index separately and freeze eight passages per question using GPU retrieval with no answer model loaded. Compare 60 direct questions and 60 missing details per size. Score a direct question only if all its reference spans are included without unrelated passages. A decline needs a gate stop or explicit 0. Invalid, repeated, truncated and out-of-range choices receive no credit. The scaled selector accepts a list of IDs so several supporting passages can be returned. The 80 remaining questions are reported separately for premise availability and admission through the gate. No generation or deduction accuracy enters reader selection.

All three readers see identical inputs for each case. The selector runs even on skipped inputs for a separate diagnostic. Gated totals exclude those calls. Identical greedy prompts share one response by SHA-256, including previous advised calls on the old set. These are paired replays, not independent replications. The three snapshots also repeat the same questions. Avoid treating them as 600 independent cases.

## Local reproduction

Use the original MiniLM checkpoint and frozen placement and excerpt runs. Regenerate the scaled fixtures as documented. For each additional pinned Deepset model, save config.json, tokenizer_config.json, tokenizer.json, special_tokens_map.json and model.safetensors under tests/tmp/readers/ followed by the model name. The runner checks the entire file set before loading with the existing local Transformers environment.

| Reader | Model revision |
|---|---|
| MiniLM | [minilm-uncased-squad2](https://huggingface.co/deepset/minilm-uncased-squad2/tree/934656cdda79824eabf503ed56e15c01ddbdbe3f) |
| TinyRoBERTa | [tinyroberta-squad2](https://huggingface.co/deepset/tinyroberta-squad2/tree/12b287c9df677e28b07f0a023850dba68c997dbf) |
| DeBERTa V3 Base | [deberta-v3-base-squad2](https://huggingface.co/deepset/deberta-v3-base-squad2/tree/eea39c60cc305c2e4a9504f5ff117294bebb42db) |

Use fresh output paths. Keep CPU timing separate from retrieval and GPU inference. Only the original ranked CPU run is for comparing latency. The three-pass CPU runs overlap other work. The scaled reader runs use the GPU in isolation for offline quality evaluation, releasing the device before Qwen runs. GPU memory is monitored separately at each stage. No new simultaneous model placement is evaluated.

```sh
export TOKENIZERS_PARALLELISM=false OMP_WAIT_POLICY=PASSIVE
out=tests/tmp/readers
.venv/bin/python -m scripts.freeze_scaled_search tests/tmp/scale-v1 "$out/search"
for m in mini tiny deberta; do
  .venv/bin/python -m scripts.compare_readers "$m" "$out/$m.jsonl"
  .venv/bin/python -m scripts.compare_readers "$m" "$out/timed-$m.jsonl" --ranked-only
  .venv/bin/python -m scripts.compare_readers "$m" "$out/scaled-$m.jsonl" --scaled --gpu
  .venv/bin/python -m scripts.compare_readers "$m" "$out/check-$m.jsonl" --scaled --validation-only
done
for stage in original scaled; do
  .venv/bin/python -m scripts.reader_replay "$stage" "$out/$stage.sqlite3"
  .venv/bin/python -m scripts.score_reader_replay "$stage" "$out/$stage.sqlite3"
done
```

For a separate complex-answer run, set `READER=tiny` and follow the [current runbook](no-switch.md). The export joins the recorded qwen_all_check gate. Every question is run even if the gate would block it. The diagnostic control appends the original full notes for any missing premises using reference files. The main trial never sees these additions. Judge the response against the target and the actual passages, separately from ID selection. Supplemented results are unavailable to the live pipeline.

```sh
.venv/bin/python -m scripts.reader_replay answer "$out/answer.sqlite3" --reader "$READER"
.venv/bin/python -m scripts.score_reader_replay answer "$out/answer.sqlite3" --reader "$READER"
```

The scaled CPU cross-check used all 40 validation questions at every size for each reader. All 360 hints including declines matched the GPU runs. The largest absolute margin difference was below 0.0001.

## Reader-only observations

The timed pass includes tokenization, model execution and span search on four CPU threads. It excludes loading, search, Qwen and rendering. Sum both lines before calculating per-question times. P95 is the nearest-rank percentile across 72 cases. The timed pass reproduced the first ranked pass's suggestions exactly.

| Reader | Mean ms | Median ms | P95 ms | Max ms | Complete /48 | Declines /24 | Blocked despite full retrieval /46 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MiniLM | 123 | 105 | 213 | 339 | 43 | 7 | 0 |
| TinyRoBERTa | 209 | 179 | 371 | 427 | 40 | 14 | 6 |
| DeBERTa | 534 | 460 | 925 | 1,008 | 43 | 16 | 1 |

On the scaled vaults the same margin threshold has very different behavior. Each cell below gives correct direct passages out of 60, then correct declines out of 60.

| Reader | 100 documents | 500 documents | 2,000 documents |
|---|---:|---:|---:|
| MiniLM | 23 / 0 | 24 / 0 | 24 / 0 |
| TinyRoBERTa | 39 / 23 | 39 / 24 | 39 / 35 |
| DeBERTa | 49 / 0 | 50 / 9 | 50 / 9 |

At 100 documents, MiniLM, TinyRoBERTa and DeBERTa respectively chose the right passage on 2, 14 and 19 of 20 corrections, 5, 6 and 11 of 20 paraphrases, and 16, 19 and 19 of 20 other lookups. A correct passage can contain an obsolete value too. TinyRoBERTa's proposed span included the current venue on only 12 of the 20 corrections. For Bike Clinic 8111 the two smaller readers suggested the provisional Garden Room, while DeBERTa suggested Orchard from the final notice. On Robotics Lab 2419, the question about actuators required finding the memo about servo motors. DeBERTa found the foam case while both other readers picked the event venue.

Search covered all direct answers at every size. Across the 80 complex cases the eight passages contained every premise for 62, 40 and 40 cases respectively. At 100 documents, 18 sufficiency questions lacked a premise. At 500 and 2,000, all 20 calculations and all 20 sufficiency questions lacked at least one. All three readers passed all 80 through the gate in each vault. This says nothing about whether their proposed spans can support a calculation.

## Original questions with Qwen selection

Each cell gives complete cases out of 48 and correct declines out of 24. The two ranked passes agree. The selector is greedy and identical prompts share recorded responses. There were 194 new Qwen calls for this stage.

| Reader | Ranked gated | Shuffled gated | Ranked always ask Qwen | Gated calls /84 |
|---|---:|---:|---:|---:|
| MiniLM | 46 / 21 | 45 / 20 | 46 / 19 | 75 |
| TinyRoBERTa | 40 / 22 | 39 / 22 | 46 / 18 | 61 |
| DeBERTa | 43 / 21 | 42 / 21 | 44 / 16 | 66 |

On the ranked original set DeBERTa gained three complete cases over TinyRoBERTa but lost one decline. MiniLM with Qwen still delivered three more complete cases than DeBERTa with Qwen. DeBERTa blocked the Pearl Workshop venue question, Qwen declined the Flint Recital question despite the answer being present, and Qwen returned an invalid ID of 9 for the Ember Trip ferry. The other two incomplete cases were already missing evidence. TinyRoBERTa's gate suppressed six cases Qwen could recover. The right reader depends on what the downstream selector gains from its hints and what it loses when the reader blocks a question.

## Scaled selection with Qwen

Each cell shows clean direct answers, direct answers with all necessary evidence regardless of extra passages, and correct declines. Each count is out of 60. These cases use the multiple-ID selector. Its prompt differs from the original single-ID trial. There were 1,534 new selector calls. No complex answers were generated for these scores.

| Reader before Qwen | 100 documents | 500 documents | 2,000 documents |
|---|---:|---:|---:|
| MiniLM | 37 / 53 / 37 | 41 / 56 / 14 | 43 / 55 / 14 |
| TinyRoBERTa | 38 / 54 / 51 | 44 / 56 / 32 | 47 / 56 / 41 |
| DeBERTa | 41 / 59 / 30 | 36 / 55 / 25 | 47 / 57 / 18 |

Qwen frequently chose the correct passage together with others. This can improve coverage and reduce precision at the same time. Compare the first column of each cell with reader-only results for a strict clean response. For example at 500 documents, DeBERTa returned 50 clean results independently. Qwen increased coverage to 55 while reducing clean results to 36. Correct declines rose from 9 to 25. Peak sampled GPU usage was 3,699,245,056 bytes across the original and scaled selector runs.

## Reader combinations and decision veto

These exploratory comparisons reuse the same original ranked and scaled passages. Each reader contributes one ID or a decline. Agreement requires two matching positive IDs. With three voters a tie becomes a decline. The TinyRoBERTa gate lets DeBERTa choose when both have positive margins, even if their proposed passages differ.

Use the previously converted [Jev-style decision weights](bench-gguf-results.md#jev-style-2b-decision-replay-2026-12-18) and a fresh decision output. The 2B model compares yes and no logits on either one proposed passage or all eight. Accept positive margins only. Identical proposals for a question share the decision. The model cannot replace a proposed passage. In the disagreement rule, the two readers must each propose a passage. If they agree, accept. Otherwise ask the decision model about DeBERTa's choice.

```sh
.venv/bin/python -m scripts.reader_decision "$out"
.venv/bin/python -m scripts.reader_votes "$out" --decisions "$out/decisions.jsonl"
```

The last two output counts show complex questions admitted with all premises retrieved and with some premises missing. These measure gate behavior only. Agreement on one passage does not establish that it suffices for a multi-source question. The 2B decision prompt for a single passage tests direct support, so it can reject a useful partial premise.

### Decision results

Each cell gives clean direct answers followed by correct declines. Original denominators are 48 and 24. Each scaled denominator is 60. Full-pool scoring uses the entire eight-passage set as a yes/no veto, retaining the reader's passage if allowed. A passage veto sees only that reader's proposal.

| Rule | Original | 100 | 500 | 2,000 |
|---|---:|---:|---:|---:|
| MiniLM + TinyRoBERTa agree | 37 / 18 | 20 / 44 | 21 / 38 | 21 / 47 |
| MiniLM + DeBERTa agree | 41 / 18 | 21 / 40 | 22 / 44 | 22 / 41 |
| TinyRoBERTa + DeBERTa agree | 39 / 20 | 35 / 53 | 35 / 54 | 35 / 58 |
| Two of three readers agree | 43 / 16 | 40 / 23 | 40 / 24 | 40 / 30 |
| TinyRoBERTa gate, DeBERTa selects | 39 / 18 | 48 / 23 | 49 / 30 | 49 / 40 |
| MiniLM + passage veto | 42 / 17 | 21 / 35 | 22 / 45 | 22 / 45 |
| TinyRoBERTa + passage veto | 39 / 21 | 36 / 46 | 36 / 51 | 36 / 54 |
| DeBERTa + passage veto | 42 / 21 | 47 / 25 | 48 / 41 | 48 / 40 |
| MiniLM + full-pool veto | 40 / 10 | 20 / 18 | 21 / 6 | 21 / 2 |
| TinyRoBERTa + full-pool veto | 38 / 16 | 34 / 35 | 34 / 28 | 34 / 37 |
| DeBERTa + full-pool veto | 41 / 18 | 43 / 18 | 44 / 14 | 44 / 11 |
| TinyRoBERTa gate, DeBERTa, always check proposal | 38 / 22 | 46 / 41 | 47 / 53 | 47 / 54 |
| TinyRoBERTa gate, DeBERTa, check disagreements | 39 / 20 | 47 / 41 | 48 / 53 | 48 / 54 |

Giving direct answers and declines equal weight, checking disagreements yielded 291 correct out of 360 scaled trials, compared with 253 for TinyRoBERTa plus Qwen 4B selection and 270 for strict two-reader agreement. It required 50, 44 and 38 binary calls per 120 trials. At 100 documents TinyRoBERTa plus Qwen narrowly led with 89 versus 88. On the original set MiniLM plus Qwen led with 67/72 versus 59/72 for checking disagreements. No method won across every setting.

Using `--validation tests/tmp/scale-v1` restricts voting to four validation events. The disagreement rule had 10 / 8, 11 / 8 and 11 / 10 out of 12 per category. These cases already contributed to the aggregate exploratory comparison. Confirm on independent material before adoption.

The binary model ran 1,765 distinct checks. Direction controls gave negative and positive margins, with a sampled peak of 2,040,397,824 bytes. A single passage took 38 ms on average and all eight took 94 ms, excluding loading. The two-reader combinations are offline simulations. Resident memory, loading, switching and total request time for a production combination remain unmeasured.

For complex questions, the disagreement rule admitted 53/62, 31/40 and 40/40 fully supported trials. It also admitted 14/18, 37/40 and 37/40 incomplete trials. It cannot serve as a reliable sufficiency test for synthesis. The two-reader positive-margin gate without a binary veto admitted all complex trials, including every incomplete one.

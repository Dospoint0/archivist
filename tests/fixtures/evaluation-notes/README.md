# Personal notes control

This frozen sample contains 24 newly written fictional notes across 12 activities. Event aliases combine randomly selected colour or plant names with topics and random four-digit numbers. Several records also use newly sampled eight-character hexadecimal identifiers. No existing personal files, project source, books or QA samples supplied the content. The local MiniLM and Qwen weights predate this sample. Individual phrases may occur in training. Neither training corpus was audited. A case-folded whitespace-normalized comparison found no identical question lines among the 416 earlier expanded, D85 and Babbage cases.

Index only vault/. Keep questions.jsonl outside retrieval. Each answer is one exact source span. The 36 single questions include 12 without event aliases. Each of the 12 pairs has two explicit lines in answer order and needs two different notes. The 24 unanswerable cases ask for missing details, often near plausible distractors. Half omit the event alias. The sample includes corrections, lists and fragments but has short documents, frequent explicit identifiers and no open-ended synthesis. Keep it separate from prior scores. Reserve fresh examples for confirmation after tuning.

## MiniLM baseline

With the [pinned reader files](../../../docs/research/retrieval-benchmark.md#cpu-reader-control) installed, run the following from the repository root.

```sh
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m scripts.benchmark_notes
```

The four-thread CPU run ranks all notes independently for each question line using BM25 and gives MiniLM the top whole note. It keeps the previous positive-margin threshold. Results overwrite tests/tmp/expanded/notes-reader.jsonl. Score every part jointly. A cited match requires normalized answer text and the correct file. An anchored match also needs the exact character offsets. Abstention requires an empty prediction.

| Cases | All required notes retrieved | Exact and cited | Exact offsets |
| --- | ---: | ---: | ---: |
| Single, no alias (12) | 12 | 10 | 10 |
| Single, with alias (24) | 22 | 19 | 14 |
| Two parts (12) | 10 | 9 | 7 |
| Total (48) | 44 | 38 | 31 |

The reader declined 13/24 negatives (6/12 without aliases, 7/12 with aliases). It selected the old 18-minute timer setting after a correction to 11 minutes and supplied 27 km for a missing duration. Some strict failures were short but informative spans such as “17” for “bay 17”. The first run took 1.50 seconds summed over 72 cases including lexical retrieval and excluding model loading. The loader reported the same two unused pooler tensors as before. Different retrieval and question distributions preclude a direct speed or quality comparison to the expanded study.

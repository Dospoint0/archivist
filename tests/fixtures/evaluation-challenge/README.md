# Babbage evidence challenge

Charles Babbage, [On the Economy of Machinery and Manufactures](https://www.gutenberg.org/ebooks/4238), Project Gutenberg 4238, transcribed by Charles Aldarondo. The catalog identifies the book as public domain in the USA. The text was updated on 2020-12-27 and retrieved on 2026-12-18. This is a text-only supplement. Keep the two-book D85 benchmark and its scores separate.

## Reproducing the snapshot

- [UTF-8 source](https://www.gutenberg.org/cache/epub/4238/pg4238.txt) SHA-256 `1458a16f6598407b6f6a9fbb1a002ed239622a104b10b9ab6e9821aa2c871489` before newline conversion.
- Normalize line endings to LF. Take the 35 chapters from line 342 through line 11841 inclusive. Exclude the preface, end marker and distribution notices. Split at whole lines matching `Chapter [0-9]+`. Join each chapter title's physical lines with spaces to form the H1 `# Chapter N. Title`. Insert one blank line before the body. Strip only surrounding newlines from the body and append one LF. Preserve internal wrapping, spelling, footnotes and tables.
- Index only `vault/`. The snapshot SHA-256 using the sorted chapter digest and relative path convention in `scripts/benchmark_gguf.py` is `d7c353618b6539c1f723e29e865b3aca1dc81e10ae46ec1edf7c9b8a8bc30638`.

## Question labels

The 40 questions have 52 reference facts. The original JSONL shape is retained. A single-chapter question may require multiple facts. All facts are required, while sources within one fact are alternatives. Each quote is a contiguous raw substring. Use the question and ID for inference and reserve the answer key and kind for offline scoring. The existing two-book runner requires separate challenge support.

| IDs | Difficulty | Focus |
| --- | --- | --- |
| 01–10 | Basic | Direct details and a table lookup |
| 11–22 | Intermediate | Mechanisms, contrasts and qualifications |
| 23–30 | Advanced | Calculations, assumptions, table columns and observation versus prediction |
| 31–34 | Advanced | Joint evidence across chapters |
| 35–40 | Unanswerable | Relevant context that omits the specific information requested |

Reference calculations use the author's figures. For 23, 1,440 minutes divided by 0.5 gives 2,880. For 24, 5,000 divided by 100 gives 50. For 25, compare 2,300 with 1,000 and preserve the lower-bound qualifier. For 26, the increase of about 20 over 100 is about 20 percent. For 28, 140 minus 25 gives 115 percentage points. For 29, 28,736,398 minus 26,252,620 gives 2,483,778.

## Frozen evidence study

The measured pass includes all 80 D85 questions (88 facts, 8 unanswerable)
and all 40 challenge questions (52 facts, 6 unanswerable). Keep separate
indexes and scores. Report by book and kind. Keep each family together,
including 09/29/40, 26/27 and 10/30/35. The raw question files, including
IDs, order, answers and alternative sources, are pinned by SHA-256 in
`test_evidence_study_question_snapshots`. Version any future revision separately.

D85 was used in prior benchmarking, including a 12-question smoke test.
The challenge was authored and reviewed against the text before any study
run. Neither is blind to the developers. Hold both out from tuning from
this freeze onward. Use only question text for inference and opaque IDs
for tracking. Keep kinds, answers and reference locations out of retrieval,
candidate generation and prompts. Lock methods, thresholds, budgets and
prompts before measuring. Disclose subsequent changes as exploratory.

### Development only

Use these invented notes as a separate miniature corpus for tuning and
pilots. Never index them with the books or count them in measured passes.

| ID | Note |
| --- | --- |
| A | Mira booked Room Blue for Tuesday. |
| B | Jo booked Room Blue for Thursday, not Tuesday. |
| C | Room Blue has 18 seats. |
| D | Mira expects 15 guests on Tuesday. |
| E | Room Green has 24 seats. |

| Development question | Required evidence and outcome |
| --- | --- |
| Who booked Blue for Tuesday? | A, Mira. B alone cannot establish this. |
| Did Jo book Blue for Tuesday? | B, explicitly no. |
| How many seats would remain in Mira's Tuesday room if only her expected guests attended? | A + C + D, 18 minus 15 gives 3. E is the wrong room. |
| How many guests actually attended on Tuesday? | Abstain. D is an expectation. |
| What time does Jo's booking start? | Abstain. B supplies only a day. |

### Offline review

- Check each citation and contiguous slice against its snapshot, including
  line breaks. Score exact items and relevant items separately over selected
  items. Flag misleading excerpts (wrong referent, omitted qualification or
  contrary context) and redundancies even when copied exactly.
- At retrieval, candidate and selection stages count distinct supported
  facts over expected facts. Accept any listed source per fact. Credit an
  unlisted equivalent only after recording its exact location and rationale
  and applying the ruling across methods. Require all premises together for
  question success. Record missing premises by stage. Duplicate support
  earns no extra credit.
- For 09 and 29 require column identity and the relevant rows. Counts are
  approximate. For 30 distinguish the committee's boiling observation in
  note 5 from the main text's steam prediction. For 31–34 require both
  chapters and a valid connection. Demand may absorb only part of displaced
  labour. Lower unit cost can enable cheaper sales without guaranteeing them.
  Speed control can aid durability. Verification cost to buyers and durability
  as a price influence are distinct.
- Judge each explanation separately against its selected evidence. Check
  attribution, arithmetic, units, assumptions and uncertainty. Record unsupported
  conclusions even with complete evidence. An unverified explanation earns
  no verification credit.
- Count explicit abstentions on unanswerable questions over all unanswerable
  questions. Record false answers separately. For 35–40 the missing details
  are measured steam depth (35), platform weight (36), lad's name (37),
  pump pressure for that duration (38), blanket price (39) and engine serial
  number (40). One atmosphere concerns the earlier tanning method. The table
  reports averages of monthly best engines, without individual identifiers.
- Report answerable coverage and complete support over all answerable
  questions. Distinguish abstention on answerable items from missing runs,
  errors and empty selections. None earns success. Show counts and denominators,
  leaving zero-denominator ratios undefined. Compare passes separately using
  paired questions. Repeats do not increase the sample size.

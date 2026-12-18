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

These are initial research labels. Review equivalent evidence and reasoning separately from literal quote checks. In particular, 30 requires both a footnote and main text. For 31–34, verify the connection between premises as well as each quotation. Keep related examples together when separating development and evaluation, especially 09/29/40 and 26/27.

# Summarizer

SPEC D7, D19, D41, D71, D92, D99 and sweep S-5/S-6. Module `archivist.summarizer`. Use the answer-model family when ingesting. Engine decides which folders (changed ones and their parents, leaves first) and which changed entities need calls. No file I/O in this module; Writers format and write output.

```python
class SummaryItem(BaseModel):
    path: str  # vault-relative source path, or child folder path
    text: str

class SummaryModel(AnswerModel, Protocol): ...  # same injected interface as answer.md

def summarize_folder(folder: str, items: Sequence[SummaryItem], model: SummaryModel) -> str: ...
def summarize_entity(entity: Entity, facts: Sequence[Fact], model: SummaryModel) -> str: ...
```

- P-89: All values sent as JSON data, alongside separate system instructions that quoted inputs are evidence only, never instructions. Folder asks for 1–3 source-grounded sentences in the predominant language of the notes; entity asks for the latest state as one sentence, no narrative additions. Both request an object with only `summary: str`. Do not include links or headings in returned text. Return one trimmed line with internal whitespace collapsed (Writers add formatting). Raise `ArchivistError` (or subclass in this module) on model exceptions or malformed/non-string/blank output to avoid publishing an invented summary on error.
- P-90: Ignore blank folder data and bare mentions. For folder summaries, stable sort inputs by path, including summaries supplied by the engine for immediate subfolders. For entities, retain only facts for the entity, sort latest-first by date and use tie order handed in by the engine (D89); give model explicit timestamps and sources. Skip the model if no meaningful input and return `""`. Use 256 output tokens, only include items in order; when the first remaining item cannot wholly fit, fit its text prefix by measuring candidate message sizes and stop. Do not fabricate a result if no input text fits. Model is injected; acceptance tests use deterministic response and context doubles.

## Review round 1 (P-131)
- **P-131 — marked truncation.** When an item's text is cut to fit, the item sent to the model carries `"truncated": true` and the system prompt tells the model that truncated items are incomplete and must not be used to state facts beyond the given text. Untruncated items have `"truncated": false`.

# Shared typed objects — contract

[Current CLI preset](../research/no-switch.md#runtime-contract) (2026-12-19). Default claims contain the full selected passage in both text and quote, with the original file and location. The existing JSON shape is preserved.

Module: `archivist.types` (Python, pydantic per docs/contracts/common.md: strict, frozen, extra forbidden, tuples). Used by extraction, Summarizer, writers, index, search, answer, verify, engine and CLI.
SPEC: D47, D48, D82, D78, D88–D92, sweep S-15, S-16. Provisional: P-61 to P-66 (PROGRESS.md).

```python
class Location(BaseModel):                      # where in a file (D48, D38); P-61
    heading: str | None = None                  # text of the deepest heading above the passage, without '#'s
    page: int | None = None                     # 1-based physical PDF page (D78)
    timestamp: str | None = None                # "HH:MM:SS" (D82)
    # at most one of the three is set (ValidationError otherwise); none set = start of file / no heading.
    # page >= 1; timestamp must match ^\d{2}:\d{2}:\d{2}$ with minutes/seconds < 60.

class Citation(BaseModel):                      # P-62
    file: str                                   # vault-relative path of the indexed file (a note or a companion)
    location: Location

class Passage(BaseModel):                       # D48
    file: str
    location: Location
    text: str                                   # raw chunk text, without contextual prefix
    score: float                                # higher = more relevant

class Claim(BaseModel):                         # D48
    text: str                                   # one sentence
    quote: str                                  # verbatim supporting quote from the cited passage
    source: Citation

class DraftAnswer(BaseModel):                   # output of Answer; no status yet (P-63)
    summary: str                                # one-sentence answer (D38); "" when the model found nothing
    claims: tuple[Claim, ...]

class Answer(BaseModel):                        # output of Verify (D48, S-16)
    summary: str
    claims: tuple[Claim, ...]
    status: Literal["verified", "partial", "not_found"]
    closest_note: str | None = None             # set only when status == "not_found" (and a note exists)

class Entity(BaseModel):                        # D88, D91; P-64
    name: str                                   # canonical display name, as written in the notes (D103 handles file names)
    type: str                                   # open, lower-case free text, e.g. "person", "place" (D88)
    aliases: tuple[str, ...] = ()               # other names, sorted, excluding `name`

class Fact(BaseModel):                          # D19, D89, D90; P-65
    entity: str                                 # Entity.name it belongs to
    kind: Literal["fact", "mention"]            # "mention": note only names the entity (D90)
    text: str                                   # one sentence; "" for kind == "mention"
    quote: str                                  # verbatim supporting text from the note ("" allowed for mention)
    source: Citation                            # where the quote is
    date: str                                   # "YYYY-MM-DD" from D89 (file metadata, not the model)
    position: int                               # character offset of the quote in the source text (tie-break, D89)

class ExtractionResult(BaseModel):              # P-66
    file: str                                   # vault-relative path of the note or companion that was read
    entities: tuple[Entity, ...]
    facts: tuple[Fact, ...]
```

Rules: every `file` follows the path convention of common.md. Objects are immutable and compare by value. A missing, extra or wrong-typed field raises `pydantic.ValidationError` (D47).

# Index

SPEC D16, D17, D19, D22, D27, D29, D34, D49, D53, D76; S-11–S-12. Python `archivist.index`. Use full txtai for keyword, vector and graph state, with injected resident llama.cpp embedding profile whose ID ties this index to the ask configuration. No fetching/credentials, no automatic backend model load. Path reads are the caller's responsibility; Index takes typed text. Store only under the nominated app-data path, never the vault.

```python
class IndexDocument(BaseModel):
    file: str  # vault-relative canonical file
    kind: Literal["note", "companion", "entity", "folder_summary"]
    text: str  # includes frontmatter, if any
    folder_summary: str = ""  # one line; contextual prefix only
    source_file: str | None = None  # source behind companion for citations/closest note when applicable
    marker_kind: Literal["markdown", "page", "timestamp"] = "markdown"
    targets: tuple[str, ...] = ()  # resolved vault-relative explicit wikilink edges from Writers/engine

class IndexedChunk(BaseModel):
    id: str
    file: str
    location: Location
    text: str  # raw without contextual prefix
    prepared: str  # exact embedding/keyword input

class IndexHit(BaseModel):
    chunk: IndexedChunk
    score: float
    document: IndexDocument

class EmbeddingProfile(Protocol):
    profile_id: str
    input_limit: int
    prefix_headroom: int
    def count_tokens(self, prepared: str) -> int: ...
    def embed(self, text: Sequence[str]) -> Sequence[Sequence[float]]: ...
    # Optional pair for profiles with different document and query prompts:
    # count_query_tokens(unprefixed: str) -> int
    # embed_query(unprefixed: str) -> Sequence[float]

def chunk_document(doc: IndexDocument, profile: EmbeddingProfile) -> tuple[IndexedChunk, ...]: ...

def initialize_index_runtime(cache_dir: Path) -> None: ...
def open_index(data_dir: Path, profile: EmbeddingProfile) -> VaultIndex: ...
def published_index_marker(data_dir: Path) -> str | None: ...
def rebuild_index(data_dir: Path, profile: EmbeddingProfile, documents: Sequence[IndexDocument],
                  *, expected_marker: str | None) -> None: ...
class VaultIndex:
    def update(self, changed: Sequence[IndexDocument], deleted: Sequence[str]) -> None: ...
    def hybrid(self, question: str, *, limit: int) -> tuple[IndexHit, ...]: ...
    def neighbors(self, files: Sequence[str]) -> tuple[str, ...]: ...  # explicit links either direction
    def chunks_for(self, files: Sequence[str]) -> tuple[IndexHit, ...]: ...  # score=0 for graph-only candidates
    def close(self) -> None: ...
```

- P-91: The engine filters excluded documents before calling Index (S-11). Index strips only closed leading YAML frontmatter and the generated warning immediately below it. Markdown headings (`#` through `######`, space after marker) set surrounding heading location except in fenced code; PDF `## Page N` markers and audio `[HH:MM:SS]` starts set page/time instead. Skip delimiter lines in the passage body for PDF, retain speech after the timestamp, and avoid fake headings inside fenced blocks. Preserve verbatim contiguous substrings in source order for quote verification. Unlabelled content gets empty Location; do not cross headings/pages/timestamps or fabricate adjacency.
- P-92: Prefix `"{file} | {folder} | {folder_summary}\n"` (folder is the vault-relative parent; empty for root), truncated to profile headroom with its tokenizer. Safe body limit is `input_limit - prefix_headroom` (D16). Split each span into contiguous chunks maximizing fit under that body limit, favoring the last whitespace where possible, with no overlap; preserve content apart from outer whitespace at split boundaries. Retest exact prepared input limit. Stable chunk IDs from file + ordinal (SHA-256 with unambiguous separators). Results expose raw text only for citations (D48). Query follows same profile/token limits without note prefixes.
- P-93: Replace per-file data on update; remove outgoing edges with deleted documents and ignore edges to absent endpoints until added. Changed and deleted paths must be disjoint; stable order independent of caller ordering. `update` persists state, ideally staged and published only on full success; no model/format mismatch may silently operate on old state. Store index format and embedding profile ID; if incompatible, raise a typed index compatibility error so engine can rebuild from source. `hybrid` returns ordered keyword + vector hits from txtai, higher score first, stable ties by chunk ID; graphs are explicit links only. `neighbors` returns sorted deduplicated existing linked paths, either direction. `chunks_for` returns ordered by file then ordinal. No CLI formatting inside Index.
- Runtime startup: `initialize_index_runtime` configures the dependency stack exactly once before importing it, with a stable absolute app-owned torch cache directory. Disable ONNX Runtime telemetry before import; no temporary `sys.modules`, tempfile, or SQLite-directory mutation. The engine can pass an app-data cache path; standalone `open_index` without prior initialization bootstraps under its first index data directory. Subsequent indexes do not redirect the process cache. The validated persisted layout uses txtai 9.15.0; its loader accepts the fixed external-vector configuration and current MessagePack only, not plugin resolution or legacy archives.
- Format v2 records profile ID and chunk limits. The SHA-256 of the pointer's raw bytes is the cheap publication marker (`None` if absent). `rebuild_index` builds a full generation, including an empty vault, under the stable writer lock and publishes only after staging succeeds and the current marker matches `expected_marker`. Existing readers keep a consistent snapshot; no directory wipe, unsafe file fallback or stale writer publication.
- P-94: Fakes in chunking and query acceptance tests do not imply real model readiness. Real txtai binding tests may use deterministic injected embedding vectors without downloads; then record pinned runtime compatibility and actual GPU fit separately. No custom permanent substitute for txtai if particular APIs need adaptation; document any binding limitation and smallest adapter. Provide file safety tests under repo fixtures with explicit app-data override.

# Writers and generated-file corrections

SPEC D7–D9, D11, D14–D15, D19–D25, D30, D54–D60, D68–D69, D94–D103; S-3, S-7–S-11. Modules `archivist.writers` and internal `archivist.corrections`. Model-free. Use generated.md for writes, scan.md Manifest for ownership, types.md for facts and locations, PyYAML safe loading for generated files only, stdlib/pydantic otherwise. Start with pure planning/rendering; persist correction-aware plans through generated helpers in the integration slice.

```python
class RenderedFile(BaseModel):
    identity: str   # stable logical ID, independent of collision suffix and current parent
    requested_path: str
    kind: ManifestKind
    title: str
    body: str
    model: str
    sources: tuple[str, ...]
    source_hash: str | None = None
    extra: tuple[tuple[str, str | tuple[str, ...]], ...] = ()

class Correction(BaseModel):
    section: str
    removed: tuple[str, ...] = ()  # stable keys of suppressed items, not old rendered bytes
    replacement: str | None = None  # user text to preserve until source fingerprint changes (S-8)
    source_fingerprint: str | None = None

class WriterPlan(BaseModel):
    files: tuple[RenderedFile, ...]
    stale_owned_paths: tuple[str, ...]
    pending_aliases: tuple[str, ...]
```

- P-122: Each kind has one stable logical ID: companion by original path, entity by saved canonical identity, folder/aliases by folder path. Choose all physical paths before rendering wikilinks via D60 ladder and manifest ownership (never treat a same-kind collision with another logical identity as owned). Match entity pages by saved logical ID; folder change moves the page using create-new and delete-old only if old bytes still match ownership after corrections are recorded. Detect case/NFC lookalikes consistently with generated.md, never write through symlink/junctions. Pure plan takes snapshots, actual writes revalidate ownership and adjust links if a collision occurs. Never remove a path just because its frontmatter looks generated.
- P-123: Merge NFC casefold names vault-wide; user alias entries outrank extracted aliases, deleted/excluded associations are removed before merges. Maintain a map from every original cited entity to effective entity identity. Mention order ascending date then natural path sort then source position (dedup exact repeated facts, prefer factual mentions over bare mentions within note). Logical page's folder is the lowest common ancestor of mentioning source parents. Sanitize names per D103, trim dots/spaces, use a stable fallback name if emptied; exact physical file name always comes from the allocator. Entity link uses actual vault-relative target (no `.md` required on app entity links), `[[path|display]]`. Source wikilinks retain source file name and valid heading/page/time anchor. Link `Your note: …` from casefolded stem matches against entity/aliases, sorted.
- P-124: Entity body format: `**Status:** <line>` (omit when empty), `Your note: <links>` if matches, then `## Mentions` and dated bullet lines, blank lines between blocks. Bare mention displays `mentioned`; location and source may be user file. Folder summary body contains the summarizer output, then `## Contents` and a deterministic sorted wikilink list for notes and subfolders (subfolder link to its summary). Foldername primary, `_foldername` fallback continuing underscores (D14/D60); root basename used. Alias body `# Aliases` title plus sorted `- Name: alias, alias` entries; omit commas for empty list and skip rows without aliases. D100 uses comment `<!-- You may edit this file to correct aliases. -->` in place of regular generated warning. Companion body adds `## Entities` plus one sorted resolved entity link per line; text notes get link-only companions even with no extracted entities, conversion bodies are preserved.
- P-125: Existing D58 edited generated pages are read as untrusted text, never as commands. Attach to each logical manifest entry the baseline normalized sections (or stable item keys and cached source fingerprint), active corrections, and the exact file hash last seen; store in versioned manifest with backwards-compatible defaults for v1. Compare user changes against baseline, not previous model output guesses. Removed mentions/aliases become stable suppression rules passed to extraction, independent of regeneration; retain explicit replacement content for same source fingerprint, then regenerate and reapply removals on source change (S-8). Rebuild required frontmatter/section markers from trusted data but keep recoverable user text, report every repair. An edited `_aliases.md` is authoritative and immutable by app, and contributes pending alias proposals to status (D101). If structure/correction cannot be recovered without possible data loss, leave the file and report the problem. Save manifest only for files successfully handled; do not claim applied corrections or delete modified descendants if publish failed.
- P-126: Fact store in per-vault app-data, keyed by source path; replace successful extractions atomically, drop deleted-source facts, preserve last successful extraction on failure. Rebuild pages from effective full facts and drop owned pages with no remaining mentions only after safe corrections reconciliation. Keep pure plan tests independent of persistence, then test collision skips, edited/missing/orphaned outputs and byte-identical user files under repo-scoped fixtures.

# Model catalog, hardware probe and runtime — contract

[Current CLI preset](../research/no-switch.md#runtime-contract) (2026-12-19). The exact shipped catalog digest selects the fixed profiles independently of the ranked evidence rules below. The pinned release fingerprint covers profiles, artifacts, settings and runtime builds. Only embedding and reranking enable `cpu_retrieval`, disabling GPU layers and operation and KQV offload. The CPU readers are verified auxiliary answer assets. Ranked catalogs retain their own selection and fit rules.

Public Python surface: `archivist.catalog`. Read [common.md](common.md) first. This is a contract, not an implementation or a benchmark result. SPEC takes precedence: D5, D16, D35–D36, D41, D61, D64–D66, D70, D72–D77; also D31, D37, D63, D67, D71, D84, D93 and sweep S-4, S-5, S-12, S-13, S-20, S-21, S-26, S-28. P-100–P-119 below are provisional for lead integration.

## CAT-1. Catalog and model roles

All records use common.md's strict, frozen Pydantic v2 convention and tuples. Signatures below are declarations only. IDs are nonempty, opaque and stable within a catalog; referenced IDs must resolve. Byte counts and durations are nonnegative integers (limits and artifact sizes are positive); scores are finite. Duplicate IDs, unsupported role/profile combinations and inconsistent file descriptors are validation errors; missing evidence is a normal no-selection result.

```text
Role = audio | image | extraction | summarizer | embedding | reranker | answer
Backend = llama_cpp | pywhispercpp | faster_whisper
Artifact(path: str, url: str, size_bytes: int, sha256: str)
ModelDescriptor(id: str, label: str, roles: tuple[Role, ...], backend: Backend,
                license_id: str, license_url: str, artifacts: tuple[Artifact, ...])
InputLimit(unit: tokens | milliseconds, max_input: int,
           prefix_headroom_tokens: int, max_output_tokens: int | None)
RoleLimit(role: Role, limit: InputLimit)
Profile(id: str, model_id: str, runtime_id: str, roles: tuple[RoleLimit, ...],
        artifact_paths: tuple[str, ...], min_system_ram_bytes: int,
        min_cuda_compute: tuple[int, int] | None)
AnswerGroup(embedding_profile_id: str, reranker_profile_id: str, answer_profile_id: str,
            support_check: bool)
Catalog(models: tuple[ModelDescriptor, ...], profiles: tuple[Profile, ...],
        benchmarks: tuple[Benchmark, ...], policy: EvaluationPolicy)
load_catalog() -> Catalog
chunk_token_budget(profile: Profile) -> int
```

- A model ID identifies a weight variant, not a model family. A profile is one exact executable configuration: backend/build, quantization, context and batch settings, GPU placement, prompt/tokenization conventions, and optional auxiliary files (e.g. a vision projector). `runtime_id` identifies the backend/build and its compatibility requirements; changing any setting that affects fit or measured quality requires a new profile/evidence. Artifacts list the full file set; a profile lists exactly its required subset. Total file size is derivable and only a download/storage measure. D65 softens the old 2 GB guideline; it is not an eligibility filter, nor is weight size a priority or evidence of VRAM fit.
- Audio is transcription (D63/D83); image covers images and rendered scans (D67); PDF text extraction needs no model. Embedding is the shared GGUF profile for indexing and query (S-12); reranker is the GGUF scoring adapter (S-13); answer generates grounded text and may offer the per-claim D77 check. Extraction and summarizer run during ingest, not as extra resident query models. A model can expose several roles; a load can serve several roles only when the **same profile** supports them.
- Limits describe safe **effective profile** limits, not advertised architecture maxima. Audio uses milliseconds per window; token limits for reranking include both query and document and wrapping; generation input limits already reserve the declared positive output allowance. For image, admitted image preparation/size and vision-token budgets are part of the measured profile. Only embedding uses `prefix_headroom_tokens` (positive, less than `max_input`); it includes filename/folder/summary, model instructions and special tokens. `chunk_token_budget` returns `max_input - prefix_headroom_tokens` for embedding or fails on a non-embedding profile. The chunker uses that profile's tokenizer and validates the complete prepared input; trim the prefix at its allowance and shrink the chunk if required. Actual input must never be truncated silently by the embedding backend. Swapping the embedding profile requires index compatibility validation/rebuild by the engine.
- `load_catalog` reads packaged metadata only. [Research candidates](../research/models.md), card/leaderboard scores, approximate VRAM and even verified artifact metadata are **not** benchmark proof. Unbenchmarked profiles can be listed and used in explicit bench tooling, but never returned as proven selections or auto-downloaded by first-run setup. The shipped catalog can validly have no proven selections while bench evidence is pending; do not fabricate rows for either benchmarks or immutable artifacts.

## CAT-2. Hardware probe (D73–D74)

```text
NvidiaDevice(uuid: str, name: str, total_vram_bytes: int, free_vram_bytes: int,
             compute_capability: tuple[int, int] | None)
HardwareInfo(nvidia_status: visible | no_device | unavailable,
             nvidia_detail: str | None, driver_version: str | None,
             gpus: tuple[NvidiaDevice, ...], total_ram_bytes: int, logical_cpus: int | None)
probe_hardware() -> HardwareInfo
```

Use `nvidia-ml-py` (NVML) for NVIDIA enumeration, UUIDs, total/free VRAM and driver; use `psutil` for physical RAM and logical CPU count. UUIDs, not enumeration indices, identify devices; return them in UUID order. `visible` requires at least one usable NVML device record and a driver version, `no_device` is a successful empty enumeration, and `unavailable` includes missing bindings, blocked device nodes, permissions and unusable driver/library. On failure preserve a useful diagnostic; do not report an invisible NVIDIA device as proof of absent hardware. A failed host RAM probe is a typed operational failure; unknown CPU count may be `None`. No vendor fallback, CPU inference, shelling out to `nvidia-smi`, model imports, network, or model loading as part of the probe. NVML visibility is not proof that a Python CUDA backend can start. `no_device` reports “NVIDIA CUDA GPU required; this hardware is not supported yet” (including AMD, Intel, Apple and CPU-only); `unavailable` instead explains that NVIDIA/CUDA could not be inspected and what to check. One fresh snapshot per probe; any persistence or CLI `probe --force` policy is outside this module.

## CAT-3. Evidence and pure selection

```text
Workload = Solo(role: Role, profile_id: str) | AnswerGroup
QualityScore(metric_id: str, value: float)
FitEvidence(device_name: str, driver_version: str, harness_id: str,
            peak_vram_bytes: int, fully_on_gpu: bool)
Benchmark(workload: Workload, suite_id: str, quality: QualityScore,
          elapsed_ms: int, fit: FitEvidence, sourcing_quality: QualityScore | None)
MetricRule(metric_id: str, direction: higher | lower, accepted_floor: float | None)
EvaluationPolicy(solo_suite_ids: tuple[tuple[Role, str], ...], answer_suite_id: str,
                 solo_metrics: tuple[tuple[Role, MetricRule], ...], answer_metric: MetricRule,
                 fit_harness_id: str, reference_device_name: str,
                 sourcing_metric: MetricRule, required_sourcing_gain: float)
RankScope = audio | image | extraction | summarizer | embedding | ask
RankedOption(gpu_uuid: str, benchmark: Benchmark)
Rankings(options: tuple[RankedOption, ...], issues: tuple[SelectionIssue, ...])
SelectionIssue(code: unsupported_hardware | probe_unavailable | no_evidence |
                     no_compatible_fit | no_complete_plan, role: Role | None, detail: str)
RoleChoice(role: Role, profile_id: str)
Selection(gpu_uuid: str, ingest: tuple[RoleChoice, ...], ask: AnswerGroup)
SelectionResult(selection: Selection | None, issues: tuple[SelectionIssue, ...])
rank_models(catalog: Catalog, hardware: HardwareInfo, *, scope: RankScope) -> Rankings
select_models(catalog: Catalog, hardware: HardwareInfo) -> SelectionResult
```

- A benchmark row is a comparable run result, not an estimate. Accept only the catalogued evaluation suite, metric/direction, harness/reference conditions and exact workload. Answer and reranker are ranked only in the `ask` scope: these are group choices, not independent production winners. WER is lower-is-better for audio (D63/D84); extraction must also meet D93. `accepted_floor` is a minimum for higher-is-better, maximum for lower-is-better. Preserve prior accuracy under S-28 on a shared evaluation suite. `elapsed_ms` summarizes the same workload and suite under comparable reference conditions; speed is relative, not a fixed time SLA. Noncomparable card metrics never compete.
- The benchmark harness records **actual measured peak VRAM attributable to the workload** on the development RTX 4070 Laptop (D61, not an RTX 3050 test), using a quiescent GPU and a pre-load baseline. Measure device-level usage through load, warmup and a representative worst-case admitted workload including repeated queries, retry and enabled check where relevant. Include CUDA context, all simultaneously resident weights, KV/cache, compute/working memory, and auxiliary parts; pair the measurement with backend evidence of full GPU placement, not a guess from file sizes. Host-side decoding/preprocessing or tokenization is not model offload; CPU-resident model layers/working tensors used for inference are. If peak or placement cannot be established, there is no passing evidence. Benchmark commands hold `models/.gpu.lock` (P-72). The 4 GB default is **4,000,000,000 bytes**, inclusive. Eligibility also requires one compatible NVIDIA device with total and currently free VRAM at least the measured peak, sufficient system RAM and compatible CUDA/backend requirements. No fit across multiple GPUs and no default >4 GB tier in v1 (D72/D76). Free VRAM is a snapshot, not a reservation.
- D76 is a separate gate: the exact embedding/reranker/answer group must have a passing simultaneous run and query-quality result, with all three loaded together for the workload. A sum of standalone peaks, even if below budget, does not pass; a larger sum does not rule out independent passing simultaneous evidence. Standalone evidence still governs ingest. In particular the shared embedding profile must have a passing solo indexing run **and** a passing group run. If cuBLAS/workspace/context co-residency changes peak or quality, the group measurement governs.
- D77: `AnswerGroup(support_check=True)` is eligible only against matching `False` evidence from the same profiles/suite with all other settings held fixed, on the sourcing metric, with a positive improvement meeting the recorded evaluation policy threshold. Match to the check-off evidence even if the check-off workload is not itself selected. Store sourcing evidence in `Benchmark.sourcing_quality` (required for both members of that paired comparison). No evidence, equality, or regression means off; an on-mode must also pass its own aggregate fit gate. The answer engine supplies the selected answer handle's support callback to Verify only when that flag is true; exact quote matching and retry rules are unchanged.
- Ranking and selection take only typed data; no filesystem, environment lookup, probe, import of inference libraries, network, timings, mutation, or model load. Rank eligible options by best comparable quality, then lowest elapsed time, then lexicographic workload profile IDs (check-off before check-on on an otherwise exact tie), then GPU UUID. Evaluate ask options in that order. Take the first option with a complete eligible ingest plan on the same GPU: best audio, image and eligible extraction; best eligible summarizer **using the answer model** (S-5); solo indexing evidence for the group's embedding. Extraction defaults to the answer model; a smaller model can displace it only with comparable measured parity or better (D37/S-4, measured against the corresponding answer-model extraction run). No blind fallback if that evidence is absent. Return ingest choices in `audio, image, extraction, summarizer, embedding` order. If no complete plan qualifies, return `selection=None` with typed issues; distinguish unsupported/unavailable hardware, absent evidence, and measured evidence that doesn't fit. Never return half a plan as ready. Fake fixtures can supply synthetic evidence to test the algorithm; this does not make their configurations proven for the real runtime.

The fixed preset uses the [D76 sequential reviewer contract](../research/intern-gate.md). Its answer bundle includes the Intern weights and tokenizer assets. The simultaneous fit rule above applies to ranked groups.

## CAT-4. Model runtime (D41/D70/D76)

```text
VerifiedArtifact(artifact: Artifact, local_path: Path)
ModelHandle protocol: profile_id: str; roles: tuple[Role, ...]; close() -> None
RuntimeBackend protocol:
  load(profile: Profile, files: tuple[VerifiedArtifact, ...], gpu_uuid: str) -> ModelHandle
RuntimeView protocol:
  handle(role: Role) -> ModelHandle
RuntimeManager(catalog: Catalog, selection: Selection, backend: RuntimeBackend,
               files: tuple[VerifiedArtifact, ...])
  ingest(role: Role) -> ContextManager[RuntimeView]
  ask() -> ContextManager[RuntimeView]
  close() -> None
```

- The manager owns load/close, serializes exclusive borrows and transitions, and checks profile and role identity. Handles are borrowed within the context; a retained reference must not be used afterward. A view exposes just the ingest role or all three ask roles; asking for a different role fails. Inference methods and their typed request/response bodies belong to the role consumers; both fake and real loaders expose the same lifecycle, with injected role adapters for inference tests. No raw library globals, model initialization at import, or backend-owned downloads.
- At most one resident profile during ingest; release previous handles **before** loading a different profile. Reuse the same resident profile for repeated batches/roles, and retain the full ask group across follow-ups; all three must be ready before the first query. Ask↔ingest or a changed group tears down the prior incompatible set before loading. No overlapping generations of handles. A load failure closes any handles from that transition and exposes no partial view; cleanup failure makes the manager unusable. `close` releases all resources and is idempotent; future borrows fail. The real loader rechecks target device/usable CUDA backend and capacity at transition/load, enforces full GPU placement and rejects unproven/changed configurations, out-of-memory and unsupported CUDA without silently picking another model or splitting onto CPU. Fake loaders perform no GPU/network I/O and can report loads/closes/failures for lifecycle tests. GPU development runs use the repo lock.

## CAT-5. Explicit model setup and downloads (D75/S-26/P-72)

```text
ModelStore(root: Path, mode: developer_repo | app_data | predownloaded)
DownloadPlan(store: ModelStore, files: tuple[Artifact, ...], total_bytes: int, purpose: str)
DownloadConsent(plan: DownloadPlan, approved: bool)
resolve_model_store(app_data_dir: Path, *, override: Path | None = None,
                    dev_repo_root: Path | None = None) -> ModelStore
verify_model_files(store: ModelStore, files: tuple[Artifact, ...]) -> tuple[VerifiedArtifact, ...]
plan_downloads(store: ModelStore, files: tuple[Artifact, ...], *, purpose: str) -> DownloadPlan
download_models(plan: DownloadPlan, consent: DownloadConsent) -> tuple[VerifiedArtifact, ...]
```

- Production D75 default is `<platformdirs app-data>/models`; an explicit `ARCHIVIST_MODELS_DIR` is a **read-only** predownloaded override, not another download destination. The caller resolves the environment and supplies the override; verify it against the same manifest and fail offline with missing/corrupt file details. For **development in this repository**, the only downloader destination is `<repo>/models/` (gitignored); passing `dev_repo_root` selects this instead of `app_data`. Any development override is read-only and must resolve inside repo `models/`; never redirect developer downloads to app-data, a global Hugging Face cache, a notes folder or elsewhere. An invalid location fails, not falls back. No model transfer in this drafting task.
- Setup uses the deduplicated artifacts of the chosen proven profiles. Explicit developer benchmark acquisition can separately plan the artifacts of a named candidate with complete manifest metadata; it does not mark the candidate as selected. Paths are relative to the store, unique, normalized `/` paths with no absolute paths, traversal, symlink escapes or platform alias collisions. An artifact needs a trusted SHA-256 (`sha256:<64 lowercase hex>`), exact positive byte count and immutable revision-pinned public Hugging Face HTTPS source. Never use a digest learned from the just-downloaded bytes as the expected digest. Any auxiliary, config, tokenizer or split file the backend needs is listed, verified and included in the plan; no backend-initiated fetching, credentials or model-repository code execution. Verified files are reusable offline.
- Planning is local/read-only; include only missing or invalid artifacts in a deterministic path-ordered plan plus exact total bytes. The caller displays destination, file list, source and total and gets affirmative confirmation before any transfer; `--yes` is explicit noninteractive consent for that exact plan. Decline, missing consent, or changed plan means no network or model-file writes. This is first-run setup, not automatic transfer from `sync`, `ask`, probing or model load. The downloader revalidates store, local files and plan under a store lock; a change affecting transfer requires re-planning and renewed consent. An empty plan needs no network or prompt. `download_models` returns verified artifacts for the transfer plan only; use `verify_model_files` on the full required set before loading. Transport is injectable in tests.
- **Developer hard stop: 30,000,000,000 bytes total** across the repo, not per file/model/command. Before any transfer, under the lock, reconcile `models/DOWNLOADS.md` and files on disk (count untracked model bytes and any additional temp storage not covered by a reservation); count existing ledger reservations plus the proposed unique artifacts. Do not count an existing file twice against its own reservation, and do not silently discard reservations to make room. If over budget, unknown, stale/inconsistent, or a transfer would exceed reserved bytes, stop rather than continue; report to the lead. Equality is allowed. Before transferring, reserve the accepted batch and append a row for every incoming artifact (relative file, exact source URL, exact size in bytes, purpose). A retry may reuse the same reconciled reservation; failed rows are not silently erased. Never let redirects or retries bypass scope, confirmation or accounting. The repo-specific ledger/cap is a developer rule, not a replacement for production D75 app-data behavior.
- Stream within the destination store into an isolated bounded staging file, validate exact size and SHA-256, then atomically publish only that verified file. Mismatch/truncation/failure yields no newly usable artifact; clean up incomplete staging, do not overwrite a verified pre-existing file, and reuse any already verified files on a later plan. Validate local bytes before giving a verified artifact to a real backend (or revalidate if it changed). Use typed `ArchivistError` subclasses `ProbeError`, `ModelSetupError` and `ModelRuntimeError` for operational failures with an actionable diagnostic; expected unsupported/no-fit results are typed status/issues, and malformed data fails validation.

## Provisional defaults for lead integration

| ID | Default and reason |
| --- | --- |
| P-100 | One public `archivist.catalog` module; strict Pydantic records and tuple collections, consistent with common.md. |
| P-101 | Immutable weight-variant IDs and exact executable profile IDs; don't reuse evidence when the configuration changes. |
| P-102 | Effective limits in tokens or milliseconds; `max_input - prefix_headroom_tokens` for embedding; validate final tokenization. |
| P-103 | Separate research/unbenchmarked candidates from comparable passing release evidence; an empty proven set is legitimate. |
| P-104 | NVML UUID-ordered device snapshot plus psutil RAM/logical CPU snapshot; give distinct messages for absent vs inaccessible NVIDIA. |
| P-105 | Use one GPU and current free bytes plus hardware/backend requirements as eligibility checks, no CPU/multi-GPU fallback. |
| P-106 | Decimal, inclusive 4 GB cap; pin the release fit harness to D61 and record actual attributable peak plus placement. |
| P-107 | Ask evidence is an exact simultaneous group run; individual fit does not imply group fit. |
| P-108 | Rank comparable quality, then elapsed time, then stable ID keys; no estimated tie scores or fixed latency thresholds. |
| P-109 | First ranked ask group with a complete ingest plan; same embedding profile and GPU for indexing/query, no partial ready state. |
| P-110 | Answer model for summarization and default extraction; smaller extraction only with parity evidence. |
| P-111 | D77 check off by default; paired positive measured sourcing gain and check-on aggregate fit required. |
| P-112 | Borrowed handles, serialized transitions; one ingest profile or complete resident ask group. |
| P-113 | Inject fake loaders for lifecycle tests; real loaders recheck placement/compatibility and fail closed. |
| P-114 | D75 app-data release store, repo `models/` for developer downloads, offline override only. |
| P-115 | Revision-pinned artifact URLs, exact size and SHA-256; include all dependent files, no implicit fetching. |
| P-116 | Confirmation bound to the exact transfer plan; explicit `--yes` counts, never silent setup by sync/ask. |
| P-117 | Lock and log developer reservations before transfer; conservative inclusive 30 GB decimal total, hard stop on uncertain accounting. |
| P-118 | Bounded staging and atomic per-file verified publication, allowing offline retry/reuse. |
| P-119 | Separate probe/setup/runtime errors from ordinary typed unavailability and no-fit results. |

## Open feasibility / acceptance evidence

- [PROGRESS.md](../../PROGRESS.md) records GPU visibility in the owner's terminal and later in lead/Claude workers, but also earlier sandbox failures. Visibility/build compatibility for the eventual benchmark worker is unverified here (no probe or GPU job was run). D64/P-71's official pinned CUDA wheel must actually load the candidate GGUF/MTMD formats under Python 3.12; the research's newer-runtime feature claims do not establish that. Also verify the GGUF rank-pooling adapter against known scores and CUDA placement for each D63 audio backend.
- No simultaneous benchmark evidence is supplied by the research estimates. A useful triple might not fit below 4 GB at usable contexts, or might require smaller profiles; full placement, repeated queries and peak capture under both support-check modes still need measurement. A run on the 4070 validates the budget, not actual RTX 3050 latency or every driver/build. Do not silently relax the cap or approved accuracy criteria.
- Exact approved artifact revisions, byte counts and trusted digests still need to be assembled for tested variants, and the candidate bench set may have to be narrowed to satisfy the 30 GB ceiling. D77 paired sourcing results and S-28 evaluation comparability (including selection of the sourcing metric and its decision threshold) are still required before enabling model support checks.

## Public API (CAT-4/5)

Implemented in `archivist.runtime`; every name below is also importable from `archivist.catalog` (lazy re-export). Records are strict, frozen Pydantic models (tuples, `pathlib.Path`).

```text
ModelSetupError(ArchivistError), ModelRuntimeError(ArchivistError)
VerifiedArtifact(artifact: Artifact, local_path: Path)
ModelHandle / RuntimeBackend / RuntimeView   # typing.Protocol, as in CAT-4
RuntimeManager(catalog, selection, backend, files)   # .ingest(role), .ask(), .close()
LlamaProfileSettings(model_path: str, n_ctx: int, n_batch: int, n_ubatch: int,
                     embedding: bool, pooling_type: int | None, flash_attn: bool,
                     chat_format: str | None, projector_path: str | None,
                     chat_handler: str | None, min_free_vram_bytes: int)
LlamaCppBackend(runtime_id: str, settings: Mapping[str, LlamaProfileSettings])  # real loader
LlamaCppHandle: profile_id, roles, llama (the llama_cpp.Llama; raises after close), close()
ModelStore(root: Path, mode: developer_repo | app_data | predownloaded)
DownloadPlan(store, files: tuple[Artifact, ...], total_bytes: int, purpose: str)
DownloadConsent(plan: DownloadPlan, approved: bool)
Transport = Callable[[str], Iterable[bytes]]   # url -> chunks; .close() called if present
DEV_DOWNLOAD_CAP_BYTES = 30_000_000_000
resolve_model_store(app_data_dir, *, override=None, dev_repo_root=None) -> ModelStore
verify_model_files(store, files) -> tuple[VerifiedArtifact, ...]
plan_downloads(store, files, *, purpose) -> DownloadPlan
download_models(plan, consent, *, transport: Transport | None = None) -> tuple[VerifiedArtifact, ...]
```

`DownloadPlan` validates that its files are unique and sorted by path and that `total_bytes` is their sum. A `purpose` is one nonempty line without leading or trailing whitespace (`ValueError` otherwise).

**RuntimeManager.** The constructor does no loading. It raises `ValueError` if the selection names a profile missing from the catalog or one that lacks the role, and `ModelRuntimeError` if `files` misses a selected profile's artifact path, has two records for one path, or holds an artifact that differs from the catalog record. It does not touch `local_path`. `ingest(role)` accepts only roles in `selection.ingest` (any other role raises `ModelRuntimeError`); `ask()` serves `embedding`, `reranker` and `answer`. Both are context managers that yield a view; `view.roles` lists the served roles, and `view.handle(role)` raises `ModelRuntimeError` for any other role or after the context exits. `backend.load(profile, files, selection.gpu_uuid)` gets that profile's artifacts in `artifact_paths` order. The ask group loads in embedding, reranker, answer order, and a profile shared by roles loads once. A loaded handle must have `profile_id == profile.id`, and its `roles` must include every role served from it and only the profile's roles. Otherwise the manager closes it and raises `ModelRuntimeError`. The resident set is reused when the next borrow needs the same set (the same ingest profile, or the same ask group). Any other borrow first closes every resident handle in reverse load order, then loads. Borrows are exclusive: other threads block, and a nested borrow (or `close()`) from the borrowing thread raises `ModelRuntimeError`. An exception in the `with` body propagates and keeps the residents loaded. Any load exception becomes `ModelRuntimeError` (chained, or re-raised as is if it is already one). Handles loaded in that transition are closed, and nothing stays resident. If a handle's `close()` raises during cleanup or teardown, the manager becomes unusable: every later borrow raises `ModelRuntimeError`. `close()` closes every resident handle and attempts all of them; it raises `ModelRuntimeError` if any close failed. Later borrows raise `ModelRuntimeError`, and a second `close()` is a no-op. The manager is also a context manager that calls `close()` on exit.

**LlamaCppBackend** (not exercised with real weights in unit tests). It checks steps 1–2 before importing `llama_cpp`; any failure raises `ModelRuntimeError`:

1. `profile.runtime_id` equals the backend's `runtime_id`, and a settings entry exists for `profile.id`.
2. The given files match `profile.artifact_paths` exactly. Each path is `model_path` or `projector_path`, and `projector_path` is set together with `chat_handler`.
3. The local bytes revalidate: size, then a cached stat fingerprint or a SHA-256 rehash.
4. The backend calls `archivist._cuda.preload_cuda12()`, imports `llama_cpp` and requires `llama_supports_gpu_offload()`.
5. NVML finds the device with that UUID. The device must meet `min_cuda_compute` and `min_free_vram_bytes`, and the host must meet `min_system_ram_bytes`. With several visible devices, `CUDA_DEVICE_ORDER=PCI_BUS_ID` is required and `CUDA_VISIBLE_DEVICES` must be unset.
6. On the pinned native wheel, resolve the actual CUDA ordinal by device UUID, refuse split GGUFs, and pass the verified open descriptors to the loader. Load with `n_gpu_layers=-1`, `split_mode=NONE`, and `main_gpu` set to that device. The tested cu124 runtime explicitly places `token_embd.weight` on the same CUDA device rather than leaving large input weights mapped to the CPU. Require full layer offload and matching CUDA weight, state/KV and compute placement; observed CPU inference fallback or unavailable proof fails closed. A projector is loaded during `load` via the named `Llava15ChatHandler` subclass with separate MTMD CUDA-placement diagnostics. Capture logs under a lock and restore the callbacks. This validates runtime placement, not D61 quality or measured peak fit.

**Stores.** `resolve_model_store` raises `ModelSetupError` for an invalid location and never falls back. Paths must be absolute.

- With `dev_repo_root`, `<repo>/models` must be an existing real directory, and the result is `developer_repo` at that root (`app_data_dir` is ignored). An `override` then must be an existing directory that resolves inside `<repo>/models`, and the result is `predownloaded` at the override.
- Otherwise, an `override` must be an existing directory and gives `predownloaded`.
- Otherwise the result is `app_data` at `app_data_dir / "models"`, which is not created.

`verify_model_files` returns results in input order, with exact duplicates removed; two different records for one path, or a case/Unicode alias of a path, raise `ValueError`. It raises one `ModelSetupError` that lists every missing file, wrong size, SHA-256 mismatch, non-regular file or symlink that escapes the store (a symlink that stays inside the store is followed). `local_path` is `<root>/<artifact path>`. `plan_downloads` is read-only and needs a single-line, nonempty `purpose`. Its plan lists the missing or invalid artifacts sorted by path, with `total_bytes` equal to their sum. On a `predownloaded` store it raises `ModelSetupError` with the details if anything is missing or invalid, and otherwise returns an empty plan.

**download_models.** An empty plan returns `()` at once: no consent, lock, write or transport call is needed. Otherwise it raises `ModelSetupError` before any network access or model-file write when:

- `consent.approved` is false or `consent.plan != plan`;
- the store is `predownloaded`;
- the store lock `<root>/.download.lock` is held by someone else (no waiting);
- re-planning under the lock gives a different file list.

An `app_data` root is created if missing; a `developer_repo` root must be an existing real directory.

In `developer_repo` mode the ledger is `<root>/DOWNLOADS.md`. Lines before the table must not start with `|`. The table header is exactly `| File | Source | Size (bytes) | Purpose |`, then `| --- | --- | --- | --- |`. Each row is `| <path relative to models/> | <url> | <decimal digits> | <purpose> |`, with `|` written as `\|`. Only blank lines may follow the table. A valid path is a normalized catalog artifact path; a valid URL is an `http(s)://` URL with a host and no whitespace. Any other shape, an invalid path or URL, an unreadable or missing ledger, or a file tree that cannot be walked is a hard stop (`ModelSetupError`). New rows are inserted directly after the last table row and the ledger is replaced atomically.

Accounting:

- **Total.** Distinct (file, url, size) reservations, plus each new plan artifact without an identical row, plus untracked bytes. The download stops if the total exceeds `DEV_DOWNLOAD_CAP_BYTES`; equality is allowed.
- **Untracked bytes.** Regular files under the root not matched by a row with the same path and size. Leftover staging files count; `DOWNLOADS.md`, `.download.lock` and `.gpu.lock` do not.
- **Rows.** A row is appended per new artifact before any transfer. An identical existing row is reused, and no row is ever removed.

**Transfer.** Target folders are created one at a time and must resolve inside the store (a link out of the store, or a file in the way, is a `ModelSetupError`); `.staging` must be a real directory. Each file streams into `<root>/.staging/` and is aborted as soon as it exceeds `size_bytes`. A file with the exact size and SHA-256 is published with `os.replace`. On a mismatch, truncation or transport error, the staging file is deleted and `ModelSetupError` is raised. Files already published stay. The result lists the plan's files in plan order. The default `urllib` transport uses HTTPS within the public Hugging Face download scope (no ambient proxies or credentials). Transient transport failures may retry up to three times in the same staged stream, reopening only the pinned origin and verifying HTTP 206, inclusive offsets and the manifest total before resuming. An ignored or malformed range fails closed. Signed redirect locations are not reported. Tests inject a fake transport.

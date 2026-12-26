# Architecture

Context Gateway is a local MCP server that sits between an AI coordinator (or any MCP client) and the information
sources of a project: source code, notes, decisions and task history. Its job is to **store everything, retrieve
selectively, inject minimally and preserve provenance**. It manages *context only*; spawning and terminating agents
stays with the host orchestrator.

Requirements: [docs/SPEC.md](docs/SPEC.md). Rationale for individual decisions: [PROJECT_STATE.md](PROJECT_STATE.md).
Measured behaviour: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

```
MCP client (coordinator)
        │  stdio JSON-RPC            CLI (`context-gateway ...`)
        ▼                                   │
 server/  (tools + resources, error mapping, analytics hook)
        │                                   │
        └───────────────► services.py  ◄────┘      composition root (dependency injection)
                               │
   ┌───────────┬───────────────┼────────────────┬────────────────┐
   ▼           ▼               ▼                ▼                ▼
 indexing/   retrieval/      assembly/        memory/          analytics/
 scanner     lexical (FTS5)  engine           lifecycle        usage events
 chunker     semantic        profiles         versions         savings (estimated)
 indexer     hybrid + stages dedup            links, conflicts
 watcher     query cache     receipts         tasks, decisions
   │           │               │                │
   ▼           ▼               ▼                ▼
 code/       embeddings/     tokens/          security/
 symbols     provider iface  counter          paths, secrets, untrusted wrapping
 deps, git   hashing (def.)  (tiktoken|est.)
 intel, lsp  vectors
                               │
                               ▼
                 storage/  (SQLite WAL, migrations, ProjectScope, backup)
```

## Engines (SPEC §1) and where they live

| SPEC engine | Module(s) | Notes |
|---|---|---|
| Context Retrieval | `retrieval/` | FTS5 bm25 + cosine + recency + metadata, optional rerank; progressive stages `index` → `summary` → `chunk` → full source (`context_retrieve`) |
| Project Memory | `memory/` | L0 working, L1 project, L2 historical, L3 raw sources (the indexed files themselves); versions, links, conflicts, tasks |
| Semantic Search | `embeddings/` | `EmbeddingProvider` interface; default `HashingEmbedder`; exact cosine via Python or optional `sqlite-vec`, experimental opt-in approximate IVF |
| Lexical Search | `retrieval/lexical.py`, `storage/migrations.py` | FTS5 `porter unicode61` with an extra identifier-split `terms` column |
| Code Intelligence | `code/` | Python `ast`, optional tree-sitter JS/JSX/TS/TSX, comment/string-masked regex symbols for other languages, lexical references with Python (`pyrefs`) and JS/TS (`jsrefs`) syntax analysis or optional warm local pylsp (Python), import graph, git diff awareness |
| Context Assembly | `assembly/engine.py`, `assembly/profiles.py`, `assembly/render.py` | The core: gather → filter → allocate → place → verify on the rendered text |
| Token Budget Manager | `tokens/counter.py` + budget logic in `assembly/engine.py` | per-category soft allocation with rollover, optional hard per-category maximums (`tokens.category_max`), 10 % headroom, `over_budget` status instead of silent truncation |
| Deduplication | `assembly/dedup.py`, `assembly/receipts.py` | default: exact copies, prose copies differing only in line endings or outer whitespace, and previously delivered hashes; code and config are dropped only as exact bytes. Unsafe brace-layout equivalence is a separate default-off experiment |
| Provenance | chunk/memory rows + `context_receipts`, `receipt_items`, `retrieval_log` | source type, path/URI, content hash, timestamps, epistemic status, retrieval history |
| Usage Analytics | `analytics/usage.py` | `usage_events` recorder; ESTIMATED savings; CLI `stats` / `usage`, tool `token_usage_report` |

## Source layout

```
src/context_gateway/
  cli.py  config.py  doctor.py  errors.py  log.py  models.py  projects.py  services.py  util.py
  server/      app.py (build_server) runtime.py (gateway_tool / gateway_resource) resources.py
               tools_project|context|memory|code|assembly|tokens.py     ← one module per tool group
  indexing/    scanner.py chunker.py indexer.py watcher.py
  retrieval/   engine.py lexical.py stages.py chunk_source.py types.py
  embeddings/  base.py hashing.py providers.py service.py vectors.py ivf.py
  assembly/    engine.py profiles.py dedup.py receipts.py render.py layout.py bracekey.py
  memory/      engine.py conflicts.py source.py types.py
  code/        symbols.py lexmask.py jvm_members.py tree_symbols.py pyrefs.py jsrefs.py deps.py git.py intel.py lsp.py pylsp_runner.py source.py
  security/    paths.py secrets.py untrusted.py
  storage/     db.py migrations.py scope.py backup.py
  tokens/      counter.py
  analytics/   usage.py
```

`services.py::Services` wires everything from a `Settings` object and is the only place that knows the concrete
classes; engines receive their collaborators through the constructor. Tools and CLI commands are thin adapters over
`Services`.

## Storage

One SQLite database per workspace (`<workspace>/.context-gateway/gateway.db`, WAL, `busy_timeout`, foreign keys on).
Many projects live in the same file; **every row carries `project_id`**.

* **Single enforcement point.** Project-data SQL goes through `storage/scope.py::ProjectScope` (the project registry,
  migrations and `doctor` use the database directly). The SQL text must reference `:project_id` and the caller cannot
  supply that parameter, so a query that omits the placeholder is rejected. The check is syntactic: it cannot prove
  that a statement filters correctly (`:project_id IS NOT NULL` would pass), so isolation of the public routes rests on
  that convention plus the two-project tests. Cross-project reads need an explicit directional grant (`project grant`, CLI-only).
* **Migrations** (`storage/migrations.py`, versions 1–7, `schema_migrations`): `projects`, `project_grants`,
  `sources`, `chunks`, `chunks_fts`, `symbols`, `deps`, `index_runs`, `vectors`, `embedding_cache`,
  `context_receipts`, `receipt_items`, `retrieval_log`, `memories`, `memory_versions`, `memory_links`,
  `memory_conflicts`, `memories_fts`, `tasks`, `usage_events`. A copy of the database is made before a migration is
  applied (`storage.backup_before_migration`).
* **Atomicity.** Each indexed file, each memory write (row + version + FTS) and each state update is one
  transaction. An interrupted index run leaves a `running` row with a heartbeat; the next run detects the dead PID
  (Windows: `OpenProcess`, never `os.kill(pid, 0)`) and resumes incrementally.
* **Backup/restore** (`storage/backup.py`): online backup through SQLite's backup API. Restore verifies the file
  (`integrity_check`, schema version), stages it in a temporary copy next to the live database, migrates and remaps it
  there, re-checks integrity, then saves a `pre-restore-*.db` safety copy and replaces the live database in one
  backup-API transaction; a failure before that leaves the live database unchanged. `--remap ID=PATH` (opt-in,
  validated by `PathGuard.validate_root`, never inside the data directory) moves a project and deletes its
  file-derived rows (sources, chunks, `chunks_fts`, symbols, deps, chunk vectors, embedding cache) so nothing from the
  old root is served before `index`; memories, tasks, state, receipts and analytics stay. Every restored project's
  `data_version` is set above both the backup's and the live database's value. Missing roots that were not remapped
  are reported as `stale_roots`. Restore must be done with the server stopped.
* **Maintenance** (`storage/maintenance.py`): CLI `project prune` previews without running migrations or background
  retention. `--apply` verifies an online backup and rechecks each root and running index marker under a per-project
  `BEGIN IMMEDIATE`. Missing roots must have a reachable, canonical parent. Clearing an index bumps `data_version`;
  projects are not archived. `--cache-only` bypasses root checks but never clears an index. Both manual eviction and
  automatic eviction protect current chunk and memory hashes, including archived memories. Whole-workspace indexing
  expires orphan hashes after `embedding.cache_retention_days` (default 7; 0 disables it); cache hits refresh
  `last_used` at most hourly. Manual cleanup ignores age. SQLite may reuse pages without reducing file size.
* Timestamps are REAL epoch seconds internally and ISO-8601 at API boundaries.

## Data flow

### Indexing
`scanner` (gitignore + config exclusions + generated/dependency dirs + sensitive-file patterns + path/junction
containment) → `indexer` (size/mtime pre-check, then a content hash before a file counts as unchanged; the file is
re-opened without following links; per-file transaction) → `chunker` (symbol-aware, ≤ 2400 chars) + `code/symbols`
+ `code/deps` → secrets redacted → FTS rows → embeddings (inline; a provider failure never fails the run, `backfill`
repairs later). Files that disappeared are removed from the index. `watcher.py` (optional, `serve --watch`) debounces
filesystem events into the same incremental run.

### Retrieval
`ProjectScope.ranked_fts` uses native FTS5 with the original tokenizers and weights. A single-project database
uses the persistent tables directly. With multiple registrations, the first ranked query builds a temporary FTS5
table for just that project and corpus on the same SQLite connection. This costs a cold build and temporary storage,
not another persistent copy or a migration. The version, sync and search share a snapshot. On `data_version`
changes, immutable chunk IDs are reconciled incrementally; mutable memories are refreshed. The same rule applies
to memory conflict candidates. SQL project filters still apply, including when searching multiple granted projects.

`RetrievalEngine.search` → lexical candidates (FTS5 bm25, OR of quoted terms + prefixes) + semantic candidates
(cosine, verified by `shares_features` for the hashing embedder) → weighted merge with recency and metadata →
optional rerank → stage shaping. Every result carries `retrieval_reason`, `score`, `token_estimate`,
`last_modified`. Progressive retrieval: stages 1–3 are `context_search(stage=index|summary|chunk)`; stage 4 (whole
file) is only available through `context_retrieve(full_source=true)`, token-capped. A chunk-stage or retrieve cap
bounds everything `tokens_returned` counts (chunk text including its untrusted-data wrapper, pointers at their index
cost); results that no longer fit even as pointers are reported as a count (`unlisted_results`/`unlisted_items`) with a
warning. The JSON field names/metadata envelope is not counted. Results are cached per process, keyed by the DB `data_version`, so any write invalidates them.

### Context assembly (`context_assemble`)
1. **Gather** candidates from hybrid retrieval, accepted decisions/constraints (`MemoryAssemblyProvider`) and an
   optional repository map.
2. **Filter**: already supplied (`previous_context_ids`; a package id or item ids) → default certain duplicates (exact bytes;
   for prose only, line-ending/outer-whitespace variants) → per-source cap → minimum relevance.
3. **Allocate** the usable budget (`budget − 10 % headroom`) to categories per profile, with rollover. Allocations are soft targets; a configured `tokens.category_max` is a hard ceiling for optional items (omitted with reason `category_max`). Required items, the task and required constraints are never dropped for it: the category then reports `over_max_by` with a warning.
4. **Place** each item as `full` → `condensed` (extractive) → `reference` (pointer only) until it fits. With
   `strategy="compact"` (opt-in; default `fill`) an optional item is first checked by `_CompactGate`: it is left out
   as `low_marginal_value` if its score is below `compact_relative_floor` × the best optional score or less than
   `compact_min_novelty` of its terms are new to the content already placed. Protected memories, the `constraints`
   category and generated overviews bypass the gate, and items dedup flagged as differing variants share one decision.
5. **Verify** on the *rendered* package text with the token counter and downgrade until `used ≤ usable`.
6. **Receipt**: package id, item ids, hashes, token estimates, timestamp, what was omitted and why.

Required material (task instruction, required constraints, standing decisions/constraints from
`MemoryAssemblyProvider`) is never truncated or silently dropped: if it alone does not fit, the status is
`over_budget`, optional items are omitted with `required_over_budget`, and a warning says so. Decision, constraint and
protected memories are never condensed (full text or a pointer, with a warning if only a pointer fits).

`assembly.experimental_brace_dedup` defaults to `false`. Enabling it in assembly or `context_deduplicate` permits
brace-language token-layout matches and returns an explicit warning: reflection, argument capture and macros can
observe spelling, so this is not semantic equivalence. Python and config stay byte-exact with either setting.

### Memory
`memory_create/update/archive/link` → secret policy → conflict check (heuristic, flags but never overwrites; protected
kinds need a `change_reason`) → version row → FTS. Nothing is physically deleted; archive and `supersedes` keep
history. Memory is searched with `memory_search`; the retrieval engine also treats memory as a second source, which
context assembly uses (`context_search` itself returns indexed sources only).

## MCP surface

* **26 tools** (enumerated in SPEC §4) registered by `server/tools_*.py`
  through `gateway_tool`, which runs the synchronous engine code in a worker thread, converts `GatewayError` to a
  clean `ToolError("[CODE] message Hint: …")`, and records a `tool_call` analytics event.
* `server.tools: core` (default `all`) makes `gateway_tool` skip every tool outside `runtime.CORE_TOOLS` (6 tools), so the
  others are never registered; `app.instructions_for` rewords the instruction passages that name them. Resources are
  registered in both modes.
* **4 resources** (`server/resources.py`): `context-gateway://projects` and
  `context-gateway://project/{project_id}/state|decisions|repository-map`. Metadata only, no file or memory bodies.
* Every tool has strict Pydantic input validation, bounded limits and typed output. The published schemas omit the
  pydantic-generated `title` annotations (`runtime.strip_titles`), which carry no constraint and cost about 4k estimated
  tokens in every host that lists the tools.
* `context_assemble` accepts `root_path` instead of `project_id` (`Services.open_project`, serialized by a lock): it
  reuses the project registered for that root (an archived-only root is refused), else registers it, starts a watcher
  and indexes it: once per server process when watching, at most every 60 s otherwise, and whenever the index is empty
  (a concurrent index run by another process is an error then, and a note otherwise). Indexing errors and truncation
  stay in the reply notes. With
  `server.response_detail: lean` it returns the package as the raw text block plus a footer and a minimal
  `structuredContent` (a `CallToolResult` built by the tool's `result_view`; analytics still sees the full model).
  This is opt-in because it relies on the host forwarding the text block (see BENCHMARKS "Agent-side cost").
* The watcher skips projects whose root no longer exists (watchdog blocks about 2 s per missing directory while
  starting, which delayed the stdio handshake past hosts' timeouts when many registered worktrees had been deleted).
* stdout is reserved for the protocol; logs are JSON lines on stderr (a test checks every stdout line parses).

## Security model

| Concern | Mechanism |
|---|---|
| Path traversal / workspace escape | `security/paths.py` resolves and checks containment for every file access; the scanner also rejects symlinks and Windows junctions that resolve outside the root |
| Sensitive files | `.env`, keys, certificates, credential files are never read or indexed (`indexing.sensitive_patterns`) |
| Secrets in content | pattern-based detection, redacted at index time and, per `security.memory_secret_policy` (redact / reject / allow), in persisted memory/task/state fields (content, title, metadata keys and values including any string value under a credential-named key, tags, source ids, author, links, reasons) and receipt task/role/explanation text, previous references and logged queries. The shared `SecretScanner.scrub` runs before writes and query truncation. Rejected receipt writes are atomic; rejected optional history yields a warning with the usable result. Existing rows/backups are not retroactively scrubbed; request echoes are unchanged. Extra regexes are configurable; arbitrary secrets (bare numbers, unlabelled free text) remain undetectable |
| Untrusted retrieved text | bodies on every route (chunks, extractive summaries, symbol bodies, memory content/previews, task summaries/outcomes, packages) are wrapped in `<untrusted-data>` blocks (security note in packages); closing tags inside content are neutralised and attribute values (titles, paths) escaped; titles, paths, tags, signatures, doc/reference lines and the state document stay verbatim structured data; the delimiters are labels, not an injection guarantee; the gateway never executes anything it retrieves |
| Project isolation | `ProjectScope` (syntactic `:project_id` guard, see Storage) + two-project tests + explicit grants |
| Registered roots | `security.allowed_roots` (empty = any existing directory) |
| Integrity | transactions, optimistic concurrency (`expected_version`), versioned migrations, backup/restore |

## Extension points

* **Embeddings**: implement `EmbeddingProvider` (`embeddings/base.py`) and register it in `embeddings/providers.py`.
  Built in: `hashing` (default), `sentence-transformers` (optional extra), `openai-compatible` (HTTP), `none`.
  An unavailable provider degrades to lexical-only with a warning (scenario 17); a failed local model load is retried
  after 30 s rather than cached for the process lifetime.
* **Vector backend**: implementations share the scoped float32 `vectors` table and write path. The default
  caches decoded vectors in Python. `sqlite-vec` calls `vec_distance_cosine` in SQL after restricting project,
  owner type, model, dimension and optional owner IDs, before top-k. Both scan every eligible vector (the Python
  scan uses `math.sumprod`); neither creates `vec0` tables. Explicit `embedding.vector_backend: ivf` selects the
  experimental approximate backend in `embeddings/ivf.py`, with exact fallback while small, building or failed,
  background builds and a bounded candidate cache. It trades recall for fewer candidates; its recorded Linux run
  lost to exact sqlite-vec. The default remains `bruteforce`, and `Services.close()` stops the backend before the DB.
* **Language intelligence**: `code/tree_symbols.py` walks packaged tree-sitter syntax trees for JS/JSX and TS/TSX.
  File scanning, exclusions, generated-file checks and size limits apply before parsing. Errors from syntax
  recovery are recorded on the source.
* **Language server (references)**: `code/lsp.py` holds a minimal stdio JSON-RPC client and the `LspAdapter`
  protocol. `PylspAdapter` (`code.lsp: pylsp`, `lsp` extra) starts `code/pylsp_runner.py` with the
  gateway's interpreter in isolated mode (`-I`), a gateway-owned working directory and a scrubbed environment
  (`VIRTUAL_ENV`, `CONDA_PREFIX`, `PYTHON*` removed). The runner registers only pylsp's built-in Jedi
  references/definition plugins, never imports third-party pylsp entry points, keeps parso trees in memory (cleared on every `didOpen`, because parso
  trusts file mtimes and would otherwise serve a stale tree after a same-mtime rewrite), and
  refuses to initialize if any other plugin is registered; the client sends `configurationSources: []`.
  `CodeIntel.find_references` validates the requested position against an indexed source, then keeps only returned
  locations that resolve under the project root and are indexed sources, applies `path_prefix`/`include_tests`,
  and redacts line text. Unavailable/failed/unsupported cases return the lexical result with `lsp_fallback_reason`.
  Sessions are warm (`code.lsp_idle_s`, `0` = per-request process): `_Session` holds one server per project root
  (LRU, max 2, max age 30 min, idle reaper thread, per-session lock, one retry when a warm server died, none on a
  cold-start failure); `CodeIntel._lsp_references` passes an index epoch (`COUNT/MAX(indexed_at)/SUM(size)` of
  indexed Python sources) to `refresh()`, which retires the session on change; every request re-sends the file's
  text with an increasing `didOpen` version and closes it. `Services.close()` stops the adapter; no `atexit`
  hook is needed since pylsp exits on stdin EOF. Without a position, `_unique_definition_position` resolves the
  symbol from the index (unique definition, or `Class.name`/`module.name` qualifier) and falls back with a reason
  when ambiguous or stale.
* **Profiles**: override or add task profiles in `assembly.profiles` (config).

## Not implemented (deliberately honest)

Language servers other than the optional Python pylsp adapter, neural
conflict detection, LLM-written summaries (condensed text is
extractive), HTTP/SSE transports (stdio only), authentication (the server trusts its local client).

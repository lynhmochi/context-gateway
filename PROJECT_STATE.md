# PROJECT_STATE

Current status, design decisions and known limits of the Context Gateway MCP server. Requirements: [docs/SPEC.md](docs/SPEC.md). Measurements: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Status

Working local tool under the [MIT license](LICENSE): 8 engines, 4 memory levels, **26 MCP tools** and 4 read-only resources. It manages context only, never agent lifecycle.

- Tools: project (`project_register`, `project_get_state`, `project_update_state`, `project_record_decision`, `project_task_history`); memory (`memory_search`, `memory_get`, `memory_create`, `memory_update`, `memory_archive`, `memory_link`, `memory_conflicts`); context (`context_search`, `context_retrieve`, `context_assemble`, `context_diff`, `context_explain`, `context_deduplicate`); code (`code_search`, `code_symbol_lookup`, `code_find_references`, `code_related_files`, `code_repository_map`); tokens (`token_estimate`, `token_budget_check`, `token_usage_report`). Asserted by `tests/test_server.py::test_all_spec_tools_are_registered` and, over real stdio, by `tests/test_stdio_integration.py`.
- CLI: `init`, `index`, `serve [--watch] [--register-cwd]`, `search`, `assemble`, `memory list|inspect|add`, `project list|grants|grant|revoke|prune`, `backup`, `restore`, `doctor`, `stats`, `usage`.
- Last full verification (`9377dbd`): 461 passed, 10 optional skips (tree-sitter, sqlite-vec, pylsp and a pretrained model are not installed) on Windows, Python 3.12.16, MCP 2.3.0; source lint (`F401,F821,F811,E9`) clean. Only the Windows development environment and MCP 2.3.0 have been exercised for this tree.

## Architecture decisions

| Decision | Why |
|---|---|
| Python 3.12, official `mcp` SDK (`>=2.0,<3`, `MCPServer`), Pydantic v2 | 2.3.0 is the tested release; 1.x has a different client API and is unsupported |
| One SQLite DB per workspace (`.context-gateway/gateway.db`, WAL), many projects inside, every row carries `project_id` | Simple ops, atomic transactions, backup = one file |
| All project-data SQL goes through `ProjectScope` (`storage/scope.py`): SQL must contain `:project_id` and the caller can never supply it | Single enforcement point. The guard is syntactic and cannot prove a filter correct; route isolation is evidenced by two-project tests |
| Keyword ranking is project-local: `ProjectScope.ranked_fts` runs native FTS5 BM25 over a lazily built, versioned, connection-local temporary index per searched project (chunks, memories and conflict candidates). A single-project database uses the persistent tables directly | FTS5 computes BM25 over the whole virtual table before SQL filters, so a shared table lets other projects change scores. Persistent schema stays unchanged, so older processes keep working |
| CLI-only `project prune` previews by default; `--apply` verifies a backup, rechecks each target, skips busy or uncertain roots and clears only rebuildable data (file indexes of missing roots, unreferenced embedding cache). Project IDs, memories, history and grants stay | Missing worktrees dominate a long-lived database; deleting history would make a returning checkout unrecoverable |
| Embedding cache entries not referenced by a chunk or memory expire after `embedding.cache_retention_days` (default 7, 0 disables) when a whole workspace is indexed; hits refresh `last_used` at most hourly. Backfill re-validates chunk IDs under the write transaction | Bounded cache growth without a per-edit scan or resurrecting vectors for pruned chunks |
| Timestamps are REAL epoch seconds internally, ISO-8601 at API boundaries | Cheap recency/freshness arithmetic |
| Chunking is symbol-boundary aware (max 2,400 chars); FTS5 `porter unicode61` plus a `terms` column of split identifiers | Better code recall than raw text FTS |
| Indexer: per-file atomic transaction; `index_runs` heartbeat plus `pid_alive` recovery; a file is unchanged only if size, mtime AND content hash match; files are re-opened without following links; indexed->skipped transitions bump `data_version` | Resumable, incremental, safe against swapped or restored-mtime files |
| Secrets are redacted at index time; sensitive files (`.env`, keys) are never indexed | Never store credentials in the context DB |
| Token counts: tiktoken when its encoding is already cached (downloads only in `tiktoken_mode: auto`), otherwise the chars/4 heuristic; always labelled ESTIMATE, for every text size | Works offline, honest |
| Tool functions are sync; `gateway_tool` runs them in a thread and maps `GatewayError` to `ToolError("[CODE] msg Hint: ..")`. Arguments are strict (unknown keys and lax scalars rejected, outputs typed; user metadata/state stay open) | Clean errors, no tracebacks to the model |
| Agent-side token cost: `context_assemble(root_path=...)` registers and indexes on first use (one call, serialized by a lock); schema titles are stripped; optional `server.response_detail: lean` returns the package once as text with a footer plus a minimal `structuredContent`; the watcher skips missing roots | Everything a tool returns is re-read on every later turn. Lean is opt-in because a host forwarding only `structuredContent` would not show the package |
| Optional `server.tools: core` registers only 6 read-oriented tools (`runtime.CORE_TOOLS`) and rewords the server instructions to match; default `all` | For clients that load every tool definition upfront. Opt-in because it removes memory, decision and state writes |
| Startup and tool guidance recommends a task-scoped `context_assemble(strategy="compact", token_budget=3000)` before broad reads for unfamiliar work, resumption or handoff, and says maintenance is operator-only | Advisory: MCP instructions cannot force tool use or shrink conversation history |
| Windows: `pid_alive` uses `OpenProcess` (never `os.kill(pid, 0)`, which terminates the process) | Platform correctness |
| Env overrides `CG_<SECTION>__<KEY>` use a small parser, not YAML (YAML turns `off` into `False`; only `null`/`~` map to None) | Avoids coercion bugs |
| Embeddings: pluggable `EmbeddingProvider`; default `HashingEmbedder` (512-d signed feature hashing of stemmed words, bigrams, char trigrams), plus optional sentence-transformers and OpenAI-compatible HTTP providers. Hashing hits must pass `shares_features` (shared stem or >=3 trigrams) | Offline and approximate: no synonyms. The guard removes hash-collision hits |
| Provider failure starts a 30 s cooldown with lexical-only retrieval and a warning; a failed model load is retried after it; index runs never fail because of embeddings and `backfill` repairs missing vectors | Degrades instead of failing |
| Retrieval = FTS5 BM25 (OR of quoted terms and prefixes) + cosine (exact Python scan cached per `data_version`, native sqlite-vec exact scan, or experimental opt-in IVF) + recency + metadata; weights in config; every item carries `retrieval_reason`; per-query LRU cache keyed by `data_version` | Explainable and invalidated by any write |
| `context_retrieve` serves only indexed sources (ignore/sensitive/binary rules apply) through the path guard, freshness-checked by content hash (response carries the served bytes' hash plus `index_hash`/`slice_hash`), redacted and wrapped in `<untrusted-data>` | Security |
| Cross-project reads need an explicit, directional grant (`project grant`, CLI-only) | Isolation |
| Assembly: gather candidates (hybrid retrieval, memory provider, optional repo map) -> verify candidate files (`assembly.verify_sources`, default on) -> filter (already supplied, dedup, per-source cap, min relevance) -> allocate by profile fractions with rollover (soft targets; optional hard `tokens.category_max`) -> place each item as full > condensed > reference -> verify the RENDERED text and downgrade until `used <= usable` | Budget is enforced on delivered text. Required items may exceed a category maximum but are reported (`over_max_by` plus warning), never dropped |
| Budget: `usable = budget - 10% headroom`; required task/constraints/memories are never truncated. If they alone exceed `usable` the status is `over_budget` and optional items are omitted with `required_over_budget` | No silent truncation |
| Seven profiles (general, coding, debugging, architecture, testing, documentation, research) tune category fractions, retrieval weights and kind/test boosts; `fill` is the default strategy and `compact` is opt-in (stops at weak or repeated evidence) | `compact` saves tokens but loses caller/test/doc coverage in measurements |
| Dedup drops a copy only when equivalence is certain: identical bytes, or for prose (memories, markdown/rst/text, items without a language) the same text after unifying line endings and outer whitespace. Code and config are compared byte for byte in every language, including Python (a blank-line variant changes `f_lineno`). Similar text is kept and flagged with its first difference. `assembly.experimental_brace_dedup` (default off) permits unsafe brace-layout equivalence with a warning | Spelling is observable (reflection, C# argument capture, C stringification); Python and config stay byte-exact either way |
| Receipts (`context_receipts`, `receipt_items`, `retrieval_log`): each package records item IDs, hashes, sources, estimates and a memory-state fingerprint; `retrieval_log` records every item actually returned by search routes, `context_retrieve` and `memory_get`; `previous_context_ids` suppress re-delivery, but changed authority or archival is re-delivered; `context_diff` compares a package with the current index or another package. A failed history write is a warning on an intact result | Follow-up packages avoid repeats without hiding changes |
| Package text carries a SECURITY NOTE and bodies (chunks, summaries, symbol bodies, memory content, task text) are wrapped in `<untrusted-data>` blocks with escaped attributes; short structured fields stay verbatim data (`security.wrap_untrusted: false` disables) | Retrieved and agent-written content is data, never instructions. Delimiters are labels, not a guarantee |
| Memory (`memories`, `memory_versions`, `memory_links`, `memory_conflicts`, `tasks`, `memories_fts`): levels L0 session / L1 project / L2 historical / L3 reference, IDs `mem_*`, never physically deleted (archive or supersede), every substantive edit writes a version, compare-and-swap on `expected_version` inside the transaction, `memory_get(version=N)` built from that snapshot | Lifecycle and versioning |
| Memory retrieval is a second source (`MemorySource`) reached through `memory_search` and assembly (`context_search` returns indexed sources only). Ranking multiplies status x confidence x importance x freshness (half-life), x0.5 when not active | Explainable ranking |
| Decision/architecture/constraint memories (level >= 1) are protected: substantive edits and archival need a reason, assembly never condenses them, and every active accepted decision/constraint with importance >= 0.8 (or `metadata.always_include`) is a required item with no count limit | Standing decisions must survive budgeting |
| Conflict detection is a conservative lexical heuristic (same topic AND a concrete signal: negation, numbers, antonym, different "use X" choice, reversal). It flags only; `on_conflict=reject` refuses to store; resolve = supersede; dismissed pairs are not re-flagged. A rejected decision becomes an L2 `lesson` | Honest about being heuristic |
| Memory secrets policy (`security.memory_secret_policy`: redact (default) / reject / allow) covers persisted memory, task and state fields and receipt/query-history text, scanned before truncation. Pattern-based: bare numeric credentials and unlabelled prose can pass; no retroactive cleanup | Recognised credentials handled by one persistence policy |
| `project_update_state(task=...)` validates everything first and writes in one transaction; a task reaching `completed` creates ONE L2 `task` memory | Atomic, searchable task history |
| Analytics (`usage_events`): tool-call, retrieval and assembly events are recorded separately and never summed; recording never raises; `analytics.enabled=false` records nothing. Savings are ESTIMATED: `vs_selected_files` (conservative) and `vs_full_index` (upper bound); dedup avoided is reported separately; model output tokens are client-reported only | No billing or prompt-caching claims |
| Response caps count returned bodies, wrappers and pointers; overflow is reported as `unlisted_results`/`unlisted_items`. The MCP/JSON envelope and provider billing are excluded | Budgets mean package text, not wire size |
| Backup uses the SQLite backup API with an integrity check; restore is staged and atomic, keeps `pre-restore-*.db`, and `--remap ID=PATH` clears that project's file index and embedding cache for explicit reindexing. Migrations copy the database first | Recoverable operations |

## Known limits

- **Embeddings.** Default hashing cannot match synonyms. Optional neural providers improve paraphrase recall (see BENCHMARKS), but only small synthetic sets and loopback Ollama models were measured; no vendor endpoint was exercised. The Python and sqlite-vec backends scan every eligible vector; IVF trades recall for fewer candidates and is experimental.
- **References.** Python uses `ast`; JS/TS use optional tree-sitter; other languages use hardened regex extraction. Matching is name-based, so same-named members of different classes are not distinguished and attribute accesses are never dropped. Optional `code.lsp: pylsp` (Python only, off by default) resolves references from a position or a unique indexed definition; fallbacks are labelled `lexical` with `lsp_fallback_reason`.
- **Token counts** are estimates. The chars/4 heuristic can differ per chunk by roughly -33% to +36% from tiktoken, and packages can overshoot the requested budget by that count while staying within the gateway's own. tiktoken is exact only for models using its encoding.
- **Compact vs fill.** `compact` keeps file-level primary recall but loses secondary evidence (callers, tests, docs), so `fill` remains the default. Savings are relative to whole files or the whole repository, not to an agent that already knows the right file.
- **Dedup** keeps reformatted code and prose (flagged `similar_but_different`) instead of merging, which costs tokens by design. Condensed text is extractive, not LLM-written.
- **Conflict detection** is lexical: it misses paraphrases and flags some different-scope pairs.
- **Project-local BM25** costs a cold build and temporary storage per searched project and connection. Chunk indexes reconcile incrementally; memory indexes refresh fully on any project data change.
- **Prune** frees pages for SQLite reuse; the database file does not shrink automatically. A stale `running` index marker makes a project busy until an ordinary index run recovers it.
- **Analytics.** Cache hits cover only the per-process query cache of search routes, not retrieval inside `context_assemble`. Savings baselines are assumptions.
- **Wire cost.** The SDK sends structured content and an identical text block. Copilot CLI 1.0.126-4 collapses identical JSON to one compact copy and forwards both otherwise; other hosts were not measured. Lean sends the package once.
- **Transport and platforms.** stdio only, no authentication (the trust boundary is the local process). `restore` requires the server stopped. Windows junction and POSIX symlink escapes are tested; macOS and real VS Code/Copilot host UIs are not.
- **Benchmarks** are single-machine, single-run, small hand-labelled sets over a moving self corpus; answer quality is not measured.

## How to run

```powershell
.\.venv\Scripts\python.exe -m pytest tests -p no:cacheprovider        # full suite; optional integrations skip without their extras/model
.\.venv\Scripts\python.exe -m pytest tests\test_stdio_integration.py   # real stdio MCP end-to-end (slow marker)
.\.venv\Scripts\python.exe -m context_gateway.cli --help
$env:TIKTOKEN_CACHE_DIR="$PWD\logs\tiktoken-cache"; .\.venv\Scripts\python.exe benchmarks\run_benchmarks.py [--only indexing,latency,packages,compliance,dedup,memory,wire,agent-wire]
```

Install: `python -m uv pip install --python .venv\Scripts\python.exe -e ".[dev]"`.

## Optional follow-ups

1. Measure downstream answer quality and provider cost (paired harness in `benchmarks/agent_eval.py`; needs a metered adapter and a budget-capped pilot) before changing the `compact` default or claiming savings.
2. Exercise a vendor-hosted OpenAI-compatible endpoint, a wider SDK range, Linux/macOS and real VS Code/Copilot host UIs.
3. Decide the trust boundary before adding other language servers or an authenticated network transport.

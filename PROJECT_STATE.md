# PROJECT_STATE

Compact, living status of the Context Gateway MCP Server. Requirements: [docs/SPEC.md](docs/SPEC.md).

## Objective
Token-aware context management/retrieval MCP server for coordinator/subagent architectures (8 engines, 4 memory
levels, 28 MCP tools). It manages **context only**, never agent lifecycle.

## Architecture decisions (rationale)
| Decision | Why |
|---|---|
| Python 3.12, official `mcp` SDK (2.3.0 tested; `MCPServer`, compat import for 1.x `FastMCP` is untested), Pydantic v2 | Confirmed by the product owner |
| One SQLite DB per workspace (`.context-gateway/gateway.db`, WAL), many projects inside, every row carries `project_id` | Simple ops, atomic transactions, backup = one file |
| All SQL goes through `ProjectScope` (`storage/scope.py`): SQL must contain `:project_id`, caller can never supply it | Single enforcement point => no cross-project leakage by construction (scenario 14) |
| Timestamps stored as REAL epoch seconds, ISO-8601 at API boundaries | Cheap arithmetic for recency/freshness |
| Chunking is symbol-boundary aware (max 2400 chars), FTS5 `porter unicode61` + an extra `terms` column with split identifiers | Better code recall than raw text FTS |
| Indexer: per-file atomic transaction, `index_runs` heartbeat + `pid_alive` for crash recovery, hash/mtime skipping | Resumable + incremental (scenarios 13, 18) |
| Secrets redacted at index time (default); sensitive files (.env, keys) never indexed | Never store credentials in the context DB |
| Token counts: tiktoken only if its encoding file is already cached, else documented chars/4 heuristic; always labelled ESTIMATE | Works offline, honest |
| Tool functions are sync; `gateway_tool` runs them in a thread, maps `GatewayError` -> `ToolError("[CODE] msg Hint: ..")` | Clean errors, no tracebacks to the model |
| Windows: never `os.kill(pid, 0)` (it terminates the process); `pid_alive` uses `OpenProcess` | Learned the hard way |
| Env overrides `CG_<SECTION>__<KEY>`: values are coerced by a tiny parser, NOT YAML (YAML turns `off` into `False`; only `null`/`~` map to None so `provider=none` stays a string) | Real bugs found by tests |
| Embeddings: pluggable `EmbeddingProvider`; default `HashingEmbedder` (512-d signed feature hashing of stemmed words, bigrams, char trigrams). Neural providers (sentence-transformers, OpenAI-compatible HTTP) are optional | Works offline; honest: approximate lexical-semantic, NO synonyms |
| Hashing hits are verified by `shares_features` (shared stem or >=3 trigrams) before use | Calibration (`scratch/calibrate.py`, 60 random-garbage queries x 322 chunks) showed pure hash-collision cosines up to 0.33; the guard removed all of them (0/60 garbage queries returned a hit) while true matches kept sim 0.09-0.53 |
| Provider failure => 30 s cooldown, lexical-only retrieval with a warning; index runs never fail because of embeddings, `backfill` repairs missing vectors later | Scenario 17 |
| Retrieval = FTS5 bm25 (OR of quoted terms + prefix variants) + cosine (brute force, cached per data_version) + recency + metadata; weights in config; every item carries `retrieval_reason`; per-query LRU cache keyed by `data_version` | Explainable, invalidated by any write |
| `chunks_fts` is one global table filtered by `project_id` at query time; bm25 IDF statistics therefore span projects (score magnitude only; content never crosses projects) | Known trade-off, documented |
| `context_retrieve` serves only *indexed* sources (so .gitignore/sensitive/binary exclusions apply), through the path guard, freshness-checked (mtime+size, then hash), redacted, wrapped `<untrusted-data>` | Security |
| Cross-project reads require an explicit grant (`projects.grant`, CLI-only), directional | Scenario 14 |
| Assembly (`assembly/engine.py`): gather candidates (hybrid retrieval, memory plug-in later, optional repo map) -> filter (already-supplied, dedup, per-source cap, min relevance) -> allocate by profile fractions per category with rollover -> place each item as full > condensed > reference -> verify on the RENDERED text and downgrade until `used <= usable` | Budget is enforced on the delivered text, not on summed estimates |
| Budget: `usable = budget - headroom(10%)`; required task/constraints/memory are never truncated; if they alone exceed `usable` the status is `over_budget`, optional items are omitted with `required_over_budget`, and a warning says so | No silent truncation |
| 7 profiles (general, coding, debugging, architecture, testing, documentation, research) tune category fractions, retrieval weights, kind/test boosts; `coding` and `testing` share allocations but differ in ranking boosts | Profiles must change behaviour, verified in tests |
| Dedup (`assembly/dedup.py`): exact hash, normalized hash, near-duplicate (3-shingle Jaccard >= 0.88) collapsed ONLY if the critical signature (numbers + negations/modals) is identical; Jaccard >= 0.5 with a different signature is reported `similar_but_different` and both are kept | Never merge text that disagrees on a number/prohibition |
| Receipts (`context_receipts`, `receipt_items`, `retrieval_log`, migration 3): each package records item ids, hashes, sources, token estimates; `previous_context_ids` accept package ids or item ids and suppress re-delivery; `context_diff` compares a package with the current index or another package | Scenarios 10, 12 |
| Package text carries a SECURITY NOTE and every retrieved item sits in `<untrusted-data>` blocks; closing tags inside content are neutralised | Retrieved content is data, never instructions |

## Phase status
| Phase | Status |
|---|---|
| 1 Foundation (config, storage, projects, indexing, minimal server + CLI) | **done, verified** (see tests) |
| 2 Retrieval + code intelligence | **done, verified** (47 tests total pass) |
| 3 Context management (assembly, budgets, dedup, receipts) | **done, verified** (66 tests total pass) |
| 4 Persistent memory | not started |
| 5 Analytics | not started |
| 6 Hardening, docs, integration tests, benchmarks | not started |

Tools implemented: 15 / 28 (project: `project_register`, `project_get_state`; context: `context_search`, `context_retrieve`, `context_assemble`, `context_diff`, `context_explain`, `context_deduplicate`; code: `code_search`, `code_symbol_lookup`, `code_find_references`, `code_related_files`, `code_repository_map`; tokens: `token_estimate`, `token_budget_check`). Scenarios with tests: 1, 2, 3, 4, 5, 8, 9, 10, 12, 13, 15, 16, 17, 18 (+ ProjectScope/path guard/cross-project grant tests). CLI: `init`, `index`, `search`, `assemble`, `serve`, `doctor`, `stats`.

## Known issues / tech debt
- Default embedder cannot match synonyms (by design; scenario 4 synonym behaviour is tested with a fake concept embedder, the real hashing embedder is tested for morphology only). `sentence-transformers` provider is written but NOT verified against the real library; `sqlite-vec` backend and tree-sitter are not implemented (config keys exist only where noted in docs).
- Reference finding is text-based (word boundary), not type-aware; LSP is an interface (`NullLspAdapter`) only.
- Tested against `mcp` 2.3.0 only.
- Condensed item text is extractive (signatures/first lines), not LLM-written. Per-source cap (default 3 chunks) means a huge budget does not pad the package with filler; token sizes are heuristic (+-25%) unless tiktoken's encoding is cached.
- `context_deduplicate` accepts item ids for indexed chunks only; memory ids join in Phase 4.

## How to run
```powershell
.\.venv\Scripts\python.exe -m pytest tests -q          # full suite
.\.venv\Scripts\python.exe -m pytest tests\test_indexing.py -q
.\.venv\Scripts\python.exe -m context_gateway.cli --help
```
Install deps: `python -m uv pip install --python .venv\Scripts\python.exe -e ".[dev]"`.

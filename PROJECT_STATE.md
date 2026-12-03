# PROJECT_STATE

Compact, living status of the Context Gateway MCP Server. Requirements: [docs/SPEC.md](docs/SPEC.md).

## Objective
Token-aware context management/retrieval MCP server for coordinator/subagent architectures (8 engines, 4 memory
levels, **26 MCP tools**: SPEC §4 enumerates 26 names; the task brief said "28", which is a miscount - no padding tools were added).
It manages **context only**, never agent lifecycle.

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
| Retrieval = FTS5 bm25 (OR of quoted terms + prefix variants) + cosine (Python vectors cached per data_version, or a native sqlite-vec scan) + recency + metadata; weights in config; every item carries `retrieval_reason`; per-query LRU cache keyed by `data_version` | Explainable, invalidated by any write |
| `chunks_fts` is one global table filtered by `project_id` at query time; bm25 IDF statistics therefore span projects (score magnitude only; content never crosses projects) | Known trade-off, documented |
| `context_retrieve` serves only *indexed* sources (so .gitignore/sensitive/binary exclusions apply), through the path guard, freshness-checked (mtime+size, then hash), redacted, wrapped `<untrusted-data>` | Security |
| Cross-project reads require an explicit grant (`projects.grant`, CLI-only), directional | Scenario 14 |
| Assembly (`assembly/engine.py`): gather candidates (hybrid retrieval, memory plug-in later, optional repo map) -> filter (already-supplied, dedup, per-source cap, min relevance) -> allocate by profile fractions per category with rollover -> place each item as full > condensed > reference -> verify on the RENDERED text and downgrade until `used <= usable` | Budget is enforced on the delivered text, not on summed estimates |
| Budget: `usable = budget - headroom(10%)`; required task/constraints/memory are never truncated; if they alone exceed `usable` the status is `over_budget`, optional items are omitted with `required_over_budget`, and a warning says so | No silent truncation |
| 7 profiles (general, coding, debugging, architecture, testing, documentation, research) tune category fractions, retrieval weights, kind/test boosts; `coding` and `testing` share allocations but differ in ranking boosts | Profiles must change behaviour, verified in tests |
| Dedup (`assembly/dedup.py`) drops a copy only when equivalence is certain: same bytes; same text after unifying line endings and dropping leading blank lines/trailing whitespace of the whole item; or, for items with `language="python"` or a brace language (`assembly/bracekey.py`), the same token stream (case, numbers, indentation-sensitive Python layout, literals, comments and every brace-language line break compared exactly; f-strings, JSX, nested templates and fragments that do not lex are never merged). Shingle-similar text is kept and flagged with its first difference. Memory dedup confirms layout equality after the legacy DB hash lookup. `near_duplicate_threshold` is deprecated and ignored. | Case/whitespace folding merged `"USD"`/`"usd"` and literal whitespace (benchmark: 0/10 case-changed literals kept before, 10/10 after); repeated/swapped numbers, moved prohibitions and changed choices also survive |
| Receipts (`context_receipts`, `receipt_items`, `retrieval_log`, migration 3): each package records item ids, hashes, sources, token estimates; `previous_context_ids` accept package ids or item ids and suppress re-delivery; `context_diff` compares a package with the current index or another package | Scenarios 10, 12 |
| Package text carries a SECURITY NOTE and every retrieved item sits in `<untrusted-data>` blocks; closing tags inside content are neutralised | Retrieved content is data, never instructions |
| Memory (`memory/`, migration 4): tables `memories` (+`memory_versions`, `memory_links`, `memory_conflicts`, `tasks`, FTS `memories_fts`). L0 session / L1 project / L2 historical / L3 reference; ids `mem_*`; never physically deleted (archive / supersede only); every substantive edit writes a version row; optimistic concurrency via `expected_version` | Lifecycle + versioning (SPEC 3.1) |
| Memory retrieval = a second `RetrievalEngine` source (`MemorySource`), opt-in through `kinds=["memory"]` so ordinary code search is never polluted; `memory_search` is the main route. Ranking adds a quality factor: epistemic status x confidence x importance x freshness (half-life), x0.5 if not active; stale memories are flagged | Explainable ranking |
| Decisions/constraints/architecture memories are *protected*: substantive edits need `change_reason`, archive needs a reason; assembly never condenses them (`no_condense`), always carries accepted decisions with importance >= 0.8 (`MemoryAssemblyProvider`), and warns if one is only referenced/omitted | Standing decisions must survive budgeting |
| Conflict detection (`memory/conflicts.py`) is a conservative lexical HEURISTIC: same topic (shared content terms) AND a concrete signal (negation flip, different numbers, antonym, different "use X" choice, reversal). It only flags (both stay active), `on_conflict=reject` refuses to store, resolve = supersede the loser, dismissed pairs are not re-flagged. Assembly warns when two included memories have an open conflict | Scenario 11; honest about being heuristic |
| Rejected decisions become an L2 `lesson` (not a standing constraint); `supersedes=` marks the old decision superseded and links it | Avoids treating "we rejected X" as an instruction |
| Memory secrets policy (`security.memory_secret_policy`: redact (default) / reject / allow) also applies to metadata, tasks and `project_update_state` | No credentials in persistent memory |
| Tasks (`tasks` table, `project_update_state(task=...)`): a task that reaches `completed` auto-creates ONE L2 `task` memory (`source_type=task`, `source_id=task_id`) | Task history is searchable memory |
| Analytics (`analytics/usage.py`, migration 5 `usage_events`): `UsageRecorder` is fed by `Services.search` (kind `retrieval`, entry point via `via=`), `Services.assemble` (kind `assembly`: budget, package tokens, dedup avoided, baselines) and the MCP wrapper hook `Services.on_tool_call` (kind `tool_call`: latency, error code, request/response token ESTIMATES). Recording never raises; `analytics.enabled=false` records nothing; events older than `retention_days` are pruned (start-up + every 500 writes) | Tool-call and retrieval counts are two views of the same traffic and are reported separately, never summed |
| Savings are ESTIMATED and signed: `vs_selected_files` = whole-file tokens of files that contributed content to a package (conservative headline) vs package tokens; `vs_full_index` = all indexed tokens (upper bound). Packages larger than their baseline are counted, not hidden. Dedup avoided is reported separately (already absent from package tokens, so never added to savings). Model output tokens are unobservable by an MCP server: only client-reported figures (`token_usage_report(client_*_tokens=...)`), shown separately as unverified | SPEC 3.8: no billing claims, no prompt-caching claims |

## Phase status
| Phase | Status |
|---|---|
| 1 Foundation (config, storage, projects, indexing, minimal server + CLI) | **done, verified** (see tests) |
| 2 Retrieval + code intelligence | **done, verified** (47 tests total pass) |
| 3 Context management (assembly, budgets, dedup, receipts) | **done, verified** (66 tests total pass) |
| 4 Persistent memory | **done, verified** (86 tests total pass; `tests/test_memory.py` 19 tests + CLI memory test) |
| 5 Analytics | **done, verified** (97 tests total pass; `tests/test_analytics.py` 10 tests, `test_all_spec_tools_are_registered`) |
| 6 Hardening, docs, integration tests, benchmarks | **done, verified** (113 tests pass incl. 3 real-stdio integration tests; `tests/test_hardening.py` 12 tests; meta-test `test_all_eighteen_required_scenarios_have_tests`; benchmarks run, see `docs/BENCHMARKS.md`) |

Phase 6 added: SQLite-API backup/restore (`storage/backup.py`, CLI `backup`/`restore`, restore verifies the file and keeps a `pre-restore-*.db` copy), polling file watcher (`indexing/watcher.py`, `serve --watch`), CLI `project list|grants|grant|revoke`, 4 MCP **resources** (`context-gateway://projects`, `.../project/{id}/state`, `.../decisions` (no memory bodies), `.../repository-map`), Windows junction/reparse-point escape fix in the scanner, removal of dead config keys/extras, compact `omitted` list (max 10 entries) in text-mode `context_assemble`, `mcp>=2.3` pin, `config.example.yaml` (loaded by a test), `.env.example`, `ARCHITECTURE.md`, `CONTRIBUTING.md`, README, `benchmarks/`, and an embedding-backfill query fix found by benchmarking (correlated `NOT EXISTS` -> `NOT IN`; no-op backfill 0.36 s -> ~0.04 s on a 8.7k-chunk index).

Post-phase-6 hardening: 121 tests passed on Windows with both native extras and a local pretrained encoder;
the base dev install passed 116 with five optional integrations skipped. After the second hardening round
(conservative dedup, `restore --remap`, optional `code.lsp: pylsp`, opt-in `compact` assembly) the suite is 135 passed,
1 skipped (no local pretrained model configured) with the tree-sitter, sqlite-vec and lsp extras installed.
Measured results and reproduction commands are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

Tools implemented: **26 / 26** (all names enumerated in SPEC §4; asserted by `tests/test_server.py::test_all_spec_tools_are_registered` and, over a real stdio subprocess, by `tests/test_stdio_integration.py`) plus 4 resources: project: `project_register`, `project_get_state`, `project_update_state`, `project_record_decision`, `project_task_history`; memory: `memory_search`, `memory_get`, `memory_create`, `memory_update`, `memory_archive`, `memory_link`, `memory_conflicts`; context: `context_search`, `context_retrieve`, `context_assemble`, `context_diff`, `context_explain`, `context_deduplicate`; code: `code_search`, `code_symbol_lookup`, `code_find_references`, `code_related_files`, `code_repository_map`; tokens: `token_estimate`, `token_budget_check`, `token_usage_report`. Scenarios 1-18 all have tests and pass. CLI: `init`, `index`, `serve [--watch] [--register-cwd]`, `search`, `assemble`, `memory list|inspect|add`, `project list|grants|grant|revoke`, `backup`, `restore`, `doctor`, `stats`, `usage`.

## Known issues / tech debt
- Default hashing cannot match synonyms (by design). Local pretrained MiniLM was exercised offline; paraphrase recall@10 on the memory benchmark was 0.70 semantic / 0.633 hybrid. The OpenAI-compatible provider is tested against a fake HTTP server only.
- Optional `sqlite-vec` uses native exact cosine on existing rows (no ANN). On 8,714 chunks semantic p50 was 77.0 ms vs 172.98 ms in Python in a paired run. Optional tree-sitter grammars cover JS/JSX and TS/TSX only.
- References are lexical (word boundary) by default. Optional `code.lsp: pylsp` (extra `lsp`, verified with python-lsp-server 1.15.0 / Jedi 0.20.1) resolves Python references from a position; it starts one server per request (no warm server) and covers Python only. Results are restricted to indexed files under the root; fallbacks are labelled `lexical` with `lsp_fallback_reason`.
- Tested against `mcp` 2.3.0 only (the 1.x fallback import in `server/runtime.py` is untested). VS Code / GitHub Copilot host UIs were not run; only the stdio launch they use is verified by tests.
- Token counts are ESTIMATES. The default chars/4 heuristic per-chunk error is about -33% to +36% vs tiktoken (400 stdlib chunks); package-level it overshot the *requested* budget by up to 1.074x on dense code (stdlib) and 1.035x on the self corpus, while always within budget by the gateway's own counter. For a hard guarantee use `tokens.tiktoken_mode=auto` (every package was within budget with it). tiktoken is only used if its encoding is cached (downloads only in `auto`).
- Packages fill the budget by default (`fill`: mean 0.99 / 0.90 of usable at 4000 / 8000 tokens, 198% / 357% of the labelled gold files' size). Opt-in `strategy: compact` stops at weak or repeated evidence (3,342 / 4,700 mean tokens vs 3,556 / 6,509; 180% / 216% of gold size) with unchanged file-level gold recall (17/18), but the benchmark cannot detect lost secondary context, so `fill` remains the default. Savings are "vs whole repo / whole files drawn from", not vs an agent that already knows the right file.
- Deduplication only merges certain equivalents, so reformatted non-Python text, trailing-space edits inside lines and appended comments are kept (flagged `similar_but_different`) rather than dropped; on the benchmark this costs 7.6k-9.4k estimated tokens versus the old folding rule.
- Condensed item text is extractive (signatures/first lines), not LLM-written.
- `context_deduplicate` accepts item ids for indexed chunks and `mem_*` memories. `context_retrieve` is chunk-only (memories: `memory_get`).
- Conflict detection now recognizes opposing explicit numeric bounds on otherwise identical rules but is still lexical; it can miss paraphrases and flag benign differences. Memory in `context_search` is opt-in (`kinds=["memory"]`).
- `chunks_fts` / `memories_fts` are global and filtered by `project_id`; FTS IDF is shared across projects (scores only).
- Analytics: cache hits cover the query-result cache of context/memory/code search, not retrieval inside `context_assemble`; the query cache is per process (separate CLI runs never hit it; a cross-process cache was measured at <= 3 % of a one-shot search and not built). Savings baselines assume an agent would otherwise read the whole selected files / whole index - an assumption, not a measurement. Model output tokens are unobservable (client-reported only).
- Wire cost: the MCP SDK sends structured content AND an identical JSON text block (measured: text 1.0-1.3x structured chars), so a host forwarding both pays ~2x; the `context_assemble` envelope is ~1.46x the package text and is not counted in the package budget.
- stdio transport only, no authentication (trust boundary = the local process). `restore` requires the server stopped; on another machine it keeps recorded roots and reports missing ones as `stale_roots`; `restore --remap ID=PATH` is the explicit, validated way to move a project (its file index is cleared; rebuild it with `index`, or add `--reindex` to rebuild exactly the remapped projects). Junction-escape protection is tested on Windows only. Watcher timing is tested with an injected clock; real-watchdog single-write delay is ~0.45 s at the default debounce, but a burst's run count depends on OS event arrival.
- Benchmarks: single machine, single run, small hand-labelled sets, moving "self" corpus; answer quality is not measured.

## Weakness ledger (README "What is not implemented / known weaknesses")
Loop: pick a member, implement with focused tests, measure on a corpus, update this table, re-read, repeat. Base: GitHub main `dfccc5f`; baseline suite 135 passed, 1 skipped. Dispositions: **IMPROVED** (bounded, measured), **VERIFIED** (already correct, checked), **RULED OUT** (measured, not worth it), **EXTERNAL** (needs authority/platform unavailable here), **BOUNDARY** (inherent / local-first). Each row ends with its acceptance criterion; the final column is filled in as work lands.

| # | Member | Target | Acceptance criterion | Result |
|---|---|---|---|---|
| 1a | References lexical by default | IMPROVED | Python lexical refs classify tokens: precision vs Jedi ground truth on >=30 symbols rises, recall not lower | open |
| 1b | LSP covers Python only | EXTERNAL/RULED OUT | other-language servers are absent here and repository-selected binaries must not be run; no adapter ships without a runnable server | open |
| 1c | LSP needs a position | IMPROVED | `symbol` only resolves a unique definition from the index; ambiguity falls back with a reason | open |
| 1d | One server per request, no cache | IMPROVED | warm per-project server, invalidated on file change, idle-expiring, closed on shutdown; measured request latency vs cold; stale-result test | open |
| 1e | Python symbols use `ast` | VERIFIED | stdlib extraction never raises (existing benchmark) | open |
| 1f | JS/TS tree-sitter optional | VERIFIED | grammars present -> structural; absent -> regex fallback (existing tests) | open |
| 1g | Other languages regex | IMPROVED/RULED OUT per language | optional grammar per language only where a real-file corpus shows structural > regex symbol recall; else regex stays with evidence | open |
| 2a | Vector backends scan every vector | IMPROVED | opt-in non-full-scan index: recall@10 >= 0.9 vs exact, project/owner/model isolation, invalidation, bounded memory; crossover N measured; default unchanged unless it wins | open |
| 2b | Hashing lacks synonyms | BOUNDARY | stays; neural providers are the answer (2c/2d) | open |
| 2c | One model / small corpus | IMPROVED | >=2 local models on the paraphrase set + a code-query set, or documented why not | open |
| 2d | HTTP provider unverified | IMPROVED | real loopback HTTP server serving a real local model through `OpenAICompatibleProvider`; key isolates endpoints | open |
| 3a | Misses paraphrased contradictions | BOUNDARY | not claimed solvable; labelled fixture reports recall honestly | BOUNDARY. 8/8 paraphrase pairs still missed (no lexical cue); `cho-7` (different title and wording, <2 shared topic terms) missed; not claimed solvable. See BENCHMARKS s8 |
| 3b | Flags benign differences | IMPROVED | adversarial labelled fixture (benign vs conflicting, formatting vs content): FP count lower, TP count not lower | IMPROVED. 80-pair fixture: FP 17 -> 5 flagged (0 blocking), TP 35 -> 37; precision 0.673 -> 0.881 (1.000 blocking). Number/unit/version/bound normalisation, clause-level negation, contractions, low-confidence scope findings. `para-3` recall accident lost (reported) |
| 3c | Opposite numeric bounds | VERIFIED | existing tests still pass | VERIFIED. Opposite-bound tests pass unchanged; verbal bounds (`at least`/`no more than`) now canonicalised |
| 4a/4e | Only certain copies; case/indent/literal significant | VERIFIED | must never drop numeric/case/literal/indent variants (adversarial tests) | open |
| 4c | Other languages kept | IMPROVED | brace-language token-stream equality for horizontal whitespace outside literals/comments; newlines stay significant | IMPROVED. `assembly/bracekey.py`: token key for js/ts/java/go/rust/c/cpp/csharp/kotlin ignoring only horizontal space, indentation, trailing space and blank-line runs; literals, comments, case, numbers and every line break kept. Oracle (acorn on 150 real JS files, 9,370 mutants): 0 false drops; layout-only variants dropped 3,193/3,255 (98 %), previously 0; 148/150 files keyable. ~36 adversarial unit cases per family (`tests/test_dedup_layout.py`). Only JS has an independent-parser check. |
| 4b | Reformatted prose kept | IMPROVED/RULED OUT | only if a rule drops zero adversarial variants; else kept with evidence | RULED OUT (no safe rule found), evidence kept. Collapsing whitespace in prose/markdown would drop `a  b` vs `a b` inside code spans, code fences, tables, two-space line breaks, indented code, nested lists and aligned text; 8 such pairs x 3 language settings are pinned as never dropped (`PROSE_PAIRS`). Languages without a lexer (swift, php, ruby, shell, yaml, vue) also keep layout variants. |
| 4d | Token cost of conservative rule | IMPROVED | re-measure dedup benchmark; extra tokens vs old rule shrink without false drops | IMPROVED for brace languages: 3,193 same-AST JS layout variants (~2.15M estimated tokens on the test corpus) now collapse with 0 false drops. Python dedup benchmark re-run unchanged (44,624 tokens after, no `language`). Prose cost stays (see 4b). |
| 5a | Extractive, not LLM-written | BOUNDARY | LLM summarisation needs a model; gateway stays local and deterministic | open |
| 5b | `fill` uses most of the budget | VERIFIED | benchmark numbers re-measured, default unchanged | open |
| 5c | Compact measured on primary files only | IMPROVED | secondary labels (tests/callers/docs) added; fill vs compact secondary recall reported; default changes only if compact is not worse | open |
| 5d | No sufficiency proof | BOUNDARY | `min_relevance` stays a score floor; not claimed solved | open |
| 6a | stdio only, no auth | BOUNDARY | trust boundary is the local process; no network transport added | open |
| 6b | Only mcp 2.3 tested | IMPROVED | stdio + server tests pass on every supported 2.x release; range declared accordingly; 1.x fallback result recorded | open |
| 7a | Cache per process | IMPROVED/RULED OUT | measure cold CLI vs warm; cross-process cache added only if it beats cold by a clear margin | RULED OUT with measurement: warm-process retrieval is 36 ms (hit 0.16 ms) of a 1.14 s one-shot `search`, so a cross-process cache saves at most 3 %; the rest is process start + SDK import (docs/BENCHMARKS.md §10). `serve` keeps the in-process cache. |
| 7b | Watcher timing-dependent | IMPROVED | injectable clock: coalescing, debounce, overflow, busy-retry tested deterministically | IMPROVED: scheduling split into `step()` with an injectable clock (`tests/test_watcher_clock.py`: coalescing, trailing-edge debounce, 500-path overflow, directory events, moves, ignored paths, busy-retry, failure drop). Measured real-watchdog delay 1.33 s -> 0.45 s per write by lowering the observer timeout; 200-write burst = 1 run, 200/200 indexed. Event arrival order is still OS-dependent (BOUNDARY: run count of a burst). |
| 7c | Junction coverage Windows-only | IMPROVED/EXTERNAL | POSIX symlink escape tested on Linux (container) if feasible | open |
| 7d | Restore needs explicit remap + reindex | IMPROVED | `restore --remap ID=PATH --reindex` rebuilds the remapped file index; still no auto-guessing | IMPROVED: `restore --remap ID=PATH --reindex` rebuilds exactly the remapped projects after the restore commits (refused without `--remap`; a failed rebuild exits 1 per project and keeps the restore; test in `tests/test_hardening.py`). Never guesses a new root; memories kept. Cross-machine remapping stays explicit by design (BOUNDARY). |
| 8 | Model output tokens unobservable | BOUNDARY | verified in the SDK types: no usage field reaches a server | open |

## How to run
```powershell
.\.venv\Scripts\python.exe -m pytest tests -p no:cacheprovider        # full suite; optional integration tests skip without their extras/model
.\.venv\Scripts\python.exe -m pytest tests\test_stdio_integration.py   # real stdio MCP end-to-end (slow marker)
.\.venv\Scripts\python.exe -m context_gateway.cli --help
$env:TIKTOKEN_CACHE_DIR="$PWD\logs\tiktoken-cache"; .\.venv\Scripts\python.exe benchmarks\run_benchmarks.py [--only indexing,latency,packages,compliance,dedup,memory,wire]
```
Install deps: `python -m uv pip install --python .venv\Scripts\python.exe -e ".[dev]"`.

## Next steps
1. Verify the OpenAI-compatible provider against a real local endpoint; broaden neural retrieval evaluation beyond MiniLM.
2. Measure where exact vector scans cease to be practical before adding ANN; consider a warm (per-session) language server and adapters for other languages.
3. Measure whether `compact` loses context that matters with an answer-quality or secondary-context benchmark before considering it as a default; evaluate evidence coverage rather than just raising the score floor (0.65 reduced labelled-file hits from 17/18 to 13/18).
4. Verify against the 1.x MCP SDK and real VS Code / Copilot hosts; add an auth story if a network transport is ever added.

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
| Env overrides `CG_<SECTION>__<KEY>`: values are coerced by a tiny parser, NOT YAML (YAML turns `off` into `False`) | Real bug found by tests |

## Phase status
| Phase | Status |
|---|---|
| 1 Foundation (config, storage, projects, indexing, minimal server + CLI) | **done, verified** (see tests) |
| 2 Retrieval + code intelligence | not started |
| 3 Context management (assembly, budgets, dedup, receipts) | not started |
| 4 Persistent memory | not started |
| 5 Analytics | not started |
| 6 Hardening, docs, integration tests, benchmarks | not started |

Tools implemented: 2 / 28 (`project_register`, `project_get_state`). Scenarios with tests: 1, 2, 13, 15, 18 (+ ProjectScope/path guard tests).

## Known issues / tech debt
- (none recorded yet)

## How to run
```powershell
.\.venv\Scripts\python.exe -m pytest tests -q          # full suite
.\.venv\Scripts\python.exe -m pytest tests\test_indexing.py -q
.\.venv\Scripts\python.exe -m context_gateway.cli --help
```
Install deps: `python -m uv pip install --python .venv\Scripts\python.exe -e ".[dev]"`.

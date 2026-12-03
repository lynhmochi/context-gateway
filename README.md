# Context Gateway MCP

A local, token-aware **context management and retrieval server** (MCP) for AI coordinator/subagent setups such as
GitHub Copilot. It is not a document-search server: given a task and a token budget it assembles a compact,
deduplicated, provenance-tracked **context package**, remembers project knowledge across sessions, and reports what
it saved (estimated) and what it left out.

> **Store everything. Retrieve selectively. Inject minimally. Preserve provenance.**

* Runs fully offline over stdio; no cloud services required. Embedding providers that call a network are optional.
* Model-agnostic. Manages **context only**: it never starts, stops or schedules agents.
* 26 MCP tools (every tool enumerated in [SPEC §4](docs/SPEC.md); the original brief said "28", the SPEC lists 26) plus
  4 read-only MCP resources.
* Honest status: see [What is not implemented](#what-is-not-implemented--known-weaknesses) and
  [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for measured numbers and their caveats.

## Install

Requires Python 3.12+.

```powershell
git clone https://github.com/lynhmochi/context-gateway.git
cd context-gateway
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\context-gateway.exe --version
```

Optional extras (independent): `embeddings-local` for local neural embeddings, `sqlite-vec` for native vector
search, `tree-sitter` for structural JavaScript/JSX and TypeScript/TSX declarations and imports, and `lsp` for
position-based Python references through a local language server. For
example, `pip install -e ".[tree-sitter,sqlite-vec]"`. After installing grammars, run `context-gateway index . --force`
to reparse previously indexed files. On macOS/Linux use `.venv/bin/...`.

## Quick start (CLI)

Run these inside the repository you want to index (the data lives in `.context-gateway/`, which is gitignored here;
add it to your own project's `.gitignore`).

```powershell
context-gateway init                                   # create .context-gateway/gateway.db, register + index this directory
context-gateway index .                                # incremental re-index (only changed files are re-read)
context-gateway search "authentication architecture"   # hybrid keyword + semantic; --stage index|summary|chunk
context-gateway assemble "fix login password hashing" --profile debugging --budget 4000
context-gateway memory add "Token format" "Session tokens are 64 hex chars." --kind interface
context-gateway memory list
context-gateway memory inspect <memory_id>
context-gateway stats                                  # index + usage statistics, ESTIMATED token savings
context-gateway doctor                                 # tokenizer, database, embedding provider, versions
```

Other commands: `usage`, `project list|grants|grant|revoke`, `backup [dest]`, `restore FILE --yes [--remap ID=PATH [--reindex]]`,
`serve`.
Global flags: `--workspace DIR`, `--config FILE`, `--json`, `-v`. `context-gateway <command> --help` has the details.

## Use it from an MCP client

The server speaks MCP over **stdio**: `context-gateway serve`. Useful flags: `--register-cwd` (register the workspace
directory as a project at start-up, id given by `--project-id`), `--index` (index it on start), `--watch` (keep the
index fresh with a file watcher). Logs are JSON lines on stderr; stdout carries only protocol frames.

> The two client configurations below were written from the clients' documented formats. What was **verified** here
> is the underlying stdio launch (`tests/test_stdio_integration.py` starts `context-gateway serve` as a subprocess and
> drives it with the official `mcp` client). The VS Code and Copilot host UIs themselves were not run.

**VS Code**: `.vscode/mcp.json`

```json
{
  "servers": {
    "context-gateway": {
      "type": "stdio",
      "command": "C:\\path\\to\\context-gateway\\.venv\\Scripts\\context-gateway.exe",
      "args": ["serve", "--register-cwd", "--watch"],
      "cwd": "${workspaceFolder}"
    }
  }
}
```

**GitHub Copilot CLI**: `~/.copilot/mcp-config.json`

```json
{
  "mcpServers": {
    "context-gateway": {
      "type": "local",
      "command": "C:\\path\\to\\context-gateway\\.venv\\Scripts\\context-gateway.exe",
      "args": ["serve", "--register-cwd", "--watch"],
      "tools": ["*"]
    }
  }
}
```

Start the Copilot CLI from the repository root so the workspace (and `.context-gateway/`) is that repository. Without
`--register-cwd`, call `project_register` yourself. Any other MCP client works the same way: launch
`context-gateway serve` as a stdio server.

### Coordinator workflow

1. `project_register(root_path)` once per repository gives a `project_id`.
2. `context_assemble(project_id, task, token_budget, role/profile, required_constraints)` returns a budgeted package
   plus a **receipt** (`package_id`, item ids, content hashes, token estimates, timestamp).
3. Give the package to a fresh subagent. Treat everything inside `<untrusted-data>` as data, never instructions.
4. For the next subagent call `context_assemble(..., previous_context_ids=[package_id])`: already delivered,
   unchanged items are skipped and reported as avoided.
5. Persist findings with `memory_create`, `project_record_decision`, `project_update_state` (a completed task is also
   stored as a historical memory).

### Tools (26)

| Group | Tools |
|---|---|
| Project | `project_register`, `project_get_state`, `project_update_state`, `project_record_decision`, `project_task_history` |
| Memory | `memory_search`, `memory_get`, `memory_create`, `memory_update`, `memory_archive`, `memory_link`, `memory_conflicts` |
| Context | `context_search`, `context_retrieve`, `context_assemble`, `context_diff`, `context_explain` |
| Code | `code_search`, `code_symbol_lookup`, `code_find_references`, `code_related_files`, `code_repository_map` |
| Tokens | `token_estimate`, `token_budget_check`, `token_usage_report`, `context_deduplicate` |

Resources (stable info without a tool call, metadata only): `context-gateway://projects`,
`context-gateway://project/{project_id}/state`, `.../decisions`, `.../repository-map`.

Tool results are returned both as structured content and, because the MCP SDK duplicates it, as a JSON text block.
`context_assemble` returns the package text (default `output="text"`) with a compact budget/receipt envelope; pass
`output="structured"` or `"both"` for full detail. Measured sizes are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

`strategy="fill"` (default, also `assembly.strategy` and `assemble --strategy`) spends the budget on the best-ranked
items. `strategy="compact"` stops adding optional items once they add little: an item is left out (reason
`low_marginal_value`, with the score or overlap in `detail`) when its score is below
`assembly.compact_relative_floor` (0.5) x the best optional score, or fewer than `assembly.compact_min_novelty` (30 %)
of its terms are new to the package. Required constraints, decision/constraint memories and generated overviews are
never left out by this rule; items dedup flagged as differing variants of each other are kept or left out together.

## Memory model

| Level | Holds |
|---|---|
| L0 Working | current task, objectives, constraints, working decisions |
| L1 Project | architecture, decisions, conventions, interfaces, dependencies, current state |
| L2 Historical | completed tasks, research, resolved bugs, lessons |
| L3 Raw sources | the indexed files themselves (chunks with provenance) |

Memories are versioned, linkable, tagged, carry source/confidence/freshness and an epistemic status (`verified`,
`user_provided`, `inferred`, `hypothesis`), and are **never deleted or silently overwritten**: archive/supersede only.
Architectural decisions are protected: contradicting ones are flagged (heuristically, see limitations) and an edit
needs a `change_reason`.

## Configuration

Precedence: defaults < config file < environment (`CG_<SECTION>__<KEY>=value`, e.g. `CG_TOKENS__TIKTOKEN_MODE=auto`).
File lookup: `--config`, `$CONTEXT_GATEWAY_CONFIG`, `./context-gateway.yaml|yml|toml`,
`./.context-gateway/config.yaml|yml|toml`. [`config.example.yaml`](config.example.yaml) lists every key at its default
(a test keeps it in sync); [`.env.example`](.env.example) lists the environment variables. Unknown keys are rejected so
typos fail loudly.

## Embeddings / semantic search

* Default `hashing` provider: dependency-free, offline, deterministic feature hashing of stemmed words, bigrams and
  character trigrams. **It is approximate lexical-semantic matching, not a language model: it has no synonym
  knowledge.** On the memory benchmark, keyword-overlap queries are found perfectly while paraphrased queries are not
  (numbers in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)). Use a neural provider for real paraphrase recall.
* `sentence-transformers` (extra) ran locally with pretrained `all-MiniLM-L6-v2`: semantic recall@10 was 0.70
  on 30 paraphrases, versus 0.00 with hashing. Set `embedding.provider: sentence-transformers` and, for offline
  inference, `embedding.model` to a local model directory. The OpenAI-compatible provider was tested against a
  local fake HTTP server, not a live vendor endpoint.
* If a provider is unavailable the gateway falls back to lexical-only retrieval with an explicit warning and retries
  later; indexing never fails because of embeddings.
* Default vector search uses brute-force Python cosine. With the `sqlite-vec` extra, set
  `embedding.vector_backend: sqlite-vec` for a native **exact scan**, not ANN. Both read the same vectors: no
  re-embedding or DB migration is needed. If SQLite cannot load the packaged extension, `doctor` reports the
  fallback to brute force.

## Tokens

Counts use `tiktoken` only if its encoding is already cached (or `tokens.tiktoken_mode=auto` allows a download);
otherwise a documented characters-per-token heuristic is used. Every number is labelled an **estimate** and the active
method is shown by `doctor` and `token_estimate`. The heuristic under- and over-counts individual chunks by tens of
percent (measured, see benchmarks): for hard budget guarantees use `tokens.tiktoken_mode=auto`. A fixed 10 % headroom
is reserved. Savings figures are **estimated**, not provider billing, and make no claim about provider-side prompt
caching.

## Code references

`code_find_references` is **lexical** by default: a word-boundary match over indexed chunks that cannot tell two
same-named symbols apart. On top of that, Python files (stdlib parser) and, with the `tree-sitter` extra, JavaScript/
TypeScript files are parsed: each match is typed (definition, import, call, reference, string, comment), strings and
comments rank last, and parameters, keyword arguments, import-path components, shadowing locals and attributes/object
keys of unrelated objects are dropped (counted in `filtered`; `include_unrelated: true` keeps them). Scored against
Jedi (180 Python symbols) and the TypeScript checker (240 JS/TS symbols) the filter raised micro precision from 23 % to
53 % (Python) and from 23 % to 48 % (JS/TS) with 0 proven references lost
([docs/BENCHMARKS.md](docs/BENCHMARKS.md) sections 11 and 13). It is name-based scope analysis, not type inference:
same-named members of different classes are still not distinguished, and a file that does not parse (or has no
grammar, or is over 600 kB for JS/TS) goes through the chunk-regex path, which `syntax_analysis` reports. Other
languages stay lexical.

With the `lsp` extra and `code.lsp: pylsp`, passing the position of a use or definition
(`path`, `line`, optional 1-based `column`) in a Python file resolves references with a local python-lsp-server/Jedi
process instead (`method` starts `lsp:pylsp`). Verified with python-lsp-server 1.15.0 / Jedi 0.20.1: for two classes
that both define `save`, each position returns only its own call sites. Without a position, a symbol with exactly
one indexed Python definition is resolved from that definition (`position_source` names it; `Class.name` or
`module.name` picks among several; an ambiguous bare name falls back with the candidate list in
`lsp_fallback_reason`). Unlike the lexical result, the server's result contains semantic references only (no
string/comment mentions).

The server stays warm between requests (`code.lsp_idle_s`, default 120 s; `0` = one process per request as before).
A session is keyed by project root and restarted when the indexed Python files change (count / newest
`indexed_at` / total size), after 30 min, on failure (one retry), or when idle; at most 2 sessions exist, requests
on a session are serialised, and each request sends the file's current text (`didOpen`/`didClose`) while Jedi
re-checks mtimes of other files itself. On 24 symbols of two corpora (this repository and `_pytest`) the warm result
was identical to the per-request result 24/24 times, median latency fell from 0.99-1.09 s to 0.11-0.15 s, and the
server's resident memory was 53-57 MB after the first request and 100-113 MB after all of them
([docs/BENCHMARKS.md](docs/BENCHMARKS.md) section 12). A rewrite that keeps the same mtime on a coarse-timestamp
filesystem inside the idle window can be served stale until the next index change, idle expiry or restart. If the
server is missing, fails, times out or the file is not Python, the result is lexical and `lsp_fallback_reason` says
why.

Trust boundary: the gateway starts the server itself (`<its python> -I -m context_gateway.code.pylsp_runner`, from
its own data directory); no command, plugin, virtualenv, or linter/formatter config from the repository is used. Only
pylsp's built-in Jedi reference/definition providers are registered, and the server refuses to start if anything
else is. Jedi reads and statically analyses the project's Python files on the local machine, communicating over
stdio only; parse trees are kept in memory. Returned locations are kept only if they resolve inside the project root
and are indexed sources (excluded, ignored and sensitive files are dropped and counted in `filtered`); line text is
redacted like other output.

## Security and data handling

Local-first storage; project-level isolation enforced at a single SQL choke point; workspace boundaries and
path-traversal protection (including symlinks/junctions); `.env`, keys and credentials are never indexed; secrets are
detected and redacted; retrieved content is wrapped in `<untrusted-data>` and never executed; atomic transactions;
versioned migrations; `context-gateway backup` / `restore` (restore with the server stopped). Details:
[ARCHITECTURE.md](ARCHITECTURE.md#security-model).

## What is not implemented / known weaknesses

* References are lexical unless the optional local language server is enabled, and that covers Python only, needs a
  position, and spawns one server per request (no persistent server or cross-request cache). Python symbols use
  `ast`; JS/TS can use the optional tree-sitter grammars. Without them, and for other supported code languages,
  extraction uses regex.
* Both vector backends still scan candidate vectors. Default hashing has no synonym knowledge; the local MiniLM
  result above is one model and one small corpus, not evidence about other models or HTTP providers.
* Conflict detection between memories is a lexical heuristic: it can miss paraphrased contradictions and flag benign
  differences. Opposite numeric bounds in otherwise identical rules can now be flagged.
* Dedup drops only certain copies: same bytes, line endings/outer whitespace, or an identical token stream for
  `language="python"` or a brace language (javascript, typescript, java, go, rust, c, cpp, csharp, kotlin) where only
  spacing, indentation and blank lines differ (case, numbers, literals, comments and every line break are compared
  exactly; anything the lexer is unsure about, such as JSX or nested templates, is kept). Prose, markdown, YAML and
  languages without a lexer are compared as plain text, so reformatted prose is kept and flagged: whitespace can carry
  meaning there and no collapsing rule was found that is safe. Benchmark: Python 7.6k-9.4k more tokens than the old
  folding rule; JavaScript 98 % of 3,255 layout-only variants dropped with 0 false drops against an independent parser
  (acorn) on 150 real files, but only JavaScript has that parser check.
* Condensation is extractive, not LLM-written. The default `fill` strategy uses most of the budget (benchmark mean
  0.90-0.99 of usable). The opt-in `compact` strategy stops when evidence runs out or repeats (8k: 6,509 -> 4,700
  mean tokens; 4k: 3,556 -> 3,342) with unchanged file-level gold recall, but that benchmark cannot show whether the
  left-out secondary context (callers, docs, tests) mattered, so `fill` stays the default. Neither strategy proves the
  task has enough evidence; `assembly.min_relevance` is a plain score floor.
* stdio transport only; no authentication (the server trusts its local client). Tested only with `mcp` 2.3.x.
* The query cache is per process (a measured cross-process cache could save only 36 ms of a 1.14 s one-shot CLI
  search, so none exists); the file watcher's index-run count for a burst depends on timing (a 200-file burst took
  1 run; a single write is searchable after about 0.45 s at the 0.3 s debounce); the suite also passes on Linux
  (container, non-root) including the symlink-escape test, while Windows covers junctions only because creating
  symlinks needs a privilege; macOS was not run. A backup restored on another machine keeps its recorded roots and
  reports missing ones as `stale_roots`; moving a project needs an explicit `--remap ID=PATH`, which clears its file index until you run
  `index` (memories are kept) or pass `--reindex` to rebuild exactly the remapped projects in the same command.
  Nothing is relocated or guessed automatically.
* Model output tokens cannot be observed by an MCP server; only client-reported figures are accepted.

## Development

```powershell
.\.venv\Scripts\python.exe -m pytest tests -p no:cacheprovider
.\.venv\Scripts\python.exe benchmarks\run_benchmarks.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md), [ARCHITECTURE.md](ARCHITECTURE.md), [PROJECT_STATE.md](PROJECT_STATE.md)
(decisions, status, known issues) and [docs/SPEC.md](docs/SPEC.md) (requirements).

# Context Gateway MCP

**A local MCP server that gives AI coding agents a token-budgeted, deduplicated, source-linked context package for a task, plus a receipt of what was included, what was left out and why.**

[Summary](#summary) · [See it work](#see-it-work) · [Architecture](#architecture) · [Measured results](#measured-results) · [Decisions](#decisions-and-tradeoffs) · [Install](#install) · [MCP client setup](#use-it-from-an-mcp-client) · [Limitations](#what-is-not-implemented--known-weaknesses)

## Summary

* **What it is.** A Python 3.12 MCP server (stdio) and CLI over one SQLite file per workspace. 26 tools and 4 read-only
  resources cover project state, versioned memory, hybrid keyword/vector retrieval, code navigation and token
  accounting. It runs offline by default and manages context only: it never starts, stops or schedules agents.
* **The engineering path.** Requirements ([docs/SPEC.md](docs/SPEC.md)) → six phases ([PROJECT_STATE.md](PROJECT_STATE.md))
  → 18 acceptance scenarios, each with a test and a meta-test that fails if one loses its test
  ([`test_all_eighteen_required_scenarios_have_tests`](tests/test_hardening.py)) → a benchmark harness whose results are
  committed with their machine description ([docs/BENCHMARKS.md](docs/BENCHMARKS.md)).
* **Verification.** 136 tests (about 10k non-blank lines of Python in `src/`, 2.7k in `tests/`). On a base
  `pip install -e ".[dev]"` with Python 3.12.16 on Windows 11, **129 pass and 7 optional-integration tests skip**. One test
  launches `context-gateway serve` as a subprocess and drives it with the official `mcp` client
  ([`tests/test_stdio_integration.py`](tests/test_stdio_integration.py)).
* **What the measurements say.** A 4,000-token package averaged 3,539 estimated tokens (2.7% of the repository), and every
  package stayed within budget by the gateway's own counter. The same benchmarks record the negatives: the default
  embedder finds none of the paraphrased memories, the default token counter can overshoot a requested budget by up to
  7.4%, and a larger budget did not improve recall ([Measured results](#measured-results)).
* **What this is not.** Not a hosted service, and not deployed or adopted at scale: the repository has no release, CI or
  customer figures. No time, billing or answer-quality improvement is claimed. All token figures are estimates and the
  benchmarks are single-machine, single-run. Only the stdio launch the VS Code and Copilot hosts use was tested, not
  their UIs.

## The problem

In a coordinator/subagent setup, every fresh subagent starts with no context, and the coordinator has to hand-assemble
it. These are the failure modes the design targets; they come from the requirements brief ([SPEC §3, §5](docs/SPEC.md)),
not from a measured incident rate:

| Friction | Design response |
|---|---|
| Pasting whole files or a repository wastes the window | Budgeted packages: task-ranked items placed as full → condensed → reference until they fit |
| The next subagent gets the same material again | A receipt per package; `previous_context_ids` skips what was already delivered |
| Decisions and constraints vanish between sessions | Versioned project memory; decisions and constraints are protected and never silently overwritten |
| Nobody can say what an agent was shown, or why something was left out | Receipts (item ids, hashes, token estimates) plus `context_explain` and `context_diff` |
| Retrieved text can carry instructions | Wrapped in `<untrusted-data>` blocks with a security note (a mitigation, see [Security](#security-and-data-handling)) |
| Token numbers look exact but are not | Every figure is labelled an estimate and names the counter used |

## See it work

From a clone of this repository (steps in [Install](#install)), index it and ask for a package:

```powershell
context-gateway init
context-gateway assemble "restore a database backup onto another machine where the project path differs" --profile coding --budget 2000 --path src
```

Excerpt of the real output (code bodies elided with `…`; package ids, scores and exact chunks will differ with your
revision). The footer names the counter: this run used `tiktoken` because its encoding was already cached; otherwise it
reads `ESTIMATES (chars/token heuristic)`.

```text
# CONTEXT PACKAGE pkg_70f22745acf0
## TASK OBJECTIVE
restore a database backup onto another machine where the project path differs
## RELEVANT CODE
### src/context_gateway/storage/backup.py:164-211 [code] id chk_4e08f18cc7e4 · relevance 0.80
### src/context_gateway/storage/backup.py:1-19 [code] id chk_e61ca9cb94be · relevance 0.68
### src/context_gateway/cli.py:170-204 [code] id chk_50510cc9aaa3 · relevance 0.64
### src/context_gateway/storage/backup.py:128-163 [code] id chk_7a9953598cb6 · relevance 0.59 · condensed
## REFERENCES (not included; fetch with context_retrieve if needed)
- src/context_gateway/cli.py:420-460 [code] id chk_9be01945bf1f (~571 tokens) — keyword match (backup, database, path, project, restore); …
- src/context_gateway/storage/migrations.py:359-395 [code] id chk_ea8410a908ff (~370 tokens) — keyword match (backup, database, path, restore); …
## NOT INCLUDED
- 3 item(s): per-source chunk limit reached
- 3 item(s): did not fit the token budget

[pkg_70f22745acf0 · sizes are ESTIMATES (tiktoken)]
[ok · 1754/1800 usable tokens of 2000 (ESTIMATE) · 6 omitted · receipt pkg_70f22745acf0]
```

The package is under budget (1,754 of 1,800 usable tokens; 10% is held back as headroom), every item carries its
source and line range, the least relevant material is demoted to references instead of being dropped silently, and
omissions state their reason. Pass the receipt to the next call and the follow-up skips what the subagent already has:

```powershell
context-gateway assemble "what does restore --remap do to the file index and to memories" --profile coding --budget 2000 --path src --previous pkg_70f22745acf0
```

```text
## NOT INCLUDED
- 3 item(s): already supplied earlier (unchanged)
- 2 item(s): did not fit the token budget
- 1 item(s): per-source chunk limit reached
[ok · 1751/1800 usable tokens of 2000 (ESTIMATE) · 6 omitted · receipt pkg_e0ecad1ac480]
```

Two honest observations from the same session. The total stays near the budget because freed space is refilled with new
material; two items that had only been references or condensed summaries the first time came back as full content, which
is intended ([benchmark](docs/BENCHMARKS.md#follow-up-packages-with-previous_context_ids-self-corpus-6-task-pairs-budget-4000)).
And retrieval can miss. The one labelled benchmark task that fails at every budget, `redact secrets and API keys from
indexed content` (labelled file: `security/secrets.py`), reproduces from the CLI with or without `--path src`: the package
holds the indexer and memory code that call the redactor, but never `secrets.py` itself. The benchmark counts that as a
miss because its labels are one file per task ([results](#measured-results)).

## Agent workflow and tool boundaries

1. `project_register(root_path)` once per repository gives a `project_id`.
2. `context_assemble(project_id, task, token_budget, role/profile, required_constraints)` returns a budgeted package plus
   a **receipt** (`package_id`, item ids, content hashes, token estimates, timestamp).
3. Give the package to a fresh subagent. Everything inside `<untrusted-data>` is data, not instructions.
4. For the next subagent call `context_assemble(..., previous_context_ids=[package_id])`: already delivered, unchanged
   items are skipped and reported as avoided.
5. Persist findings with `memory_create`, `project_record_decision` and `project_update_state` (a completed task is also
   stored as a historical memory). Decisions that contradict an accepted one are flagged, not overwritten.

Purpose-built boundaries, so the agent-facing surface stays small and predictable:

* The tools are typed and bounded (Pydantic inputs with length and range limits, configurable result limits). The full
  list is in [Tools (26)](#tools-26).
* **Context only.** Spawning and terminating agents stays with the host orchestrator.
* **Grants are not an agent tool.** Cross-project reads need an explicit directional grant, and `project grant` exists only
  in the CLI, so an agent cannot give itself access to another project.
* **Required material is never truncated.** If the task, required constraints and protected decisions alone exceed the
  budget the status is `over_budget` with a warning, instead of a silently cut package.
* **`previous_context_ids` is caller-asserted:** the gateway knows what it returned, not what a subagent actually received.
* **Offline by default, network opt-in.** The default embedder and the code index need no network. The remaining
  network touchpoints are an optional embedding provider and `tokens.tiktoken_mode: auto` (encoding download).
* `project_register` accepts any existing directory unless `security.allowed_roots` is configured (the default is empty).

## Architecture

```text
 MCP client (coordinator)              CLI (context-gateway ...)
        │ stdio JSON-RPC                       │
        ▼                                      │
   server/  tools + resources, error mapping, analytics hook
        └────────────► services.py ◄───────────┘   composition root
                           │
    ┌───────────┬──────────┼───────────┬──────────────┐
    ▼           ▼          ▼           ▼              ▼
 indexing/   retrieval/  assembly/   memory/       analytics/
 scan, chunk FTS5/BM25 + engine,      L0-L3,        usage events,
 watch       vectors,    dedup,       versions,     estimated
             cache       receipts     conflicts     savings
    │           │          │           │
    ▼           ▼          ▼           ▼
 code/       embeddings/  tokens/    security/
 symbols     hashing      tiktoken   paths, secrets,
 refs, deps  (default)    or chars/4 untrusted wrapping
                           │
                           ▼
        storage/  SQLite (WAL), migrations, ProjectScope, backup
```

The full module map, data flow and security model are in [ARCHITECTURE.md](ARCHITECTURE.md). The decisions that carry
the design:

* **Isolation at one choke point.** One SQLite database per workspace holds many projects and every row carries
  `project_id`. All project-scoped SQL goes through [`ProjectScope`](src/context_gateway/storage/scope.py): the statement
  must reference `:project_id` and the caller cannot supply it, so a query that forgets the filter is rejected instead of
  leaking. `test_scenario_14_no_cross_project_memory_leakage` covers the behaviour.
* **Budget enforced on the rendered text.** The [assembly engine](src/context_gateway/assembly/engine.py) gathers
  candidates (hybrid retrieval, accepted decisions and constraints), filters (already delivered → certain duplicates →
  per-source cap → minimum relevance), allocates the usable budget per profile (7 profiles), places each item as
  `full` → `condensed` (extractive) → `reference`, then **verifies the rendered package with the token counter** and
  downgrades until it fits. A receipt records what was included and omitted, with reasons.
* **Conservative deduplication.** An item is dropped only when it is certainly equivalent: byte-identical, identical after
  line-ending/outer-whitespace normalisation, or (for declared Python) identical tokens. Anything merely similar is kept
  and flagged ([`dedup.py`](src/context_gateway/assembly/dedup.py)).
* **Crash-safe incremental indexing.** Content-hash skipping, one transaction per file, secrets redacted before text
  reaches the full-text index or embeddings, and an interrupted run resumes after a heartbeat plus dead-process check
  (`OpenProcess` on Windows, never `os.kill(pid, 0)`).
* **Memory with history.** Four levels (L0 working → L3 raw sources), versioned and linkable, archived or superseded but
  never deleted; contradictions between decisions are flagged by a lexical heuristic.
* **Operations designed in.** Versioned migrations that copy the database first, online backup, and an atomic staged
  restore with an explicit, validated `--remap` for moving a project ([Operations](#operations)).

## Measured results

Source: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and the committed results
([`latest.json`](benchmarks/results/latest.json), [`hardening.json`](benchmarks/results/hardening.json),
[`compact.json`](benchmarks/results/compact.json)), produced by [`benchmarks/run_benchmarks.py`](benchmarks/run_benchmarks.py)
on one Windows 11 machine (8 logical CPUs, 15.8 GB RAM, Python 3.12.16), one run per figure. **Token figures are
estimates**, counted with the gateway's counter and cross-checked with an independent `tiktoken` count where stated.

| Question | Result | Caveat or negative | Evidence |
|---|---|---|---|
| How big is a package next to the repository? | 4,000-token budget: mean 3,539 tokens = 2.7% of the repo (about 132k) and 16.9% of the whole files it drew from; 18/18 within budget | At 4,000 and 8,000 tokens a package is 2.1× and 3.8× the size of the labelled gold files, because `fill` spends the budget. This supports "much smaller than the repository or whole files", not "smaller than opening the right file" | [§3](docs/BENCHMARKS.md#3-context-packages-size-vs-the-whole-repository-self-corpus) |
| Does it surface the right file? | Labelled file present as content in 17/18 tasks at every budget; in the `context_search` top 5 for 16/18 | A bigger budget did not improve recall. One task misses at every budget and strategy (the secret-redaction task; `security/secrets.py` is never retrieved, found by re-running the labelled tasks, not recorded in the results JSON). 18 tasks, labelled by the implementer; answer quality is not measured | [§3](docs/BENCHMARKS.md#3-context-packages-size-vs-the-whole-repository-self-corpus) |
| Can it stop early? | Opt-in `compact`: 8,000-token budget 6,509 → 4,700 mean tokens (−28%), 4,000: 3,556 → 3,342 (−6%), 2,000: no change; labelled recall unchanged (17/18) | The baseline is `fill`, not an agent that already knows the file, and the benchmark cannot see whether dropped callers, docs or tests mattered, so `fill` stays the default. A plain relevance floor of 0.65 cut size (3,561 → 1,578) but also recall (17/18 → 13/18) | [§3](docs/BENCHMARKS.md#3-context-packages-size-vs-the-whole-repository-self-corpus), [`compact.json`](benchmarks/results/compact.json) |
| Does it respect the budget? | By the gateway's own counter: 144/144 (self) and 80/80 (stdlib) packages within budget over 8 budgets. With `tiktoken_mode` on, 144/144 (self corpus) also against an independent count | With the default chars/4 heuristic, the independent count exceeded the requested budget in 3/144 and 7/80 packages (worst 1.035× and 1.074×): the heuristic under-counts dense code. Use `tokens.tiktoken_mode: auto` for a hard guarantee | [§4](docs/BENCHMARKS.md#4-budget-compliance-the-token_budget-guarantee) |
| Is deduplication safe? | The conservative rule keeps 10/10 string literals that differ only in case. The earlier case/whitespace-folding rule dropped all 10 | Safety costs 7.6k–9.4k more estimated tokens on 160 items, and reformatted prose or non-Python text is kept (flagged `similar_but_different`) | [§5](docs/BENCHMARKS.md#5-deduplication-context_deduplicate-160-items-built-from-real-stdlib-chunks) |
| Do follow-ups avoid repeats? | With `previous_context_ids`: 0 items re-sent at the same or lower detail; mean 1,435 tokens avoided (6 pairs at 4,000) | Total size does not fall (the budget refills), and the ids are caller-asserted | [§5](docs/BENCHMARKS.md#follow-up-packages-with-previous_context_ids-self-corpus-6-task-pairs-budget-4000) |
| Is it fast enough locally? | 532-file, 9.77 MB stdlib corpus: cold index 17.5 s; no-op re-index 0.085 s; one changed file 0.107 s. Query p50: lexical 25 ms, hybrid 192 ms; `assemble` at 4,000 tokens 294 ms | Hybrid cost is a brute-force vector scan; `sqlite-vec` halves it (exact scan, not ANN). One machine, one run | [§1](docs/BENCHMARKS.md#1-indexing), [§2](docs/BENCHMARKS.md#2-query-latency-stdlib-corpus-in-process-30-queries-first-sight) |
| Does semantic search understand paraphrase? | Not by default. Memory benchmark, paraphrase recall@10: keyword-overlap queries 1.000 in every mode; paraphrases 0.233 lexical, **0.000** default hashing embedder, 0.700 with a local `all-MiniLM-L6-v2` | One local model and 30 facts. The OpenAI-compatible provider is tested only against a fake local server | [§6](docs/BENCHMARKS.md#6-memory-retrieval-accuracy-81-memories-30-targets--51-distractor-stdlib-docstrings) |

Also measured, behind the links: wire size over real stdio (the SDK sends structured content and a JSON text copy, so a
host that forwards both pays about 2×; [§7](docs/BENCHMARKS.md#7-wire-size-over-real-stdio-self-corpus)) and the limits of
the harness itself ([Known limits](docs/BENCHMARKS.md#known-limits-of-these-benchmarks)): no confidence intervals, a
small moving "self" corpus and answer quality not measured.

**Recorded vs fresh.** Results above are the recorded runs. A re-run of the package and compact sections on the same
machine while preparing this README (uncommitted, a few seconds) reproduced them closely: `fill` means 3,556 and 1,765
tokens at 4,000 and 2,000 (recorded 3,556 and 1,764), `compact` 3,344 and 4,748 at 4,000 and 8,000 (recorded 3,342 and
4,700). Reproduce with `python benchmarks\run_benchmarks.py --only packages,packages-compact`; the full suite takes about
five minutes, and the "self" corpus is this repository, so editing it shifts the numbers slightly.

**Estimated tokens are not provider billing.** A package's estimated size is not what a provider charges: billing also
covers system prompts, tool schemas, conversation history and model output, and provider-side prompt caching changes the
price of repeated prefixes. None of that was measured, so a smaller package is *not* shown to be cheaper. The savings
lines in `stats` compare against stated baselines (the whole files drawn from, or the whole index) that are assumptions,
not observations of what an agent would have read.

### Field note (author-reported, not reproducible from this repository)

Two small data points from a later local build than the revision documented here, anonymized. They are not committed
evidence and are included only to separate real use from lab numbers.

* **One read-only issue investigation** on a repository of roughly 5,000 files. A direct agent and a gateway-assisted
  agent reached the same source-supported diagnosis. The assisted agent was given a compact package requested at 3,000
  tokens: its receipt estimated 2,652 tokens across 10 items, **none of which contained the route and calculator the issue
  concerned**, so it still read source natively. A fresh index took 124.953 s and assembly 1.533 s. The direct run took
  176 s prompt to finish; the assisted run took 100 s after handoff but about 308 s from launching the cold index through
  handoff, including a manual packaging retry. Model turns and cache warmth differed, so **no time or cost saving is
  established**. What it does support: when the file or symbol is already known, direct reads beat a broad retrieval step.
* **One retained `token_usage_report`** for a single local installation (4 Dec 2026) counted 64 retrieval requests and 0
  assembled packages. That is a usage count from one installation: not 64 users, not an adoption rate, and no savings.

## Decisions and tradeoffs

| Decision | Chosen | Cost accepted | Evidence |
|---|---|---|---|
| Default embedder | Dependency-free, offline, deterministic feature hashing | No synonym knowledge; neural embeddings are an optional extra | [§6](docs/BENCHMARKS.md#6-memory-retrieval-accuracy-81-memories-30-targets--51-distractor-stdlib-docstrings) |
| Assembly strategy | `fill` by default, `compact` opt-in | `fill` uses most of the budget (0.90–0.99 of usable); `compact` is unproven on secondary context | [§3](docs/BENCHMARKS.md#3-context-packages-size-vs-the-whole-repository-self-corpus) |
| Deduplication | Drop only certain equivalents | 7.6k–9.4k extra estimated tokens on the benchmark | [§5](docs/BENCHMARKS.md#5-deduplication-context_deduplicate-160-items-built-from-real-stdlib-chunks) |
| Token counting | `tiktoken` when its encoding is cached, otherwise a labelled chars/4 estimate | Up to 1.074× overshoot of the requested budget on dense code unless `tiktoken_mode: auto` | [§4](docs/BENCHMARKS.md#4-budget-compliance-the-token_budget-guarantee) |
| Storage | One SQLite database, many projects, one enforcement point | FTS statistics are shared across projects (affects score magnitude only) | [PROJECT_STATE](PROJECT_STATE.md#architecture-decisions-rationale) |
| Condensation | Extractive (signatures, first lines) | Less fluent than an LLM summary, but deterministic, offline and never presented as source | [ARCHITECTURE](ARCHITECTURE.md#context-assembly-context_assemble) |
| Code references | Lexical by default; optional local `pylsp` for Python | Lexical cannot tell same-named symbols apart; `pylsp` starts one server per request (about 1 s) | [Code references](#code-references) |
| Transport | stdio only, no authentication | The trust boundary is the local process; an auth story is needed before any network transport | [PROJECT_STATE](PROJECT_STATE.md#known-issues--tech-debt) |

## Lessons from measuring

* **The benchmarks found defects in the project's own code.** The embedding backfill that runs after every index used a
  correlated `NOT EXISTS`. Profiling showed it cost about 0.36 s even when nothing needed embedding; a one-file index took
  0.41 s. Rewriting it as `NOT IN (SELECT owner_id …)` brought the one-file index to 0.07 s ([§1](docs/BENCHMARKS.md#1-indexing);
  the pre-fix figures exist as prose, the results JSON holds the post-fix run).
* **A "smarter" dedup rule destroyed data.** Case/whitespace folding looked efficient (50,878 → 35,204 estimated tokens) but
  erased all 10 case-changed string literals. The rule was replaced with one that claims equivalence only when certain, and
  the benchmark records both ([§5](docs/BENCHMARKS.md#5-deduplication-context_deduplicate-160-items-built-from-real-stdlib-chunks)).
* **A bigger budget is not better recall.** Recall stayed at 17/18 from 2,000 to 8,000 tokens; only package size grew.
* **Estimates need an independent check.** By its own counter every package was within budget; an independent `tiktoken`
  count found overshoots, and per chunk the chars/4 heuristic ranges from about −33% to +36% of the real count.
* **Platform details bite.** On Windows `os.kill(pid, 0)` terminates the process instead of probing it, so crash
  recovery uses `OpenProcess`; YAML coercion turned an environment value of `off` into `False`, so env overrides use a
  small explicit parser ([PROJECT_STATE](PROJECT_STATE.md#architecture-decisions-rationale)); and directory junctions are
  checked for containment as well as symlinks (tested on Windows only).

## Roadmap

Goals taken from [PROJECT_STATE.md](PROJECT_STATE.md#next-steps), not commitments:

1. Verify the OpenAI-compatible embedding provider against a real local endpoint and broaden neural evaluation beyond one model.
2. Measure where exact vector scans stop being practical before adding ANN; consider a warm language server and more languages.
3. Measure whether `compact` loses context that matters (an answer-quality or secondary-context benchmark) before
   considering it as a default.
4. Verify against the 1.x MCP SDK and real VS Code and Copilot hosts, and add an auth story before any network transport.

---

# Reference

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

Other commands: `usage`, `project list|grants|grant|revoke`, `backup [dest]`, `restore FILE --yes [--remap ID=PATH]`,
`serve`. `assemble` also takes `--role`, `--path` (restrict retrieval to a path prefix), `--previous` (a package or item
id already delivered, repeatable), `--constraint` (kept verbatim, repeatable) and `--strategy fill|compact`.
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
`context-gateway serve` as a stdio server. The agent-side call sequence is in
[Agent workflow and tool boundaries](#agent-workflow-and-tool-boundaries).

## Tools (26)

26 tools (every tool enumerated in [SPEC §4](docs/SPEC.md)), asserted by `test_all_spec_tools_are_registered` and over
real stdio, plus 4 read-only resources.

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
`output="structured"` or `"both"` for full detail. Measured sizes are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#7-wire-size-over-real-stdio-self-corpus).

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
  (numbers in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#6-memory-retrieval-accuracy-81-memories-30-targets--51-distractor-stdlib-docstrings)).
  Use a neural provider for real paraphrase recall.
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
same-named symbols apart. With the `lsp` extra and `code.lsp: pylsp`, passing the position of a use or definition
(`path`, `line`, optional 1-based `column`) in a Python file resolves references with a local python-lsp-server/Jedi
process instead (`method` starts `lsp:pylsp`). Verified with python-lsp-server 1.15.0 / Jedi 0.20.1: for two classes
that both define `save`, each position returns only its own call sites. Each request starts a fresh server
(0.96-1.09 s per request over 6 requests on a 4-file test project). If the server is missing, fails, times out or the
file is not Python, the result is lexical and `lsp_fallback_reason` says why.

Trust boundary: the gateway starts the server itself (`<its python> -I -m context_gateway.code.pylsp_runner`, from
its own data directory); no command, plugin, virtualenv, or linter/formatter config from the repository is used. Only
pylsp's built-in Jedi reference/definition providers are registered, and the server refuses to start if anything
else is. Jedi reads and statically analyses the project's Python files on the local machine, communicating over
stdio only; parse trees are kept in memory. Returned locations are kept only if they resolve inside the project root
and are indexed sources (excluded, ignored and sensitive files are dropped and counted in `filtered`); line text is
redacted like other output.

## Security and data handling

Local-first storage; no authentication layer (stdio, so the trust boundary is the local process). Mechanisms and their
stated limits ([ARCHITECTURE.md](ARCHITECTURE.md#security-model) has the full table):

| Concern | Mechanism | Limit |
|---|---|---|
| Path traversal and symlinks | Every file access is resolved and checked for containment; symlinks and Windows junctions that resolve outside the root are rejected ([`paths.py`](src/context_gateway/security/paths.py)) | Junction protection was exercised on Windows only |
| Sensitive files | `.env`, keys, certificates and credential files are never read or indexed (`indexing.sensitive_patterns`) | Pattern-based |
| Secrets in content | Detected and redacted at index time and in memory/state writes ([`secrets.py`](src/context_gateway/security/secrets.py): private keys, AWS, GitHub, OpenAI-style, Slack and Google keys, JWTs, URL credentials, generic `key=value`); memory writes can also reject (`security.memory_secret_policy`) | Pattern matching, "a safety net, not a guarantee": arbitrary high-entropy strings are not caught |
| Untrusted retrieved text | Wrapped in `<untrusted-data>` blocks with a security note; closing tags inside content are neutralised; the gateway never executes what it retrieves ([`untrusted.py`](src/context_gateway/security/untrusted.py)) | A delimiter convention that mitigates, but does not guarantee against, prompt injection |
| Project isolation | `ProjectScope` plus explicit CLI-only grants | One database file holds all projects |
| Registered roots | `security.allowed_roots` restricts what `project_register` may accept | Default is empty: any existing directory |
| Integrity | Transactions, optimistic concurrency (`expected_version`), versioned migrations, backup/restore | |

## Operations

* **Data.** One database per workspace at `<workspace>/.context-gateway/gateway.db` (SQLite WAL). Logs are JSON lines on
  stderr.
* **Health.** `context-gateway doctor` checks tokenizer, database, embedding provider and versions; `stats` and `usage`
  report index and usage figures (estimates).
* **Backup.** `context-gateway backup [dest]` uses SQLite's online backup API and verifies integrity.
* **Restore.** `context-gateway restore FILE --yes`, **with the server stopped**: the file is verified, staged, migrated and
  checked before the live database is replaced, and the previous one is saved as `pre-restore-*.db`. A backup restored on
  another machine keeps its recorded roots and reports missing ones as `stale_roots`; moving a project needs an explicit
  `--remap ID=PATH`, which clears its file index until you run `index` (memories are kept). Nothing is relocated
  automatically.
* **Migrations.** Versioned (currently v1–5) and applied by the gateway, which copies the database first
  (`storage.backup_before_migration`). Details: [ARCHITECTURE.md](ARCHITECTURE.md#storage).

## What is not implemented / known weaknesses

* References are lexical unless the optional local language server is enabled, and that covers Python only, needs a
  position, and spawns one server per request (no persistent server or cross-request cache). Python symbols use
  `ast`; JS/TS can use the optional tree-sitter grammars. Without them, and for other supported code languages,
  extraction uses regex.
* Both vector backends still scan candidate vectors. Default hashing has no synonym knowledge; the local MiniLM
  result above is one model and one small corpus, not evidence about other models or HTTP providers.
* Conflict detection between memories is a lexical heuristic: it can miss paraphrased contradictions and flag benign
  differences. Opposite numeric bounds in otherwise identical rules can now be flagged.
* Dedup drops only certain copies (same bytes, line endings/outer whitespace, or identical Python tokens for
  `language="python"`). Case, indentation and literal whitespace are significant, so reformatted prose and other
  languages are kept and flagged, which costs tokens (benchmark: 7.6k-9.4k more than the old folding rule).
* Condensation is extractive, not LLM-written. The default `fill` strategy uses most of the budget (benchmark mean
  0.90-0.99 of usable). The opt-in `compact` strategy stops when evidence runs out or repeats (8k: 6,509 -> 4,700
  mean tokens; 4k: 3,556 -> 3,342) with unchanged file-level gold recall, but that benchmark cannot show whether the
  left-out secondary context (callers, docs, tests) mattered, so `fill` stays the default. Neither strategy proves the
  task has enough evidence; `assembly.min_relevance` is a plain score floor.
* stdio transport only; no authentication (the server trusts its local client). Tested only with `mcp` 2.3.x.
* The query cache is per process; the file watcher's run count is timing-dependent; junction protection was
  exercised on Windows only. A backup restored on another machine keeps its recorded roots and reports missing ones
  as `stale_roots`; moving a project needs an explicit `--remap ID=PATH`, which clears its file index until you run
  `index` (memories are kept). Nothing is relocated automatically.
* Model output tokens cannot be observed by an MCP server; only client-reported figures are accepted.
* Benchmarks are single-machine, single-run and use small hand-labelled sets; answer quality is not measured
  ([Known limits](docs/BENCHMARKS.md#known-limits-of-these-benchmarks)).

## Development

```powershell
.\.venv\Scripts\python.exe -m pytest tests -p no:cacheprovider
.\.venv\Scripts\python.exe benchmarks\run_benchmarks.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md), [ARCHITECTURE.md](ARCHITECTURE.md), [PROJECT_STATE.md](PROJECT_STATE.md)
(decisions, status, known issues) and [docs/SPEC.md](docs/SPEC.md) (requirements).

# Context Gateway MCP — Requirements (condensed from the user's request)

> The original request is authoritative. This condensation omits its closing section (U13: the seven deliverables
> requested in the first response), so it does not retain every requirement.

Build a production-quality **Context Gateway MCP Server**: a token-aware context management and retrieval layer between AI agents and their information sources. NOT a simple document-search server. Model-agnostic; usable by GitHub Copilot and any MCP client. Runs locally, no cloud required; external APIs optional.

Core principle: **Store everything. Retrieve selectively. Inject minimally. Preserve provenance.**

Goals: persistent project memory; semantic + lexical retrieval; repository-aware code navigation; task-specific context assembly; dedup; token-budget enforcement; relevance scoring; cross-session continuity; tool/resource discovery; provenance/traceability; token usage analytics.

## 1. Architecture
Coordinator/MCP Client → Context Gateway MCP Server → { Context Retrieval Engine, Project Memory Engine, Semantic Search Engine, Lexical Search Engine, Code Intelligence Engine, Context Assembly Engine, Token Budget Manager, Deduplication Engine, Provenance Manager, Usage Analytics Engine } → Persistent Storage Layer.
Modular, clear interfaces, dependency injection. No monolith.

## 2. Stack (repo was empty → defaults)
Python 3.12+; official Python MCP SDK; Pydantic; SQLite; SQLite FTS5; pluggable embedding provider; sqlite-vec or interchangeable vector backend; watchdog; tiktoken (configurable encodings); pytest; structured logging; env vars + YAML/TOML config. Async where beneficial. No unnecessary infra dependencies. Must run locally without cloud; external APIs optional.

## 3. Core modules
### 3.1 Project Memory Engine
Levels: L0 Working Context (current task, objectives, constraints, working decisions); L1 Project Knowledge (architecture, technical decisions, conventions, interfaces, dependencies, current state); L2 Historical Knowledge (completed tasks, research, resolved bugs, historical decisions, lessons); L3 Raw Sources (documents, source code, logs, research docs, conversation artifacts).
Persist across MCP sessions and restarts. Create/update/retrieve/archive; tags + metadata; relationships between memories; created/modified timestamps; source provenance; confidence + freshness metadata; detect potentially conflicting memories; NEVER silently overwrite important architectural decisions. Memory versioning.

### 3.2 Context Retrieval Engine (hybrid)
Combine: BM25/FTS5 lexical; semantic vector; metadata filtering; recency scoring; relevance scoring; optional reranking.
Each result includes: content, source identifier, source location, relevance score, retrieval reason, token estimate, last-modified timestamp.
Configurable retrieval limits; never retrieve large content by default.
Progressive retrieval: Stage 1 metadata/index search → Stage 2 summaries → Stage 3 selected source chunks → Stage 4 full source only when explicitly necessary.

### 3.3 Code Intelligence Engine
File/directory indexing; symbol extraction; function/class lookup; reference lookup; dependency discovery; related-file retrieval; git diff awareness; incremental indexing. Prefer language-server integrations where available; tree-sitter as structural-parsing fallback. Don't rely only on embeddings for code. Never index generated artifacts / dependency dirs by default. Configurable exclusions via `.gitignore` and gateway config.

### 3.4 Context Assembly Engine (MOST IMPORTANT)
Task-aware assembler. Input: task description, agent role, project id, token budget, previously supplied context ids, required constraints. Output: compact self-contained package: task objective, relevant project knowledge, code references, architectural decisions, historical findings, applicable constraints, source references, token estimates. Prioritize by relevance and necessity; avoid repeating already-supplied info. Profiles: Research, Coding, Debugging, Architecture, Testing, Documentation, General — each with configurable retrieval weights.

### 3.5 Token Budget Manager
Max tokens per task; max per category; priority-based allocation; estimation; truncation; compression; utilization reporting.
Default allocation (all configurable): Task instructions 15%; Project knowledge 20%; Relevant code 35%; Historical context 10%; Constraints and decisions 10%; Reserved headroom 10%.
Never silently truncate critical constraints/required info. If budget insufficient, report what was omitted and why. Use real tokenizers when available; otherwise documented estimates clearly labeled as estimates.

### 3.6 Deduplication Engine
Exact duplicates; normalized-text hashing; near-duplicates; source-level dedup; previously-delivered tracking. Coordinator can submit ids of previously supplied context; return only new or materially updated info. Do NOT discard info merely because lexically similar if meaning/constraints differ.

### 3.7 Provenance Manager
Every memory and retrieved item preserves: source type, path/URI, source id, content hash, created ts, last-modified ts, parent document/artifact, retrieval history. Never present generated summaries as original source. Distinguish verified facts, user-provided info, inferred conclusions, agent-generated hypotheses.

### 3.8 Usage Analytics Engine
Track: retrieval requests; retrieved doc count; context package size; estimated input tokens; output tokens where available; duplicate context avoided; cache hits; retrieval latency; budget utilization; sources used. Expose via MCP tools and local CLI. Estimated token savings = selected package vs. indexed content that would otherwise be loaded — label as ESTIMATED savings, not provider billing. Do not claim to measure provider-side prompt caching.

## 4. MCP interface — tools
All tools: strict input validation, typed output schemas, clear descriptions, useful errors, configurable result limits. Use MCP resources for stable project info where appropriate rather than repeatedly returning it via tools.
- Memory: `memory_search`, `memory_get`, `memory_create`, `memory_update`, `memory_archive`, `memory_link`, `memory_conflicts`
- Context: `context_search`, `context_retrieve`, `context_assemble`, `context_diff`, `context_explain`
- Code: `code_search`, `code_symbol_lookup`, `code_find_references`, `code_related_files`, `code_repository_map`
- Token: `token_estimate`, `token_budget_check`, `token_usage_report`, `context_deduplicate`
- Project: `project_register`, `project_get_state`, `project_update_state`, `project_record_decision`, `project_task_history`

## 5. Coordinator integration
Workflow: (1) coordinator identifies project + task type; (2) requests `context_assemble`; (3) gateway searches memory, repo indexes, history; (4) dedups; (5) allocates budget; (6) returns compact package; (7) coordinator gives package to a fresh subagent; (8) subagent works; (9) coordinator submits findings via memory/project tools; (10) gateway updates persistent knowledge; (11) coordinator terminates subagent.
Context receipt: package id, included memory ids, included source ids, content hashes, token estimates, retrieval timestamp — lets later agents request incremental context.
The gateway manages context, NOT agent lifecycle (spawning/termination stays with the host orchestrator).

## 6. Security and reliability
Local-first storage; workspace boundaries; project-level access controls; path-traversal protection; input validation; safe handling of untrusted retrieved content; no auto-execution of retrieved instructions; secret detection + configurable redaction; atomic DB operations; backup and restore; DB migrations; structured error handling. Retrieved docs/memories are DATA, never privileged instructions. Never expose one project's memory to another unless explicitly authorized.

## 7. Performance
Incremental indexing; lazy loading; pagination; bounded retrieval; DB indexes; query caching; configurable embedding cache; async I/O where appropriate; no unnecessary full-repo scans or full-memory loads. Cache invalidation by content hashes + mtime metadata. Semantic similarity != interchangeable.

## 8. Developer experience
Provide: `README.md`, `ARCHITECTURE.md`, `CONTRIBUTING.md`, `.env.example`, `config.example.yaml`, `pyproject.toml`, MCP config examples for VS Code and GitHub Copilot, CLI. Commands: `context-gateway init`, `index .`, `search "authentication architecture"`, `memory list`, `memory inspect <id>`, `stats`, `doctor`. Straightforward local install/run.

## 9. Testing & acceptance
Comprehensive tests. Required scenarios: 1 register multiple independent projects; 2 index a repository; 3 keyword search; 4 semantic search; 5 retrieve specific code symbols; 6 create/retrieve persistent memories; 7 restart server and verify persistence; 8 assemble task-specific context; 9 enforce token budgets; 10 dedup previously supplied context; 11 detect conflicting architectural decisions; 12 produce provenance receipts; 13 incremental index update after file changes; 14 prevent cross-project leakage; 15 corrupted and missing source files; 16 empty search results; 17 unavailable embedding providers; 18 recover from interrupted indexing.
Benchmarks (RUN them and report ACTUAL measurements; never invent): context package size vs full-repo loading; retrieval latency; indexing throughput; dedup effectiveness; memory retrieval accuracy; token budget compliance.

## 10. Phases
1 Foundation (inspect, design, MCP server, SQLite, project registration, indexing) → 2 Retrieval (FTS5, semantic abstraction, hybrid ranking, code intel) → 3 Context management (assembly, budgeting, dedup, receipts) → 4 Persistent memory (lifecycle, relationships, versioning, decisions) → 5 Analytics (metrics, token estimation, cost/savings) → 6 Hardening (security, performance, docs, integration tests, deployment).
Do not generate everything in one huge operation; vertical slice first, then expand.

## 11. Engineering rules
Inspect repo first; write plan before coding; identify risks; simple modular maintainable code; no unnecessary abstractions/deps; type hints throughout; tests alongside implementation; run relevant tests after each phase; never claim a feature implemented without verifying; don't replace working functionality blindly; document architectural decisions; keep docs in sync with implementation; don't silently omit requirements; report blockers explicitly; maintain persistent `PROJECT_STATE.md`. Make reasonable engineering decisions, document them, continue. Ask only when a decision materially affects architecture, security, data integrity or intended product behavior.

Final objective: build working software, run tests, and verify the MCP server actually starts and responds to tool requests.

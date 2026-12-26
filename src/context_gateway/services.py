"""Dependency container: builds the engines once and hands out project-scoped handles."""

from __future__ import annotations

import dataclasses
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .analytics.usage import UsageRecorder
from .assembly.engine import AssembleRequest, AssembleResult, AssemblyEngine
from .assembly.receipts import ReceiptStore
from .code.intel import CodeIntel
from .code.lsp import LspAdapter, make_lsp_adapter
from .code.source import SourceReader
from .config import Settings
from .embeddings.base import EmbeddingProvider
from .embeddings.service import EmbeddingService
from .errors import AccessDenied, IndexBusy, InvalidInput
from .indexing.indexer import IndexReport, Indexer
from .indexing.watcher import WatcherManager
from .log import get_logger
from .memory.engine import MemoryEngine
from .memory.source import MemoryAssemblyProvider, MemoryResolver, MemorySource
from .projects import ProjectRegistry
from .retrieval.chunk_source import ChunkSource
from .retrieval.engine import RetrievalEngine
from .retrieval.types import Candidate, Filters, SearchResponse
from .security.paths import PathGuard
from .security.secrets import SecretScanner
from .storage.db import Database
from .storage.migrations import migrate
from .storage.scope import ProjectScope
from .tokens.counter import TokenCounter

log = get_logger("services")

_REFRESH_S = 60.0  # open_project re-indexes a project that has no watcher at most this often


class Services:
    def __init__(
        self,
        settings: Settings,
        base_dir: Path | None = None,
        *,
        embedding_provider: EmbeddingProvider | None = None,
        lsp: LspAdapter | None = None,
    ):
        self.settings = settings
        self.base_dir = (base_dir or Path.cwd()).resolve()
        self.data_dir = settings.data_dir(self.base_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db = Database(settings.db_path(self.base_dir), busy_timeout_ms=settings.storage.busy_timeout_ms)
        backup_dir = self.data_dir / "backups" if settings.storage.backup_before_migration else None
        self.applied_migrations = migrate(self.db, backup_dir=backup_dir)
        self.tokens = TokenCounter(settings.tokens.encoding, settings.tokens.tiktoken_mode, settings.tokens.chars_per_token)
        self.secrets = SecretScanner(settings.security.extra_secret_patterns)
        self.guard = PathGuard(settings.security.allowed_roots)
        self.projects = ProjectRegistry(self.db, self.guard)
        self.embeddings = EmbeddingService(settings, self.db, provider=embedding_provider)
        self.indexer = Indexer(settings, self.db, self.tokens, self.secrets, self.guard, embedder=self.embeddings)
        self.retrieval = RetrievalEngine(settings, self.embeddings)
        self.reader = SourceReader(settings, self.tokens, self.secrets, self.guard)
        self.lsp: LspAdapter = lsp or make_lsp_adapter(
            settings.code.lsp, work_dir=self.data_dir / "lsp", timeout_s=settings.code.lsp_timeout_s,
            idle_s=settings.code.lsp_idle_s,
        )
        self.intel = CodeIntel(settings, self.tokens, self.reader, lsp=self.lsp)
        self.receipts = ReceiptStore(settings, self.secrets)
        self.assembly = AssemblyEngine(settings, self.retrieval, self.tokens, self.receipts, self.intel)
        self.memory = MemoryEngine(settings, self.tokens, self.secrets, self.embeddings)
        self.retrieval.add_source(MemorySource(settings.memory, self.embeddings))
        self.receipts.add_resolver(MemoryResolver(settings.memory))
        self.assembly.add_provider(MemoryAssemblyProvider(settings.memory))
        self.assembly.memory = self.memory
        self.assembly.source_check = lambda scope, paths: self.reader.chunk_freshness(
            scope, self.projects.root_of(scope.project_id), paths)
        self.usage = UsageRecorder(settings, self.db, self.tokens, self.projects.scope)
        self.usage.prune()
        self.watchers = WatcherManager(self)
        self._open_lock = threading.Lock()
        self._reconciled: dict[str, tuple[float, list[str]]] = {}  # open_project: when a project was last indexed, and any problems

    def on_tool_call(self, name: str, kwargs: dict[str, Any], ok: bool, err: str | None, seconds: float,
                     result: Any = None) -> None:
        """Hook invoked by the MCP tool wrapper after every call."""
        self.usage.record_tool_call(name, kwargs, ok, err, seconds, result)

    def scope(self, project_id: str) -> ProjectScope:
        return self.projects.scope(project_id)

    def readable_scope(self, project_id: str, other: str | None) -> ProjectScope:
        """Scope for reading `other`'s data on behalf of `project_id`; requires an explicit grant (CLI: `project grant`)."""
        if not other or other == project_id:
            return self.scope(project_id)
        if other not in self.projects.readable_projects(project_id):
            raise AccessDenied(
                f"project {project_id!r} has not been granted read access to {other!r}",
                hint="an operator must run `context-gateway project grant` first; sharing is never implicit",
            )
        return self.scope(other)

    def index(
        self, project_id: str, *, force: bool = False, paths: list[str] | None = None
    ) -> IndexReport:
        scope = self.scope(project_id)
        report = self.indexer.index_project(scope, self.projects.root_of(project_id), force=force, paths=paths)
        try:
            filled = self.embeddings.backfill(scope)
            if filled:
                log.info("embedding backfill: %d chunks", filled)
        except Exception as exc:  # embeddings are an enhancement; never fail an index run because of them
            msg = f"embedding backfill failed: {exc}"
            log.warning(msg)
            report.warnings.append(msg)
        try:  # after the chunk backfill, which prunes vectors of other model keys
            filled_mem = self.memory.backfill_embeddings(scope)
            if filled_mem:
                log.info("embedding backfill: %d memories", filled_mem)
        except Exception as exc:
            msg = f"memory embedding backfill failed: {exc}"
            log.warning(msg)
            report.warnings.append(msg)
        if paths is None:
            try:
                self.embeddings.evict_unused(scope)
            except sqlite3.Error as exc:
                msg = f"embedding cache eviction failed: {exc}"
                log.warning(msg)
                report.warnings.append(msg)
        return report

    def index_status(self, project_id: str) -> dict[str, Any]:
        scope = self.scope(project_id)
        out = self.indexer.status(scope)
        out["embeddings"] = {**self.embeddings.status(), "vectors": self.embeddings.vector_count(scope)}
        return out

    def open_project(self, root_path: str, project_id: str | None = None) -> tuple[str, list[str]]:
        """Start work on a workspace in one step (what project_register plus an index run do): reuse the project
        registered for this root, else register it, keep a watcher on it, and index it. A project with a watcher is
        indexed once per server process (and whenever its index is empty); without one (`serve` without --watch) the
        index is refreshed at most every `_REFRESH_S` seconds. Returns (project_id, notes for the caller). Calls are
        serialized so two sub-agents starting on the same root cannot register or index it twice."""
        with self._open_lock:
            try:
                pid, created = self._register_root(root_path, project_id)
            except sqlite3.IntegrityError:  # another server process registered the same id first
                pid, created = self._register_root(root_path, project_id)
            notes = [f"registered project {pid!r}"] if created else []
            watching = self.watchers.ensure(pid)
            chunks = self.indexer.status(self.scope(pid))["chunks"]
            seen = self._reconciled.get(pid)
            due = seen is None or (not watching and time.monotonic() - seen[0] > _REFRESH_S)
            if created or due or not chunks:
                try:
                    rep = self.index(pid)
                except IndexBusy:
                    if not chunks:
                        raise IndexBusy("the first index of this project is still running",
                                        hint="retry in a few seconds; assembling now would return an empty package") from None
                    notes.append("an index run is already in progress; results may miss the newest edits")
                else:
                    problems = []
                    if rep.errors:
                        problems.append(f"{len(rep.errors)} file(s) could not be indexed (see project_get_state or the project state resource)")
                    if rep.truncated:
                        problems.append("indexing stopped at indexing.max_files; part of the repository is not searchable")
                    self._reconciled[pid] = (time.monotonic(), problems)
                    notes.append(f"indexed {rep.indexed + rep.updated} new/changed of {rep.files_seen} files in {rep.duration_s:.1f}s")
                    seen = self._reconciled[pid]
            return pid, [*notes, *(seen[1] if seen else [])]

    def _register_root(self, root_path: str, project_id: str | None) -> tuple[str, bool]:
        if project_id is None:
            ids = self.projects.ids_for_root(root_path)
            if len(ids) > 1:
                raise InvalidInput(f"{len(ids)} projects share this root ({', '.join(ids)})", hint="pass project_id to choose one")
            project_id = ids[0] if ids else None
        info, created = self.projects.register(root_path, project_id=project_id)
        return info["project_id"], created

    def search(
        self,
        project_id: str,
        query: str,
        *,
        limit: int | None = None,
        filters: Filters | None = None,
        mode: str = "hybrid",
        include_projects: list[str] | None = None,
        via: str = "search",
    ) -> SearchResponse:
        t0 = time.perf_counter()
        resp = self._search(project_id, query, limit, filters, mode, include_projects)
        self.usage.record_search(project_id, via, resp, (time.perf_counter() - t0) * 1000.0)
        return resp

    def _search(
        self,
        project_id: str,
        query: str,
        limit: int | None,
        filters: Filters | None,
        mode: str,
        include_projects: list[str] | None,
    ) -> SearchResponse:
        resp = self.retrieval.search(self.scope(project_id), query, limit=limit, filters=filters, mode=mode)
        extra = [p for p in dict.fromkeys(include_projects or []) if p != project_id]
        if not extra:
            return resp
        merged = list(resp.items)
        for other in extra:
            sc = self.readable_scope(project_id, other)
            r2 = self.retrieval.search(sc, query, limit=limit, filters=filters, mode=mode)
            for c in r2.items:
                c.extra["project_id"] = other
                c.source_id = f"{other}:{c.source_id}"
            merged.extend(r2.items)
            resp.warnings.extend(w for w in r2.warnings if w not in resp.warnings)
            resp.candidates_considered += r2.candidates_considered
        merged.sort(key=lambda c: -c.score)
        cap = max(1, min(limit or self.settings.retrieval.default_limit, self.settings.retrieval.max_limit))
        return dataclasses.replace(resp, items=merged[:cap])

    def assemble(self, project_id: str, request: AssembleRequest) -> AssembleResult:
        scope = self.scope(project_id)
        res = self.assembly.assemble(scope, request)
        self.usage.record_assembly(scope, res)
        return res

    def load_items(self, scope: ProjectScope, item_ids: list[str]) -> list[Candidate]:
        """Current state of gateway items by id: file chunks and project memories."""
        ids = list(dict.fromkeys(item_ids))
        mem_ids = [i for i in ids if i.startswith("mem_")]
        out = ChunkSource.load(scope, [i for i in ids if i not in mem_ids])
        if mem_ids:
            out.extend(self.memory.load_candidates(scope, mem_ids))
        return out

    def close(self) -> None:
        self.watchers.stop_all()
        try:
            self.lsp.close()
        finally:
            try:
                self.embeddings.close()
            finally:
                self.db.close()

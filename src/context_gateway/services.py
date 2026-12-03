"""Dependency container: builds the engines once and hands out project-scoped handles."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

from .assembly.engine import AssembleRequest, AssembleResult, AssemblyEngine
from .assembly.receipts import ReceiptStore
from .code.intel import CodeIntel
from .code.lsp import LspAdapter, NullLspAdapter
from .code.source import SourceReader
from .config import Settings
from .embeddings.base import EmbeddingProvider
from .embeddings.service import EmbeddingService
from .errors import AccessDenied
from .indexing.indexer import IndexReport, Indexer
from .log import get_logger
from .projects import ProjectRegistry
from .retrieval.engine import RetrievalEngine
from .retrieval.types import Filters, SearchResponse
from .security.paths import PathGuard
from .security.secrets import SecretScanner
from .storage.db import Database
from .storage.migrations import migrate
from .storage.scope import ProjectScope
from .tokens.counter import TokenCounter

log = get_logger("services")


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
        self.intel = CodeIntel(settings, self.tokens, self.reader)
        self.lsp: LspAdapter = lsp or NullLspAdapter()
        self.receipts = ReceiptStore()
        self.assembly = AssemblyEngine(settings, self.retrieval, self.tokens, self.receipts, self.intel)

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
        return report

    def index_status(self, project_id: str) -> dict[str, Any]:
        scope = self.scope(project_id)
        out = self.indexer.status(scope)
        out["embeddings"] = {**self.embeddings.status(), "vectors": self.embeddings.vector_count(scope)}
        return out

    def search(
        self,
        project_id: str,
        query: str,
        *,
        limit: int | None = None,
        filters: Filters | None = None,
        mode: str = "hybrid",
        include_projects: list[str] | None = None,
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
        return self.assembly.assemble(self.scope(project_id), request)

    def close(self) -> None:
        self.db.close()

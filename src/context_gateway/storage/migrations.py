"""Versioned schema migrations. Append new Migration entries; never edit applied ones."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from ..errors import StorageError
from ..log import get_logger
from .db import Database

log = get_logger("migrations")


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sql: str


M1_CORE = """
CREATE TABLE projects (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  description TEXT,
  root_path TEXT NOT NULL,
  config_json TEXT NOT NULL DEFAULT '{}',
  state_json TEXT NOT NULL DEFAULT '{}',
  state_version INTEGER NOT NULL DEFAULT 0,
  data_version INTEGER NOT NULL DEFAULT 0,
  archived INTEGER NOT NULL DEFAULT 0,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
CREATE TABLE project_grants (
  grantor TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  grantee TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  scope TEXT NOT NULL DEFAULT 'read',
  created_at REAL NOT NULL,
  PRIMARY KEY (grantor, grantee)
);
CREATE TABLE sources (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  path TEXT NOT NULL,
  kind TEXT NOT NULL DEFAULT 'file',
  language TEXT,
  size INTEGER,
  mtime_ns INTEGER,
  modified_at REAL,
  content_hash TEXT,
  status TEXT NOT NULL DEFAULT 'indexed',
  error TEXT,
  token_count INTEGER NOT NULL DEFAULT 0,
  line_count INTEGER NOT NULL DEFAULT 0,
  chunk_count INTEGER NOT NULL DEFAULT 0,
  indexed_at REAL,
  created_at REAL NOT NULL,
  UNIQUE (project_id, path)
);
CREATE TABLE chunks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ref TEXT NOT NULL,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  ordinal INTEGER NOT NULL,
  start_line INTEGER NOT NULL,
  end_line INTEGER NOT NULL,
  kind TEXT NOT NULL DEFAULT 'code',
  content TEXT NOT NULL,
  symbols TEXT NOT NULL DEFAULT '',
  content_hash TEXT NOT NULL,
  normalized_hash TEXT,
  token_count INTEGER NOT NULL,
  secret_count INTEGER NOT NULL DEFAULT 0,
  UNIQUE (project_id, ref)
);
CREATE INDEX idx_chunks_source ON chunks(source_id);
CREATE INDEX idx_chunks_project_hash ON chunks(project_id, content_hash);
CREATE VIRTUAL TABLE chunks_fts USING fts5(content, terms, path, tokenize = 'porter unicode61 remove_diacritics 2');
CREATE TABLE symbols (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  name TEXT NOT NULL,
  qualified_name TEXT NOT NULL,
  kind TEXT NOT NULL,
  start_line INTEGER NOT NULL,
  end_line INTEGER NOT NULL,
  signature TEXT,
  parent TEXT,
  doc TEXT,
  language TEXT
);
CREATE INDEX idx_symbols_name ON symbols(project_id, name COLLATE NOCASE);
CREATE INDEX idx_symbols_source ON symbols(source_id);
CREATE TABLE deps (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  target TEXT NOT NULL,
  names TEXT NOT NULL DEFAULT '',
  level INTEGER NOT NULL DEFAULT 0,
  kind TEXT NOT NULL DEFAULT 'import',
  line INTEGER,
  target_source_id INTEGER REFERENCES sources(id) ON DELETE SET NULL
);
CREATE INDEX idx_deps_source ON deps(source_id);
CREATE INDEX idx_deps_target ON deps(project_id, target_source_id);
CREATE TABLE index_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  status TEXT NOT NULL,
  started_at REAL NOT NULL,
  heartbeat_at REAL NOT NULL,
  finished_at REAL,
  pid INTEGER,
  stats_json TEXT NOT NULL DEFAULT '{}',
  error TEXT
);
CREATE INDEX idx_index_runs_project ON index_runs(project_id, status);
"""

M2_VECTORS = """
CREATE TABLE vectors (
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  owner_type TEXT NOT NULL,
  owner_id INTEGER NOT NULL,
  model_key TEXT NOT NULL,
  dim INTEGER NOT NULL,
  vec BLOB NOT NULL,
  content_hash TEXT NOT NULL,
  PRIMARY KEY (project_id, owner_type, owner_id, model_key)
) WITHOUT ROWID;
CREATE TABLE embedding_cache (
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  model_key TEXT NOT NULL,
  content_hash TEXT NOT NULL,
  dim INTEGER NOT NULL,
  vec BLOB NOT NULL,
  last_used REAL NOT NULL,
  PRIMARY KEY (project_id, model_key, content_hash)
) WITHOUT ROWID;
"""

M3_RECEIPTS = """
CREATE TABLE context_receipts (
  package_id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  task TEXT NOT NULL,
  role TEXT,
  profile TEXT NOT NULL,
  budget INTEGER NOT NULL,
  package_tokens INTEGER NOT NULL,
  token_method TEXT NOT NULL,
  previous_ids_json TEXT NOT NULL DEFAULT '[]',
  explain_json TEXT NOT NULL DEFAULT '{}',
  created_at REAL NOT NULL
);
CREATE INDEX idx_receipts_project ON context_receipts(project_id, created_at);
CREATE TABLE receipt_items (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  package_id TEXT NOT NULL REFERENCES context_receipts(package_id) ON DELETE CASCADE,
  item_id TEXT NOT NULL,
  item_type TEXT NOT NULL,
  source_id TEXT NOT NULL,
  kind TEXT,
  category TEXT NOT NULL,
  representation TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'new',
  content_hash TEXT NOT NULL,
  location TEXT,
  tokens INTEGER NOT NULL,
  score REAL,
  reason TEXT,
  last_modified REAL
);
CREATE INDEX idx_receipt_items_pkg ON receipt_items(package_id);
CREATE INDEX idx_receipt_items_item ON receipt_items(project_id, item_id);
CREATE TABLE retrieval_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  ts REAL NOT NULL,
  tool TEXT NOT NULL,
  query TEXT,
  item_id TEXT NOT NULL,
  source_id TEXT,
  content_hash TEXT,
  score REAL,
  package_id TEXT
);
CREATE INDEX idx_retrieval_log_item ON retrieval_log(project_id, item_id, ts);
"""

M4_MEMORY = """
CREATE TABLE memories (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ref TEXT NOT NULL,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  level INTEGER NOT NULL DEFAULT 1,
  kind TEXT NOT NULL DEFAULT 'note',
  title TEXT NOT NULL,
  content TEXT NOT NULL,
  tags_json TEXT NOT NULL DEFAULT '[]',
  metadata_json TEXT NOT NULL DEFAULT '{}',
  epistemic_status TEXT NOT NULL DEFAULT 'inferred',
  confidence REAL NOT NULL DEFAULT 0.7,
  importance REAL NOT NULL DEFAULT 0.5,
  protected INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'active',
  version INTEGER NOT NULL DEFAULT 1,
  source_type TEXT,
  source_uri TEXT,
  source_id TEXT,
  parent_ref TEXT,
  author TEXT,
  content_hash TEXT NOT NULL,
  normalized_hash TEXT NOT NULL,
  token_count INTEGER NOT NULL DEFAULT 0,
  secret_count INTEGER NOT NULL DEFAULT 0,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL,
  last_verified_at REAL,
  archived_at REAL,
  UNIQUE (project_id, ref)
);
CREATE INDEX idx_memories_project ON memories(project_id, status, level, kind);
CREATE INDEX idx_memories_norm ON memories(project_id, normalized_hash);
CREATE TABLE memory_versions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  ref TEXT NOT NULL,
  version INTEGER NOT NULL,
  title TEXT NOT NULL,
  content TEXT NOT NULL,
  level INTEGER NOT NULL,
  kind TEXT NOT NULL,
  tags_json TEXT NOT NULL DEFAULT '[]',
  metadata_json TEXT NOT NULL DEFAULT '{}',
  epistemic_status TEXT NOT NULL,
  confidence REAL NOT NULL,
  importance REAL NOT NULL,
  status TEXT NOT NULL,
  content_hash TEXT NOT NULL,
  change_reason TEXT,
  changed_by TEXT,
  created_at REAL NOT NULL
);
CREATE INDEX idx_memory_versions ON memory_versions(project_id, ref, version);
CREATE TABLE memory_links (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  from_ref TEXT NOT NULL,
  to_ref TEXT NOT NULL,
  relation TEXT NOT NULL,
  note TEXT,
  created_at REAL NOT NULL,
  UNIQUE (project_id, from_ref, to_ref, relation)
);
CREATE INDEX idx_memory_links_to ON memory_links(project_id, to_ref);
CREATE TABLE memory_conflicts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  ref_a TEXT NOT NULL,
  ref_b TEXT NOT NULL,
  kind TEXT NOT NULL,
  reason TEXT NOT NULL,
  signals_json TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL DEFAULT 'open',
  resolution TEXT,
  created_at REAL NOT NULL,
  resolved_at REAL,
  UNIQUE (project_id, ref_a, ref_b)
);
CREATE INDEX idx_memory_conflicts ON memory_conflicts(project_id, status);
CREATE VIRTUAL TABLE memories_fts USING fts5(title, content, tags, terms, tokenize='unicode61 remove_diacritics 2');
CREATE TABLE tasks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ref TEXT NOT NULL,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  title TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'planned',
  summary TEXT,
  outcome TEXT,
  memory_refs_json TEXT NOT NULL DEFAULT '[]',
  files_json TEXT NOT NULL DEFAULT '[]',
  agent TEXT,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL,
  completed_at REAL,
  UNIQUE (project_id, ref)
);
CREATE INDEX idx_tasks_project ON tasks(project_id, updated_at);
"""

M5_USAGE = """
CREATE TABLE usage_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  ts REAL NOT NULL,
  tool TEXT NOT NULL,
  kind TEXT NOT NULL,
  ok INTEGER NOT NULL DEFAULT 1,
  error_code TEXT,
  latency_ms REAL NOT NULL DEFAULT 0,
  engine_ms REAL,
  request_tokens INTEGER,
  response_tokens INTEGER,
  items INTEGER,
  cache_hit INTEGER,
  package_id TEXT,
  budget INTEGER,
  package_tokens INTEGER,
  baseline_files_tokens INTEGER,
  baseline_repo_tokens INTEGER,
  dup_items INTEGER,
  dup_tokens INTEGER,
  detail_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX idx_usage_project_ts ON usage_events(project_id, ts);
CREATE INDEX idx_usage_project_kind ON usage_events(project_id, kind, ts);
"""

M6_RECEIPT_STATE = """
ALTER TABLE receipt_items ADD COLUMN state_hash TEXT;
"""

M7_RETRIEVAL_REPRESENTATION = """
ALTER TABLE retrieval_log ADD COLUMN representation TEXT;
"""

MIGRATIONS: list[Migration] = [
    Migration(1, "core: projects, sources, chunks, fts, symbols, deps, index_runs", M1_CORE),
    Migration(2, "vectors and embedding cache", M2_VECTORS),
    Migration(3, "context receipts, receipt items, retrieval log", M3_RECEIPTS),
    Migration(4, "memories, versions, links, conflicts, tasks", M4_MEMORY),
    Migration(5, "usage analytics events", M5_USAGE),
    Migration(6, "receipt items record the delivered memory state (version/status/authority)", M6_RECEIPT_STATE),
    Migration(7, "retrieval log records how each item was returned (pointer, chunk, lines, memory...)",
              M7_RETRIEVAL_REPRESENTATION),
]


def _statements(script: str) -> list[str]:
    out: list[str] = []
    buf = ""
    for line in script.splitlines(keepends=True):
        buf += line
        if sqlite3.complete_statement(buf):
            stmt = buf.strip()
            if stmt:
                out.append(stmt)
            buf = ""
    if buf.strip():
        out.append(buf.strip())
    return out


def current_version(db: Database) -> int:
    row = db.query_one("SELECT name FROM sqlite_master WHERE type='table' AND name='schema_migrations'")
    if row is None:
        return 0
    return int(db.scalar("SELECT MAX(version) FROM schema_migrations", default=0))


def latest_version() -> int:
    return MIGRATIONS[-1].version


def migrate(db: Database, *, backup_dir: Path | None = None) -> list[int]:
    """Apply pending migrations, each atomically. Returns the versions applied."""
    db.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations "
        "(version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at REAL NOT NULL)"
    )
    have = current_version(db)
    if have > latest_version():
        raise StorageError(
            f"database schema v{have} is newer than this gateway supports (v{latest_version()})",
            hint="upgrade context-gateway or restore an older backup",
        )
    pending = [m for m in MIGRATIONS if m.version > have]
    if not pending:
        return []
    if have > 0 and backup_dir is not None and db.path.exists():
        backup_dir.mkdir(parents=True, exist_ok=True)
        try:
            db.backup_to(backup_dir / f"pre-migration-v{have}.db")
        except (OSError, sqlite3.Error) as exc:  # a failed safety copy must not block start-up, but must be visible
            log.warning("pre-migration backup failed: %s", exc)
    applied: list[int] = []
    for m in pending:
        with db.transaction():
            for stmt in _statements(m.sql):
                db.execute(stmt)
            db.execute(
                "INSERT INTO schema_migrations(version, name, applied_at) VALUES (?, ?, ?)",
                (m.version, m.name, time.time()),
            )
        applied.append(m.version)
        log.info("applied migration", extra={"version": m.version, "migration": m.name})
    return applied

"""Diagnostics (`doctor`) and statistics (`stats`)."""

from __future__ import annotations

import platform
import sqlite3
import sys
from typing import Any

from .services import Services
from .storage.migrations import current_version, latest_version


def _check(name: str, status: str, detail: str) -> dict[str, str]:
    return {"name": name, "status": status, "detail": detail}


def run_doctor(svc: Services) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    out.append(_check("python", "ok", f"{platform.python_version()} on {platform.system()}"))
    out.append(_check("sqlite", "ok", f"sqlite {sqlite3.sqlite_version}"))
    try:
        svc.db.query("SELECT count(*) FROM chunks_fts")
        out.append(_check("fts5", "ok", "FTS5 index available"))
    except sqlite3.Error as exc:
        out.append(_check("fts5", "fail", f"FTS5 unavailable: {exc}"))
    problems = svc.db.integrity_check()
    out.append(_check("integrity", "ok" if not problems else "fail", "integrity_check ok" if not problems else "; ".join(problems[:3])))
    cur, latest = current_version(svc.db), latest_version()
    out.append(_check("schema", "ok" if cur == latest else "fail", f"v{cur} (latest v{latest})"))
    out.append(_check("database", "ok", f"{svc.db.path}"))
    out.append(_check("projects", "ok", f"{len(svc.projects.list())} registered"))

    desc = svc.tokens.describe()
    if desc.get("method") == "tiktoken":
        out.append(_check("tokenizer", "ok", f"tiktoken {desc.get('encoding')} (exact for OpenAI-family tokenizers; estimate for others)"))
    else:
        out.append(_check("tokenizer", "warn", f"heuristic ESTIMATE ({desc.get('chars_per_token')} chars/token): {desc.get('fallback_reason')}"))

    orphan_fts = svc.db.scalar("SELECT count(*) FROM chunks_fts WHERE rowid NOT IN (SELECT id FROM chunks)", default=0)
    out.append(_check("fts-consistency", "ok" if not orphan_fts else "fail", f"{orphan_fts} orphaned FTS rows"))
    orphan_vec = svc.db.scalar(
        "SELECT count(*) FROM vectors WHERE owner_type='chunk' AND owner_id NOT IN (SELECT id FROM chunks)", default=0
    )
    out.append(_check("vector-consistency", "ok" if not orphan_vec else "fail", f"{orphan_vec} orphaned vectors"))
    running = svc.db.scalar("SELECT count(*) FROM index_runs WHERE status IN ('running','interrupted')", default=0)
    out.append(_check("index-runs", "ok" if not running else "warn", f"{running} running/interrupted run(s); the next index run resumes and repairs"))
    emb = svc.embeddings.status()
    if emb["available"]:
        sev = "ok" if emb["provider"] != "hashing" else "warn"
        out.append(_check("embeddings", sev, f"{emb['provider']} ({emb['model_key']}): {emb['quality']}; vector backend {emb['vector_backend']}"))
    else:
        out.append(_check("embeddings", "warn", f"{emb['provider']} unavailable: {emb['reason']}. Search falls back to lexical (keyword) only"))
    out.append(_check("lsp", "ok", f"adapter '{svc.lsp.name}' (interface only; reference finding is text-based)"))
    for hook in getattr(svc, "doctor_hooks", []):
        out.extend(hook(svc))
    return out


def collect_stats(svc: Services, project_id: str) -> dict[str, Any]:
    info = svc.projects.get(project_id)
    stats: dict[str, Any] = {"project": info, "index": svc.index_status(project_id)}
    hook = getattr(svc, "stats_hook", None)
    if hook is not None:
        stats.update(hook(project_id))
    return stats


def format_stats(stats: dict[str, Any]) -> str:
    p, ix = stats["project"], stats["index"]
    lines = [
        f"Project: {p['project_id']} ({p['root_path']})",
        f"Files: {ix['files_by_status']}  chunks: {ix['chunks']}  symbols: {ix['symbols']}  indexed tokens (ESTIMATE): {ix['indexed_tokens_estimate']}",
    ]
    for key in ("memory", "usage"):
        if key in stats:
            lines.append(f"{key}: {stats[key]}")
    return "\n".join(lines)


def python_executable() -> str:
    return sys.executable

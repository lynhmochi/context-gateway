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
        cpt = desc.get("chars_per_token")
        ratio = f" ({cpt} chars/token)" if cpt else ""
        out.append(_check("tokenizer", "warn", f"heuristic ESTIMATE{ratio}: {desc.get('fallback_reason')}"))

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
    lsp_reason = svc.lsp.unavailable_reason()
    if svc.lsp.name == "none":
        out.append(_check("lsp", "ok", f"off ({lsp_reason}); code_find_references is lexical"))
    elif lsp_reason:
        out.append(_check("lsp", "warn", f"{svc.lsp.name} unavailable: {lsp_reason}; code_find_references falls back to lexical"))
    else:
        langs = ", ".join(sorted(svc.lsp.languages))
        out.append(_check("lsp", "ok", f"{svc.lsp.name} available for {langs} (position-based references; otherwise lexical)"))
    if emb.get("backend_note"):
        out.append(_check("vector-backend", "warn", emb["backend_note"]))
    w = svc.watchers.status()
    out.append(_check("watcher", "ok", f"{'enabled, watching ' + str(len(w['watching'])) + ' project(s)' if w['enabled'] else 'off (indexing.watch=false)'}"))
    for hook in getattr(svc, "doctor_hooks", []):
        out.extend(hook(svc))
    return out


def collect_stats(svc: Services, project_id: str) -> dict[str, Any]:
    scope = svc.scope(project_id)
    return {
        "project": svc.projects.get(project_id),
        "index": svc.index_status(project_id),
        "memory": svc.memory.counts(scope),
        "usage": svc.usage.summary(scope),
    }


def _n(v: object) -> str:
    return "n/a" if v is None else str(v)


def _fmt_savings(s: dict[str, Any]) -> str:
    if not s["baseline_tokens"]:
        return "n/a (no comparable packages yet)"
    return f"{s['saved_tokens']:+d} tokens ({s['saved_pct']}%) of a {s['baseline_tokens']}-token baseline vs {s['package_tokens']} delivered"


def format_stats(stats: dict[str, Any]) -> str:
    p, ix = stats["project"], stats["index"]
    lines = [
        f"Project: {p['project_id']} ({p['root_path']})",
        f"Index: files {ix['files_by_status']}, chunks {ix['chunks']}, symbols {ix['symbols']}, "
        f"indexed tokens (ESTIMATE) {ix['indexed_tokens_estimate']}",
    ]
    m = stats.get("memory")
    if m:
        lines.append(
            f"Memory: {m['active']} active ({', '.join(f'{k}={v}' for k, v in m['by_level'].items())}), "
            f"{m['active_decisions']} decisions, {m['archived']} archived, {m['superseded']} superseded, "
            f"{m['open_conflicts']} open conflicts"
        )
    u = stats.get("usage")
    if u:
        lat = u["retrieval_latency_ms"]
        lines.append(f"Usage ({'enabled' if u['enabled'] else 'DISABLED'}, {u['events']} events, tokens: {u['token_method']})")
        hit = "n/a" if u["cache_hit_rate"] is None else f"{u['cache_hit_rate']:.0%}"
        lines.append(
            f"  retrieval: {u['retrieval_requests']} requests, cache hit rate {hit}, "
            f"latency avg/p50/p95 {_n(lat['avg'])}/{_n(lat['p50'])}/{_n(lat['p95'])} ms"
        )
        util = "n/a" if u["avg_budget_utilization"] is None else f"{u['avg_budget_utilization']:.0%}"
        lines.append(
            f"  assembly: {u['packages']} packages, avg ~{_n(u['avg_package_tokens_estimate'])} tokens, avg budget utilization {util}"
        )
        lines.append(f"  duplicate context avoided: ~{u['duplicate_tokens_avoided_estimate']} tokens (ESTIMATE)")
        lines.append(f"  ESTIMATED savings vs. selected files: {_fmt_savings(u['estimated_savings_vs_selected_files'])}")
        lines.append(f"  ESTIMATED savings vs. loading the whole index: {_fmt_savings(u['estimated_savings_vs_full_index'])}")
        lines.append("  (estimates from the gateway's own token counter; not provider billing; no prompt-caching claims)")
    return "\n".join(lines)


def format_usage(rep: dict[str, Any]) -> str:
    r, a, d, t = rep["retrieval"], rep["assembly"], rep["duplicates_avoided"], rep["tool_calls"]
    w = rep["window"]
    lat = r["latency_ms"]
    hit = "n/a" if r["cache_hit_rate"] is None else f"{r['cache_hit_rate']:.0%}"
    util = "n/a" if a["avg_budget_utilization"] is None else f"{a['avg_budget_utilization']:.0%}"
    lines = [
        f"Usage report for '{rep['project_id']}' ({w['events']} events, {w['first_event']} .. {w['last_event']}); tokens: {rep['token_method']}",
        f"Retrieval: {r['requests']} requests ({r['by_entry_point']}), {r['items_returned']} items returned "
        f"({r['bodies_delivered']} bodies, {r['pointers_returned']} pointers) from {r['documents_retrieved']} documents, "
        f"{r['zero_result_requests']} empty, "
        f"cache hits {r['cache_hits']} ({hit}), latency avg/p50/p95/max {_n(lat['avg'])}/{_n(lat['p50'])}/{_n(lat['p95'])}/{_n(lat['max'])} ms",
        f"Assembly: {a['packages']} packages, {a['total_package_tokens_estimate']} tokens total (avg {_n(a['avg_package_tokens_estimate'])}), "
        f"avg budget {_n(a['avg_budget'])}, utilization {util}, {a['over_budget_packages']} over budget, {a['empty_packages']} empty",
        f"Sources used: {rep['sources_used']['distinct']} distinct; top: "
        + (", ".join(f"{s['source_id']} x{s['packages']}" for s in rep["sources_used"]["top"][:5]) or "none"),
        f"Duplicates avoided: ~{d['total_tokens_avoided']} tokens (assemble {d['context_assemble']['items_removed']} items, "
        f"context_deduplicate {d['context_deduplicate_tool']['items_removed']} items)",
        f"Tool calls: {t['total']}, errors {t['errors_by_code'] or 'none'}",
    ]
    for x in t["by_tool"][:12]:
        lines.append(f"  {x['tool']}: {x['calls']} calls, {x['errors']} errors, avg {x['avg_latency_ms']} ms, "
                     f"~{x['response_tokens_estimate']} response tokens")
    sv = rep["estimated_savings"]
    lines.append("ESTIMATED savings (not provider billing; no prompt-caching claims):")
    for key in ("vs_selected_files", "vs_full_index"):
        s = sv[key]
        lines.append(f"  {key}: {_fmt_savings(s)}; {s['packages_compared']} packages, {s['packages_larger_than_baseline']} larger than baseline")
    c = rep["client_reported_usage"]
    lines.append(f"Client-reported (unverified): {c['reports']} reports, input {c['input_tokens']}, output {c['output_tokens']}")
    lines.extend(f"note: {n}" for n in rep["notes"])
    return "\n".join(lines)


def python_executable() -> str:
    return sys.executable

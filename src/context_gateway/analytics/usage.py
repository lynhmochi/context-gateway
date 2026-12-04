"""Usage Analytics Engine: records what the gateway did and reports ESTIMATED token savings.

Honesty rules (SPEC 3.8):
* every token figure is an ESTIMATE from the gateway's own counter (tiktoken when cached, otherwise chars/token);
* savings compare a delivered context package with what an agent would otherwise have read from the indexed
  project; they are not provider billing and say nothing about provider-side prompt caching;
* an MCP server cannot observe model output tokens; they appear only when the client reports them, and are
  shown separately as "client-reported, unverified".

Recording never raises: analytics must not be able to break a tool call.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from ..config import Settings
from ..errors import InvalidInput, ProjectNotFound
from ..log import get_logger
from ..storage.db import Database
from ..storage.scope import ProjectScope
from ..tokens.counter import TokenCounter
from ..util import iso, jdumps

log = get_logger("analytics")

_PRUNE_EVERY = 500  # records between opportunistic retention sweeps
_MAX_LATENCY_ROWS = 50_000

SAVINGS_LABEL = (
    "ESTIMATED savings: tokens of the delivered package vs. tokens of indexed content that would otherwise be "
    "loaded. Computed with the gateway's own token counter; this is not provider billing and does not measure "
    "provider-side prompt caching."
)


def _pct(part: float, whole: float) -> float | None:
    return round(100.0 * part / whole, 1) if whole else None


def _percentile(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    idx = max(0, min(len(sorted_vals) - 1, int(round(q * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 2)


def _to_plain(result: Any) -> Any:
    dump = getattr(result, "model_dump", None)
    return dump(mode="json") if callable(dump) else result


class UsageRecorder:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        tokens: TokenCounter,
        scope_of: Callable[[str], ProjectScope],
    ):
        self._cfg = settings.analytics
        self._db = db
        self._tokens = tokens
        self._scope_of = scope_of
        self._since_prune = 0

    @property
    def enabled(self) -> bool:
        return self._cfg.enabled

    # ------------------------------------------------------------------ recording
    def _insert(self, project_id: str | None, tool: str, kind: str, *, ok: bool = True, error_code: str | None = None,
                latency_ms: float = 0.0, detail: dict[str, Any] | None = None, **cols: Any) -> None:
        if not self.enabled or not project_id:
            return
        try:
            scope = self._scope_of(project_id)
            scope.insert("usage_events", {
                "ts": time.time(), "tool": tool, "kind": kind, "ok": int(ok), "error_code": error_code,
                "latency_ms": round(float(latency_ms), 3), "detail_json": jdumps(detail or {}), **cols,
            })
            self._since_prune += 1
            if self._since_prune >= _PRUNE_EVERY:
                self._since_prune = 0
                self.prune()
        except ProjectNotFound:
            pass  # a call that named an unknown project has nothing to attribute to
        except Exception:
            log.debug("usage event dropped", exc_info=True)

    def record_search(self, project_id: str, tool: str, resp: Any, latency_ms: float) -> None:
        self._insert(
            project_id, tool, "retrieval", latency_ms=latency_ms, engine_ms=resp.latency_ms, items=len(resp.items),
            cache_hit=int(bool(resp.cache_hit)),
            detail={"mode": resp.mode, "candidates": resp.candidates_considered, "confidence": resp.confidence},
        )

    def record_fetch(self, project_id: str, tool: str, *, matched: int, latency_ms: float) -> None:
        """An explicit fetch (context_retrieve, memory_get) is a retrieval request too; it never uses the query cache,
        so cache_hit stays NULL and the hit rate is computed over cacheable searches only."""
        self._insert(project_id, tool, "retrieval", latency_ms=latency_ms, items=matched, detail={"fetch": True})

    def record_assembly(self, scope: ProjectScope, res: Any) -> None:
        if not self.enabled:
            return
        try:
            content = [s for s in res.placed if s.rep != "reference"]
            paths = sorted({s.cand.path for s in content if s.cand.kind != "memory" and s.cand.path})
            baseline_files = 0
            if paths:
                marks = ", ".join(f":p{i}" for i in range(len(paths)))
                baseline_files = int(scope.scalar(
                    "SELECT COALESCE(SUM(token_count), 0) FROM sources WHERE project_id = :project_id "
                    f"AND status = 'indexed' AND path IN ({marks})", {f"p{i}": p for i, p in enumerate(paths)}, default=0))
            baseline_repo = int(scope.scalar(
                "SELECT COALESCE(SUM(token_count), 0) FROM sources WHERE project_id = :project_id AND status = 'indexed'",
                default=0))
            b = res.budget
            self._insert(
                scope.project_id, "assemble", "assembly", latency_ms=res.elapsed_ms, engine_ms=res.retrieval_ms,
                items=len(res.placed), package_id=res.package_id, budget=int(b["requested"]),
                package_tokens=int(b["used"]), baseline_files_tokens=baseline_files, baseline_repo_tokens=baseline_repo,
                dup_items=int(res.dedup.get("removed", 0)), dup_tokens=int(res.dedup.get("tokens_avoided", 0)),
                detail={
                    "status": res.status, "profile": res.profile.name, "utilization": b["utilization"],
                    "usable": b["usable"], "files": len(paths), "memories": sum(1 for s in res.placed if s.cand.kind == "memory"),
                    "omitted": len(res.omitted), "candidates": res.candidates_considered, "token_method": b["token_method"],
                },
            )
        except Exception:
            log.debug("assembly usage event dropped", exc_info=True)

    def record_tool_call(self, name: str, kwargs: dict[str, Any], ok: bool, err: str | None, seconds: float,
                         result: Any = None) -> None:
        if not self.enabled:
            return
        plain = _to_plain(result) if result is not None else None
        pid = kwargs.get("project_id") or (plain.get("project_id") if isinstance(plain, dict) else None)
        if not isinstance(pid, str):
            return
        cols: dict[str, Any] = {}
        try:
            cols["request_tokens"] = self._tokens.count(jdumps(kwargs))
            if plain is not None:
                cols["response_tokens"] = self._tokens.count(jdumps(plain))
                if name == "context_deduplicate" and isinstance(plain, dict):
                    cols["dup_items"] = len(plain.get("duplicates") or []) + len(plain.get("already_supplied") or [])
                    cols["dup_tokens"] = int(plain.get("tokens_saved") or 0)
        except Exception:
            log.debug("token count for usage event failed", exc_info=True)
        self._insert(pid, name, "tool_call", ok=ok, error_code=err, latency_ms=seconds * 1000.0, **cols)

    def record_client_usage(self, project_id: str, *, input_tokens: int | None, output_tokens: int | None,
                            model: str | None = None, note: str | None = None) -> bool:
        """Store model token counts the client chose to report (the gateway cannot observe them)."""
        if input_tokens is None and output_tokens is None:
            raise InvalidInput("client usage needs input_tokens and/or output_tokens")
        if not self.enabled:
            return False
        self._scope_of(project_id)  # unknown project -> ProjectNotFound for the caller
        self._insert(
            project_id, "client_report", "client_usage", request_tokens=input_tokens, response_tokens=output_tokens,
            detail={"model": (model or "")[:100], "note": (note or "")[:300]},
        )
        return True

    def prune(self, retention_days: int | None = None) -> int:
        days = self._cfg.retention_days if retention_days is None else retention_days
        if days <= 0:
            return 0
        try:
            cur = self._db.execute("DELETE FROM usage_events WHERE ts < ?", (time.time() - days * 86400.0,))
            return max(0, cur.rowcount)
        except Exception:
            log.debug("usage prune failed", exc_info=True)
            return 0

    # ------------------------------------------------------------------ reporting
    def report(self, scope: ProjectScope, since: float | None = None, until: float | None = None,
               top_sources: int = 10) -> dict[str, Any]:
        win = {"since": since if since is not None else 0.0, "until": until if until is not None else time.time() + 86400.0}
        base = "FROM usage_events WHERE project_id = :project_id AND ts >= :since AND ts <= :until"

        def row(sql: str, extra: dict[str, Any] | None = None) -> Any:
            return scope.query_one(sql, {**win, **(extra or {})})

        total = int(scope.scalar(f"SELECT COUNT(*) {base}", win, default=0))
        first_last = row(f"SELECT MIN(ts) AS a, MAX(ts) AS b {base}")

        lat = sorted(float(r[0]) for r in scope.query(
            f"SELECT latency_ms {base} AND kind = 'retrieval' ORDER BY ts DESC LIMIT {_MAX_LATENCY_ROWS}", win))
        r = row(f"SELECT COUNT(*) AS n, COUNT(cache_hit) AS cacheable, COALESCE(SUM(cache_hit), 0) AS hits, "
                f"COALESCE(SUM(items), 0) AS items, COALESCE(SUM(json_extract(detail_json, '$.candidates')), 0) AS cands, "
                f"COALESCE(SUM(CASE WHEN items = 0 THEN 1 ELSE 0 END), 0) AS empty {base} AND kind = 'retrieval'")
        n_ret, cacheable = int(r["n"]), int(r["cacheable"])
        by_tool = {x["tool"]: int(x["n"]) for x in scope.query(
            f"SELECT tool, COUNT(*) AS n {base} AND kind = 'retrieval' GROUP BY tool", win)}
        g = scope.query_one(  # per-item retrieval history: what was actually handed back, and how
            "SELECT COUNT(*) AS n, COALESCE(SUM(CASE WHEN representation = 'index' THEN 1 ELSE 0 END), 0) AS pointers, "
            "COALESCE(SUM(CASE WHEN representation IS NULL THEN 1 ELSE 0 END), 0) AS unknown, "
            "COUNT(DISTINCT source_id) AS docs FROM retrieval_log WHERE project_id = :project_id "
            "AND tool != 'context_assemble' AND ts >= :since AND ts <= :until", win)
        assert g is not None
        retrieval = {
            "requests": n_ret, "by_entry_point": by_tool, "cache_hits": int(r["hits"]),
            "cache_hit_rate": round(int(r["hits"]) / cacheable, 3) if cacheable else None,
            "candidates_considered": int(r["cands"]), "results_matched": int(r["items"]),
            "items_returned": int(g["n"]), "bodies_delivered": int(g["n"]) - int(g["pointers"]) - int(g["unknown"]),
            "pointers_returned": int(g["pointers"]), "documents_retrieved": int(g["docs"]),
            "avg_results": round(int(r["items"]) / n_ret, 2) if n_ret else None,
            "zero_result_requests": int(r["empty"]),
            "latency_ms": {"avg": round(sum(lat) / len(lat), 2) if lat else None, "p50": _percentile(lat, 0.5),
                           "p95": _percentile(lat, 0.95), "max": round(lat[-1], 2) if lat else None},
        }
        if int(g["unknown"]):
            retrieval["items_representation_unrecorded"] = int(g["unknown"])  # history written before schema v7

        a = row(
            "SELECT COUNT(*) AS n, COALESCE(SUM(package_tokens), 0) AS pkg, COALESCE(AVG(package_tokens), 0) AS avg_pkg, "
            "COALESCE(AVG(budget), 0) AS avg_budget, COALESCE(SUM(items), 0) AS items, "
            "COALESCE(AVG(json_extract(detail_json, '$.utilization')), 0) AS util, "
            "COALESCE(SUM(CASE WHEN json_extract(detail_json, '$.status') = 'over_budget' THEN 1 ELSE 0 END), 0) AS over, "
            "COALESCE(SUM(CASE WHEN json_extract(detail_json, '$.status') = 'empty' THEN 1 ELSE 0 END), 0) AS empty, "
            "COALESCE(AVG(latency_ms), 0) AS ms, COALESCE(SUM(dup_items), 0) AS dup_i, COALESCE(SUM(dup_tokens), 0) AS dup_t, "
            "COALESCE(SUM(baseline_files_tokens), 0) AS bf_all, "
            "COALESCE(SUM(CASE WHEN baseline_files_tokens > 0 THEN baseline_files_tokens END), 0) AS bf, "
            "COALESCE(SUM(CASE WHEN baseline_files_tokens > 0 THEN package_tokens END), 0) AS bf_pkg, "
            "COALESCE(SUM(CASE WHEN baseline_files_tokens > 0 THEN 1 ELSE 0 END), 0) AS bf_n, "
            "COALESCE(SUM(CASE WHEN baseline_files_tokens > 0 AND package_tokens > baseline_files_tokens THEN 1 ELSE 0 END), 0) AS bf_larger, "
            "COALESCE(SUM(CASE WHEN baseline_repo_tokens > 0 THEN baseline_repo_tokens END), 0) AS br, "
            "COALESCE(SUM(CASE WHEN baseline_repo_tokens > 0 THEN package_tokens END), 0) AS br_pkg, "
            "COALESCE(SUM(CASE WHEN baseline_repo_tokens > 0 THEN 1 ELSE 0 END), 0) AS br_n, "
            "COALESCE(SUM(CASE WHEN baseline_repo_tokens > 0 AND package_tokens > baseline_repo_tokens THEN 1 ELSE 0 END), 0) AS br_larger "
            f"{base} AND kind = 'assembly'"
        )
        n_asm = int(a["n"])
        assembly = {
            "packages": n_asm, "total_package_tokens_estimate": int(a["pkg"]),
            "avg_package_tokens_estimate": round(float(a["avg_pkg"]), 1) if n_asm else None,
            "avg_budget": round(float(a["avg_budget"]), 1) if n_asm else None,
            "avg_budget_utilization": round(float(a["util"]), 3) if n_asm else None,
            "over_budget_packages": int(a["over"]), "empty_packages": int(a["empty"]), "items_placed": int(a["items"]),
            "avg_latency_ms": round(float(a["ms"]), 2) if n_asm else None,
        }

        d = row("SELECT COALESCE(SUM(dup_items), 0) AS i, COALESCE(SUM(dup_tokens), 0) AS t "
                f"{base} AND kind = 'tool_call' AND tool = 'context_deduplicate'")
        duplicates = {
            "label": "tokens of duplicate/already-supplied content kept OUT of packages (ESTIMATE)",
            "context_assemble": {"items_removed": int(a["dup_i"]), "tokens_avoided": int(a["dup_t"])},
            "context_deduplicate_tool": {"items_removed": int(d["i"]), "tokens_avoided": int(d["t"])},
            "total_tokens_avoided": int(a["dup_t"]) + int(d["t"]),
        }

        def block(base_tokens: int, pkg: int, n: int, larger: int, what: str) -> dict[str, Any]:
            saved = base_tokens - pkg
            return {"compared_against": what, "packages_compared": n, "baseline_tokens": base_tokens,
                    "package_tokens": pkg, "saved_tokens": saved, "saved_pct": _pct(saved, base_tokens),
                    "packages_larger_than_baseline": larger}

        savings = {
            "label": SAVINGS_LABEL,
            "vs_selected_files": block(int(a["bf"]), int(a["bf_pkg"]), int(a["bf_n"]), int(a["bf_larger"]),
                                       "whole files that contributed content to each package (conservative headline)"),
            "vs_full_index": block(int(a["br"]), int(a["br_pkg"]), int(a["br_n"]), int(a["br_larger"]),
                                   "every indexed token in the project (upper bound: assumes an agent loads everything)"),
            "notes": [
                "saved_tokens is signed: a package can be larger than the files it draws from; the sum is net of those cases",
                "package_tokens include the task text, constraints and any memories, which the file baseline omits "
                "(this understates savings)",
                "packages with no file content are excluded from vs_selected_files",
            ],
        }

        tools = [{
            "tool": x["tool"], "calls": int(x["n"]), "errors": int(x["errors"]),
            "avg_latency_ms": round(float(x["ms"]), 2), "max_latency_ms": round(float(x["mx"]), 2),
            "request_tokens_estimate": int(x["req"]), "response_tokens_estimate": int(x["resp"]),
        } for x in scope.query(
            "SELECT tool, COUNT(*) AS n, COALESCE(SUM(1 - ok), 0) AS errors, AVG(latency_ms) AS ms, MAX(latency_ms) AS mx, "
            "COALESCE(SUM(request_tokens), 0) AS req, COALESCE(SUM(response_tokens), 0) AS resp "
            f"{base} AND kind = 'tool_call' GROUP BY tool ORDER BY n DESC, tool", win)]
        errors = {x["error_code"] or "UNKNOWN": int(x["n"]) for x in scope.query(
            f"SELECT error_code, COUNT(*) AS n {base} AND kind = 'tool_call' AND ok = 0 GROUP BY error_code", win)}

        rwin = {"since": win["since"], "until": win["until"], "top": max(1, min(top_sources, 50))}
        src_total = int(scope.scalar(
            "SELECT COUNT(DISTINCT ri.source_id) FROM receipt_items ri JOIN context_receipts cr "
            "ON cr.package_id = ri.package_id AND cr.project_id = ri.project_id WHERE ri.project_id = :project_id "
            "AND ri.source_id != 'coordinator' AND cr.created_at >= :since AND cr.created_at <= :until", rwin, default=0))
        top = [{
            "source_id": x["source_id"], "kind": x["kind"], "packages": int(x["packages"]), "tokens_delivered_estimate": int(x["tokens"]),
        } for x in scope.query(
            "SELECT ri.source_id, MIN(ri.kind) AS kind, COUNT(DISTINCT ri.package_id) AS packages, SUM(ri.tokens) AS tokens "
            "FROM receipt_items ri JOIN context_receipts cr ON cr.package_id = ri.package_id AND cr.project_id = ri.project_id "
            "WHERE ri.project_id = :project_id AND ri.source_id != 'coordinator' AND cr.created_at >= :since "
            "AND cr.created_at <= :until GROUP BY ri.source_id ORDER BY packages DESC, tokens DESC, ri.source_id LIMIT :top", rwin)]

        c = row("SELECT COUNT(*) AS n, SUM(request_tokens) AS i, SUM(response_tokens) AS o "
                f"{base} AND kind = 'client_usage'")
        client = {
            "label": "client-reported, unverified: an MCP server cannot observe model tokens",
            "reports": int(c["n"]), "input_tokens": int(c["i"]) if c["i"] is not None else None,
            "output_tokens": int(c["o"]) if c["o"] is not None else None,
        }

        return {
            "project_id": scope.project_id,
            "window": {"since": iso(since), "until": iso(until), "first_event": iso(first_last["a"]),
                       "last_event": iso(first_last["b"]), "events": total},
            "token_method": self._tokens.label,
            "retrieval": retrieval, "assembly": assembly, "sources_used": {"distinct": src_total, "top": top},
            "duplicates_avoided": duplicates, "estimated_savings": savings,
            "tool_calls": {"total": sum(t["calls"] for t in tools), "errors_by_code": errors, "by_tool": tools},
            "client_reported_usage": client,
            "notes": [
                "retrieval and tool_call counts are different views of the same traffic (a context_search call is one "
                "tool call and one retrieval request); do not add them",
                "retrieval units: candidates_considered (scored by search requests) >= the ranked search results in "
                "results_matched, which also counts each resolved fetch (context_retrieve/memory_get) and is measured "
                "before response-size shaping; items_returned (= bodies_delivered + pointers_returned) comes from the "
                "per-item retrieval history of what was actually handed back; documents_retrieved counts distinct "
                "source files/memories among items returned; sources_used covers context_assemble packages only",
                "cache hits cover query-result cache hits for context/memory/code search, not retrieval done inside context_assemble",
                "all token figures are ESTIMATES (" + self._tokens.label + ")",
                f"events older than {self._cfg.retention_days} days are pruned" if self._cfg.retention_days > 0
                else "events are kept indefinitely",
            ] + ([] if self.enabled else ["analytics are DISABLED (analytics.enabled=false): no new events are recorded"]),
        }

    def summary(self, scope: ProjectScope) -> dict[str, Any]:
        """Compact view for `stats`."""
        rep = self.report(scope, top_sources=5)
        s = rep["estimated_savings"]["vs_selected_files"]
        return {
            "enabled": self.enabled, "events": rep["window"]["events"], "token_method": rep["token_method"],
            "retrieval_requests": rep["retrieval"]["requests"], "cache_hit_rate": rep["retrieval"]["cache_hit_rate"],
            "retrieval_latency_ms": rep["retrieval"]["latency_ms"], "packages": rep["assembly"]["packages"],
            "avg_budget_utilization": rep["assembly"]["avg_budget_utilization"],
            "avg_package_tokens_estimate": rep["assembly"]["avg_package_tokens_estimate"],
            "duplicate_tokens_avoided_estimate": rep["duplicates_avoided"]["total_tokens_avoided"],
            "estimated_savings_vs_selected_files": {k: s[k] for k in ("baseline_tokens", "package_tokens", "saved_tokens", "saved_pct")},
            "estimated_savings_vs_full_index": {k: rep["estimated_savings"]["vs_full_index"][k]
                                                for k in ("baseline_tokens", "package_tokens", "saved_tokens", "saved_pct")},
            "label": "ESTIMATED savings, not provider billing",
        }

"""Token tools: token_estimate, token_budget_check, token_usage_report, context_deduplicate. All counts are labelled ESTIMATES."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from ..assembly.dedup import EXPERIMENTAL_BRACE_DEDUP_WARNING, DupIndex
from ..assembly.profiles import CONTENT_CATEGORIES, resolve_profile
from ..assembly.receipts import RANK, change_notices
from ..errors import InvalidInput
from ..models import BudgetCheckOut, DedupOut, TokenEstimateOut, UsageReportOut
from ..services import Services
from ..util import sha256_text
from .common import parse_when
from .runtime import gateway_tool

_MAX_ITEMS = 200
_KIND_CATEGORY = {"code": "code", "config": "code", "doc": "project_knowledge", "memory": "project_knowledge"}


class TextItem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str = Field(max_length=2_000_000)
    id: str | None = Field(default=None, max_length=200, description="Label for this text in the results.")
    category: str | None = Field(default=None, description="Budget category: " + ", ".join(CONTENT_CATEGORIES))
    language: str | None = Field(default=None, max_length=32, description=(
        "Source language, if known. Code and config (any value other than markdown, rst or text) is compared byte "
        "for byte; text without a language is treated as prose."))


def _estimate_note(svc: Services) -> str:
    return (
        f"{svc.tokens.label} Counts are ESTIMATES for planning, not provider billing; "
        "the gateway's headroom reserve absorbs tokenizer differences."
    )


def _item_tokens(svc: Services, project_id: str | None, item_ids: list[str], paths: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not (item_ids or paths):
        return rows
    if not project_id:
        raise InvalidInput("project_id is required when item_ids or paths are given")
    scope = svc.scope(project_id)
    info = svc.receipts.lookup(scope, item_ids)
    for i in item_ids:
        c = info.get(i)
        rows.append(
            {"id": i, "tokens": c.tokens, "location": c.location, "kind": c.kind, "source": "index"}
            if c else {"id": i, "tokens": None, "error": "unknown item id"}
        )
    for p in paths:
        norm = p.replace("\\", "/")
        while norm.startswith("./"):
            norm = norm[2:]
        r = scope.query_one(
            "SELECT token_count AS t, chunk_count AS n FROM sources WHERE project_id = :project_id AND path = :p "
            "AND status = 'indexed'",
            {"p": norm},
        )
        if r is None:
            rows.append({"id": p, "tokens": None, "error": "file is not indexed"})
        else:
            rows.append({"id": p, "tokens": int(r["t"]), "chunks": int(r["n"]), "kind": "file", "source": "index"})
    return rows


def register(server: Any, svc: Services) -> None:
    @gateway_tool(
        server,
        svc,
        "token_estimate",
        "Estimate token counts for raw texts, indexed item ids (chunks/memories) and/or indexed file paths (whole-file "
        "cost, to decide whether to read it). Uses tiktoken when its encoding is available offline, otherwise a "
        "chars-per-token heuristic; the method is always reported. Estimates, not billing.",
    )
    def token_estimate(
        texts: Annotated[list[str] | None, Field(max_length=_MAX_ITEMS, description="Raw strings to count.")] = None,
        item_ids: Annotated[list[str] | None, Field(max_length=_MAX_ITEMS, description="Chunk/memory ids (needs project_id).")] = None,
        paths: Annotated[list[str] | None, Field(max_length=_MAX_ITEMS, description="Indexed file paths: tokens of the whole file.")] = None,
        project_id: Annotated[str | None, Field(description="Required with item_ids/paths.")] = None,
    ) -> TokenEstimateOut:
        if not (texts or item_ids or paths):
            raise InvalidInput("provide texts, item_ids and/or paths")
        items = [{"id": f"text_{i}", "tokens": svc.tokens.count(t), "chars": len(t), "source": "text"} for i, t in enumerate(texts or [])]
        items += _item_tokens(svc, project_id, list(item_ids or []), list(paths or []))
        total = sum(int(i["tokens"] or 0) for i in items)
        return TokenEstimateOut(project_id=project_id, items=items, total_tokens=total, token_method=svc.tokens.label,
                                note=_estimate_note(svc))

    @gateway_tool(
        server,
        svc,
        "token_budget_check",
        "Check whether candidate content fits a token budget BEFORE assembling: pass item_ids and/or texts (optionally "
        "with a budget category) and a budget; returns fits/remaining, utilization per category under a task profile "
        "(including headroom), and suggestions to trim when it does not fit. 'allocated' is a soft target (unused "
        "budget rolls over to other categories); 'max' appears when a hard category maximum is configured. "
        "'fits' requires both overall and hard-category compliance; 'remaining' is overall budget only.",
    )
    def token_budget_check(
        project_id: Annotated[str, Field(min_length=1, max_length=64)],
        token_budget: Annotated[int | None, Field(ge=1, le=2_000_000, description="Total budget; default from config.")] = None,
        item_ids: Annotated[list[str] | None, Field(max_length=_MAX_ITEMS)] = None,
        texts: Annotated[list[TextItem] | None, Field(max_length=_MAX_ITEMS, description="Texts with optional id/category.")] = None,
        profile: Annotated[str, Field(description="Profile whose category allocation and headroom to apply.")] = "general",
    ) -> BudgetCheckOut:
        if not (item_ids or texts):
            raise InvalidInput("provide item_ids and/or texts")
        prof = resolve_profile(profile, svc.settings)
        budget = token_budget or svc.settings.tokens.default_budget
        headroom = int(budget * prof.fraction("headroom"))
        usable = budget - headroom
        scope = svc.scope(project_id)
        rows: list[dict[str, Any]] = []
        info = svc.receipts.lookup(scope, list(item_ids or []))
        for i in item_ids or []:
            c = info.get(i)
            if c is None:
                rows.append({"id": i, "tokens": 0, "category": None, "error": "unknown item id"})
            else:
                rows.append({"id": i, "tokens": c.tokens, "category": _KIND_CATEGORY.get(c.kind, "project_knowledge"), "location": c.location})
        for n, t in enumerate(texts or []):
            cat = t.category if t.category in CONTENT_CATEGORIES else "project_knowledge"
            rows.append({"id": t.id or f"text_{n}", "tokens": svc.tokens.count(t.text), "category": cat})
        total = sum(r["tokens"] for r in rows)
        cats: dict[str, Any] = {}
        for cat in CONTENT_CATEGORIES:
            alloc = int(prof.fraction(cat) * budget)
            used = sum(r["tokens"] for r in rows if r["category"] == cat)
            cats[cat] = {"allocated": alloc, "used": used, "over_by": max(0, used - alloc)}
            if (cap := svc.settings.tokens.category_max.get(cat)) is not None:
                cats[cat].update({"max": cap, "over_max_by": max(0, used - cap)})
        suggestions: list[str] = []
        if total > usable:
            suggestions.append(f"over the usable budget by ~{total - usable} tokens: drop or condense the largest items, or raise the budget")
            for r in sorted(rows, key=lambda r: -r["tokens"])[:3]:
                suggestions.append(f"largest: {r['id']} (~{r['tokens']} tokens)")
        over_cats = [c for c, v in cats.items() if v["over_by"] and c != "headroom"]
        if over_cats and total <= usable:
            suggestions.append(
                "fits overall, but exceeds the profile's per-category allocation for: " + ", ".join(over_cats)
                + "; context_assemble may rebalance or degrade those items"
            )
        over_max = [c for c, v in cats.items() if v.get("over_max_by")]
        if over_max:
            suggestions.append("exceeds the configured hard maximum (tokens.category_max) for: " + ", ".join(over_max)
                               + "; context_assemble leaves out optional items beyond it")
        if any(r.get("error") for r in rows):
            suggestions.append("some item ids are unknown in this project and were counted as 0 tokens")
        return BudgetCheckOut(
            project_id=project_id, token_budget=budget, usable_budget=usable, headroom=headroom, total_tokens=total,
            fits=total <= usable and not over_max, remaining=usable - total, utilization=round(total / usable, 3) if usable else 0.0,
            categories=cats, items=rows, suggestions=suggestions, token_method=svc.tokens.label, note=_estimate_note(svc),
        )

    @gateway_tool(
        server,
        svc,
        "token_usage_report",
        "Usage analytics for a project: retrieval requests/latency/cache hits, assembled packages (size, budget "
        "utilization), sources used, duplicate context avoided, per-tool calls, and ESTIMATED token savings of delivered "
        "packages vs. the indexed content that would otherwise be loaded. Savings are the gateway's own estimates, not "
        "provider billing, and say nothing about provider prompt caching. Model output tokens are unobservable here: "
        "optionally pass client_input_tokens/client_output_tokens to record what your client measured; they are shown "
        "separately as client-reported and unverified.",
    )
    def token_usage_report(
        project_id: Annotated[str, Field(min_length=1, max_length=64)],
        since: Annotated[str | None, Field(description="ISO 8601 start of the window (default: all retained events).")] = None,
        until: Annotated[str | None, Field(description="ISO 8601 end of the window (default: now).")] = None,
        top_sources: Annotated[int, Field(ge=1, le=50, description="How many most-used sources to list.")] = 10,
        client_input_tokens: Annotated[int | None, Field(ge=0, le=1_000_000_000, description="Optional: record input tokens your client measured.")] = None,
        client_output_tokens: Annotated[int | None, Field(ge=0, le=1_000_000_000, description="Optional: record output tokens your client measured.")] = None,
        client_model: Annotated[str | None, Field(max_length=100, description="Model name for the client-reported figures.")] = None,
        client_note: Annotated[str | None, Field(max_length=300)] = None,
    ) -> UsageReportOut:
        t_since, t_until = parse_when(since), parse_when(until)
        if t_since is not None and t_until is not None and t_since > t_until:
            raise InvalidInput("since must not be later than until")
        scope = svc.scope(project_id)
        warnings: list[str] = []
        if client_input_tokens is not None or client_output_tokens is not None:
            if not svc.usage.record_client_usage(
                project_id, input_tokens=client_input_tokens, output_tokens=client_output_tokens,
                model=client_model, note=client_note,
            ):
                warnings.append("analytics are disabled (analytics.enabled=false); the client-reported usage was not stored")
        elif client_model or client_note:
            warnings.append("client_model/client_note are ignored without client_input_tokens or client_output_tokens")
        rep = svc.usage.report(scope, t_since, t_until, top_sources)
        return UsageReportOut(**rep, warnings=warnings)

    @gateway_tool(
        server,
        svc,
        "context_deduplicate",
        "Remove redundancy from a candidate set before sending it. By default only certain copies are dropped (first occurrence "
        "wins): exact copies and, for prose (memories, markdown/rst/text, or texts without a language), copies "
        "differing only in line endings or outer whitespace. Code is compared byte for byte because line positions "
        "and spelling are observable. An operator can enable assembly.experimental_brace_dedup (default false), "
        "an unsafe layout-equivalence experiment; results then carry a warning. Case, indentation and inner whitespace "
        "count as content under the default rule. Similar texts are KEPT and flagged similar_but_different; items already "
        "delivered (previous_context_ids) are listed as already_supplied. Pass raw items and/or indexed item_ids. "
        "Returns tokens saved (estimate).",
    )
    def context_deduplicate(
        project_id: Annotated[str, Field(min_length=1, max_length=64)],
        items: Annotated[list[TextItem] | None, Field(max_length=_MAX_ITEMS, description="Raw texts (id optional).")] = None,
        item_ids: Annotated[list[str] | None, Field(max_length=_MAX_ITEMS, description="Indexed chunk ids and/or memory ids to include in the check.")] = None,
        previous_context_ids: Annotated[list[str] | None, Field(max_length=500, description="package_ids / item ids already delivered.")] = None,
        near_duplicate_threshold: Annotated[float, Field(ge=0.5, le=1.0, description=(
            "Deprecated and ignored: similarity alone never removes an item."))] = 0.88,
    ) -> DedupOut:
        if not (items or item_ids):
            raise InvalidInput("provide items and/or item_ids")
        scope = svc.scope(project_id)
        warnings: list[str] = []
        if svc.settings.assembly.experimental_brace_dedup:
            warnings.append(EXPERIMENTAL_BRACE_DEDUP_WARNING)
        if near_duplicate_threshold != 0.88:
            warnings.append("near_duplicate_threshold is deprecated and ignored: similar texts are flagged, never dropped")
        entries: list[tuple[str, str, str, str | None, str | None]] = []  # id, text, hash, language, memory state
        for n, it in enumerate(items or []):
            entries.append((it.id or f"text_{n}", it.text, sha256_text(it.text), (it.language or "").lower() or None, None))
        if item_ids:
            wanted = list(dict.fromkeys(item_ids))
            loaded = {c.item_id: c for c in svc.load_items(scope, wanted)}
            for i in wanted:
                c = loaded.get(i)
                if c is None:
                    warnings.append(f"item id {i!r} not found in this project; skipped")
                else:
                    entries.append((i, c.content, c.content_hash, c.language, c.extra.get("state_hash")))
        previous = svc.receipts.resolve_previous(scope, list(previous_context_ids or []))
        warnings.extend(previous.warnings)
        warnings.extend(change_notices(svc.receipts.memory_changes(scope, previous), set()))
        idx = DupIndex(experimental_brace_dedup=svc.settings.assembly.experimental_brace_dedup)
        unique: list[dict[str, Any]] = []
        dups: list[dict[str, Any]] = []
        similar: list[dict[str, Any]] = []
        supplied: list[dict[str, Any]] = []
        before = after = 0
        for ident, text, h, language, state_hash in entries:
            tok = svc.tokens.count(text)
            before += tok
            prev = previous.items.get(ident)
            state_known = not ident.startswith("mem_") or state_hash is not None
            if prev is not None and state_known and prev.same_content(h, state_hash) and prev.rank >= RANK["full"]:
                supplied.append({"id": ident, "tokens": tok, "delivered_in": prev.package_id})
                continue
            verdict = idx.check(ident, text, h, language)
            if verdict is not None and verdict.drop:
                dups.append({"id": ident, "kind": verdict.kind, "duplicate_of": verdict.of, "similarity": verdict.similarity, "tokens": tok})
                continue
            row: dict[str, Any] = {"id": ident, "tokens": tok}
            if verdict is not None:
                row |= {"similar_to": verdict.of, "similarity": verdict.similarity, "differs_in": verdict.differs_in}
                similar.append({**row, "kept": True,
                                "note": "similar text is not provably equivalent; both kept on purpose"})
            idx.add(ident, text, h, language)
            unique.append(row)
            after += tok
        return DedupOut(
            project_id=project_id, unique=unique, duplicates=dups, similar_but_different=similar, already_supplied=supplied,
            tokens_before=before, tokens_after=after, tokens_saved=before - after, token_method=svc.tokens.label, warnings=warnings,
        )

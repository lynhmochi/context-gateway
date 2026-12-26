"""Progressive disclosure: render retrieval candidates at increasing levels of detail.

stage 1 `index`   : pointers only (id, location, score, reason, token cost) - cheapest
stage 2 `summary` : + extractive summary (first doc/comment line, signatures, headings); NOT an LLM summary
stage 3 `chunk`   : + chunk text, wrapped as untrusted data, capped by a response token budget
stage 4 `full`    : whole source file - only via context_retrieve(full_source=true)
"""

from __future__ import annotations

import re
from typing import Any

from ..security.untrusted import detect_injection, wrap_untrusted
from ..tokens.counter import TokenCounter
from ..util import iso
from .types import Candidate

_SIG = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:public\s+|private\s+|protected\s+|static\s+|abstract\s+|final\s+)*"
    r"(?:def|class|function|func|fn|interface|struct|enum|trait|impl|type|record|module|namespace|pub\s+fn|pub\s+struct)\b"
)
_HEADING = re.compile(r"^\s{0,3}#{1,4}\s+\S")
_COMMENT = re.compile(r'^\s*(?:#|//|/\*+|\*|"""|\'\'\')\s*(.*)')
_MAX_SUMMARY_CHARS = 420


def summarize(content: str, kind: str, symbols: str = "") -> str:
    """Deterministic extractive summary. Cheap, offline, and honest: it selects lines, it does not paraphrase."""
    lines = [ln.rstrip() for ln in content.splitlines() if ln.strip()]
    if not lines:
        return ""
    if kind == "memory":
        text = " ".join(ln.strip() for ln in lines[:4])
        return text if len(text) <= _MAX_SUMMARY_CHARS else text[: _MAX_SUMMARY_CHARS - 1] + "…"
    picked: list[str] = []
    if kind == "doc":
        picked = [ln.strip() for ln in lines if _HEADING.match(ln)][:4]
        para = next((ln.strip() for ln in lines if not _HEADING.match(ln) and not ln.lstrip().startswith(("-", "*", "|", "```"))), "")
        if para:
            picked.append(para[:160])
    else:
        doc = next((m.group(1).strip(' "\'*/') for ln in lines[:12] if (m := _COMMENT.match(ln)) and m.group(1).strip(' "\'*/')), "")
        if doc:
            picked.append(doc[:140])
        sigs = [ln.strip()[:110] for ln in lines if _SIG.match(ln)][:5]
        picked.extend(sigs)
        if not sigs and not doc:
            picked = [ln.strip()[:110] for ln in lines[:3]]
    text = " | ".join(picked)
    if len(text) > _MAX_SUMMARY_CHARS:
        text = text[: _MAX_SUMMARY_CHARS - 1] + "…"
    return text


def base_item(c: Candidate) -> dict[str, Any]:
    d: dict[str, Any] = {
        "item_id": c.item_id,
        "source_id": c.source_id,
        "kind": c.kind,
        "location": c.location,
        "relevance_score": round(c.score, 3),
        "retrieval_reason": "; ".join(c.reasons),
        "last_modified": iso(c.last_modified),
        "content_hash": c.content_hash,
    }
    if c.symbols:
        d["symbols"] = c.symbols.split()[:8]
    if c.title:
        d["title"] = c.title
    d.update({k: v for k, v in c.extra.items() if not k.startswith("_")})
    return d


def _index_cost(item: dict[str, Any], tokens: TokenCounter) -> int:
    return tokens.count(item["location"] + item["retrieval_reason"]) + 12


_MIN_CHUNK_TOKENS = 40  # below this a truncated chunk is less useful than a pointer


def _fit_chunk(c: Candidate, tokens: TokenCounter, wrap: bool, room: int) -> tuple[str, int, bool] | None:
    """The chunk as returned (wrapped when configured) costing at most `room` by this counter, or None."""
    def shape(text: str) -> str:
        if not wrap:
            return text
        return wrap_untrusted(text, item_id=c.item_id, source=c.location, kind=c.kind,
                              suspicious=bool(detect_injection(c.content)))

    text = shape(c.content)
    cost = tokens.count(text)
    if cost <= room:
        return text, cost, False
    limit = room - tokens.count(shape(""))
    while limit >= _MIN_CHUNK_TOKENS:
        cut, _ = tokens.truncate(c.content, limit)
        text = shape(cut)
        cost = tokens.count(text)
        if cost <= room:
            return text, cost, True
        limit -= cost - room  # tokenizer boundary effects: shrink by the measured excess and re-check
    return None


def render(
    cands: list[Candidate],
    stage: str,
    tokens: TokenCounter,
    *,
    wrap: bool,
    max_response_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Returns (items, meta). meta reports budget use and anything omitted/truncated - nothing is dropped silently.

    Stage 'chunk' keeps everything the counter reports within max_response_tokens: in rank order each result is a
    chunk (wrapper included, truncated if needed), else a pointer at its index-stage cost; once even a pointer no
    longer fits, the remaining lower-ranked results are counted in meta['unlisted'] instead of being listed."""
    out: list[dict[str, Any]] = []
    used = 0
    omitted: list[str] = []
    truncated: list[str] = []
    unlisted = 0
    for c in cands:
        item = base_item(c)
        if stage == "index":
            item["representation"] = "index"
            item["token_estimate"] = _index_cost(item, tokens)
            item["full_chunk_tokens"] = c.token_count
            cost = item["token_estimate"]
        elif stage == "summary":
            summary = summarize(c.content, c.kind, c.symbols)
            if wrap:  # an extract of retrieved content is retrieved content
                summary = wrap_untrusted(summary, item_id=c.item_id, source=c.location, kind=c.kind,
                                         suspicious=bool(detect_injection(c.content)))
            item["representation"] = "summary"
            item["summary"] = summary
            item["summary_method"] = "extractive"
            item["token_estimate"] = tokens.count(summary) + 20
            item["full_chunk_tokens"] = c.token_count
            cost = item["token_estimate"]
        else:
            remaining = max_response_tokens - used
            fitted = None if unlisted else _fit_chunk(c, tokens, wrap, remaining)
            item["full_chunk_tokens"] = c.token_count
            if fitted is None:
                cost = _index_cost(item, tokens)
                if unlisted or cost > remaining:
                    unlisted += 1
                    continue
                # budget nearly exhausted: degrade to a pointer so the caller can still fetch it explicitly
                item["representation"] = "index"
                item["token_estimate"] = cost
                item["omitted"] = ("response token budget reached; request this item_id via context_retrieve "
                                   "(memories: memory_get, or memory_search with stage='chunk')")
                omitted.append(c.item_id)
            else:
                text, cost, cut = fitted
                item["representation"] = "chunk"
                item["content"] = text
                item["token_estimate"] = cost
                if cut:
                    item["truncated"] = True
                    truncated.append(c.item_id)
        used += cost
        out.append(item)
    meta = {
        "stage": stage,
        "tokens_returned": used,
        "max_response_tokens": max_response_tokens if stage == "chunk" else None,
        "omitted_item_ids": omitted,
        "truncated_item_ids": truncated,
        "unlisted": unlisted,
        "token_method": tokens.label,
    }
    return out, meta

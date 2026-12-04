"""Text rendering of a context package. The package is what a fresh subagent receives, so it is compact,
self-contained, and keeps retrieved content inside <untrusted-data> blocks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..retrieval.stages import summarize
from ..retrieval.types import Candidate
from ..security.untrusted import PREAMBLE, detect_injection, wrap_untrusted
from ..util import iso

SECTION_TITLES = {
    "task_instructions": "WORKING CONTEXT",
    "constraints": "DECISIONS & CONSTRAINTS (project memory)",
    "project_knowledge": "PROJECT KNOWLEDGE",
    "code": "RELEVANT CODE",
    "historical": "HISTORICAL FINDINGS",
}
SECTION_ORDER = ("task_instructions", "constraints", "project_knowledge", "code", "historical")
_NL = re.compile(r"\s+")


def one_line(text: str, limit: int = 140) -> str:
    t = _NL.sub(" ", text).strip()
    return t if len(t) <= limit else t[: limit - 1] + "…"


def _flags(status: str, c: Candidate) -> str:
    out = ""
    if status == "updated":
        out += " · UPDATED since last delivery"
    elif status == "upgraded":
        out += " · fuller version of earlier delivery"
    if c.extra.get("generated"):
        out += " · GENERATED (not original source)"
    if c.extra.get("epistemic_status"):
        out += f" · {c.extra['epistemic_status']}"
    if c.extra.get("stale"):
        out += " · STALE (verify before relying on it)"
    if c.extra.get("status") in ("archived", "superseded"):
        out += f" · {str(c.extra['status']).upper()}"
    return out


def render_item(c: Candidate, rep: str, *, status: str, adj: float, wrap: bool) -> str:
    loc = one_line(c.location, 120)
    head = f"{loc} [{c.kind}] id {c.item_id} · relevance {adj:.2f}{_flags(status, c)}"
    if rep == "reference":
        why = one_line("; ".join(c.reasons), 80)
        return f"- {loc} [{c.kind}] id {c.item_id} (~{c.token_count} tokens) — {why}"
    if rep == "condensed":
        body = summarize(c.content, c.kind, c.symbols) or one_line(c.content, 200)
        label = "extractive summary"
        head += " · condensed"
    else:
        body, label = c.content, c.kind
    if wrap and not c.extra.get("prewrapped"):
        body = wrap_untrusted(
            body, item_id=c.item_id, source=loc, kind=label, suspicious=bool(detect_injection(c.content))
        )
    return f"### {head}\n{body}"


@dataclass
class RenderedItem:
    category: str
    rep: str
    text: str


def render_package(
    *,
    package_id: str,
    project_id: str,
    profile: str,
    role: str | None,
    task: str,
    required_constraints: list[str],
    items: list[RenderedItem],
    omitted_lines: list[str],
    created_at: float,
    token_label: str,
    wrap: bool,
    notices: list[str] | None = None,
) -> str:
    meta = f"project: {project_id} · profile: {profile}"
    if role:
        meta += f" · role: {one_line(role, 60)}"
    meta += f" · assembled {iso(created_at)}"
    parts = [f"# CONTEXT PACKAGE {package_id}", meta]
    if wrap:
        parts.append(PREAMBLE)
    parts.append(f"## TASK OBJECTIVE\n{task.strip()}")
    if notices:
        parts.append("## CHANGES TO EARLIER DELIVERIES\n" + "\n".join(f"- {n}" for n in notices))
    if required_constraints:
        bullets = "\n".join(f"- {c.strip()}" for c in required_constraints)
        parts.append(f"## REQUIRED CONSTRAINTS (from the coordinator; authoritative, never truncated)\n{bullets}")
    for cat in SECTION_ORDER:
        full = [i.text for i in items if i.category == cat and i.rep != "reference"]
        if full:
            parts.append(f"## {SECTION_TITLES[cat]}\n" + "\n\n".join(full))
    refs = [i.text for i in items if i.rep == "reference"]
    if refs:
        parts.append("## REFERENCES (not included; fetch with context_retrieve if needed)\n" + "\n".join(refs))
    if omitted_lines:
        parts.append("## NOT INCLUDED\n" + "\n".join(f"- {line}" for line in omitted_lines))
    parts.append(f"[{package_id} · sizes are {token_label}]")
    return "\n\n".join(parts) + "\n"


def short_token_label(label: str) -> str:
    return "ESTIMATES (" + ("tiktoken" if "tiktoken" in label else "chars/token heuristic") + ")"

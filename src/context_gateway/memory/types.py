"""Memory vocabulary: levels, kinds, epistemic statuses, relations, and the scoring helpers shared by search and assembly."""

from __future__ import annotations

from typing import Any

from ..config import MemorySettings
from ..util import clamp, now

LEVELS: dict[int, str] = {
    0: "working",  # volatile working context for the current task
    1: "project",  # durable project knowledge: decisions, architecture, conventions
    2: "historical",  # task history, past outcomes, lessons
    3: "raw",  # raw artifacts: logs, transcripts, research notes (large, low default weight)
}

KINDS = frozenset(
    """decision constraint architecture convention interface dependency state objective task research bug lesson
    finding fact note artifact hypothesis""".split()
)
EPISTEMIC = ("verified", "user_provided", "inferred", "hypothesis")
STATUSES = ("active", "archived", "superseded")
RELATIONS = ("supports", "contradicts", "supersedes", "derived_from", "related_to", "resolves", "depends_on", "implements")

_EPISTEMIC_FACTOR = {"verified": 1.0, "user_provided": 1.0, "inferred": 0.9, "hypothesis": 0.75}
DEFAULT_CONFIDENCE = {"verified": 0.95, "user_provided": 0.9, "inferred": 0.7, "hypothesis": 0.4}
DEFAULT_IMPORTANCE = {
    "decision": 0.8, "constraint": 0.8, "architecture": 0.8, "interface": 0.6, "convention": 0.6, "dependency": 0.6,
    "objective": 0.6, "bug": 0.5, "lesson": 0.5,
}


def age_days(updated_at: float, verified_at: float | None) -> float:
    return max(0.0, now() - max(updated_at or 0.0, verified_at or 0.0)) / 86400


def is_stale(level: int, updated_at: float, verified_at: float | None, cfg: MemorySettings) -> bool:
    limit = cfg.stale_after_days.get(level)
    return bool(limit) and age_days(updated_at, verified_at) > limit


def quality_factor(
    *, level: int, epistemic: str, confidence: float, importance: float, updated_at: float,
    verified_at: float | None, status: str, cfg: MemorySettings,
) -> float:
    """Multiplier (0..1.1) applied to a memory's relevance score: how much to trust/prioritise it, not how well it matches."""
    half = max(cfg.half_life_days.get(level, 120.0), 0.1)
    fresh = 0.7 + 0.3 * 0.5 ** (age_days(updated_at, verified_at) / half)
    q = _EPISTEMIC_FACTOR.get(epistemic, 0.9) * (0.8 + 0.2 * confidence) * (0.9 + 0.2 * importance) * fresh
    if status != "active":
        q *= 0.5
    return clamp(q, 0.0, 1.1)


def row_view(r: Any, cfg: MemorySettings, *, content: bool = True) -> dict[str, Any]:
    """Public dict form of a `memories` row."""
    from ..util import iso, jloads

    out: dict[str, Any] = {
        "memory_id": r["ref"],
        "level": int(r["level"]),
        "level_name": LEVELS.get(int(r["level"]), "?"),
        "kind": r["kind"],
        "title": r["title"],
        "tags": jloads(r["tags_json"], []),
        "metadata": jloads(r["metadata_json"], {}),
        "epistemic_status": r["epistemic_status"],
        "confidence": round(float(r["confidence"]), 3),
        "importance": round(float(r["importance"]), 3),
        "protected": bool(r["protected"]),
        "status": r["status"],
        "version": int(r["version"]),
        "source_type": r["source_type"],
        "source_uri": r["source_uri"],
        "source_id": r["source_id"],
        "author": r["author"],
        "token_count": int(r["token_count"]),
        "content_hash": r["content_hash"][:16],
        "created_at": iso(r["created_at"]),
        "updated_at": iso(r["updated_at"]),
        "last_verified_at": iso(r["last_verified_at"]),
        "archived_at": iso(r["archived_at"]),
        "stale": is_stale(int(r["level"]), float(r["updated_at"]), r["last_verified_at"], cfg),
    }
    if r["secret_count"]:
        out["secrets_redacted_or_present"] = int(r["secret_count"])
    if content:
        out["content"] = r["content"]
    else:
        text = " ".join(r["content"].split())
        out["preview"] = text if len(text) <= 160 else text[:159] + "…"
    return out

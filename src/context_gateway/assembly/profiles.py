"""Assembly profiles: per-task-type budget allocation and retrieval weighting. All values are configurable
(`assembly.profiles` in the config file); the built-ins are starting points, not tuned constants."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..config import Settings
from ..errors import ConfigError, InvalidInput

CATEGORIES = ("task_instructions", "project_knowledge", "code", "historical", "constraints", "headroom")
CONTENT_CATEGORIES = tuple(c for c in CATEGORIES if c != "headroom")
_WEIGHT_KEYS = ("weight_lexical", "weight_semantic", "weight_recency", "weight_metadata")
_KINDS = ("code", "config", "doc", "memory")


@dataclass(frozen=True)
class Profile:
    name: str
    description: str
    allocation: dict[str, float]  # fraction of the total budget per category (sums to 1.0)
    kind_boost: dict[str, float] = field(default_factory=dict)  # multiplies the relevance score by source kind
    weights: dict[str, float] = field(default_factory=dict)  # overrides retrieval.weight_* for this profile
    test_boost: float = 1.0  # multiplier for test files
    include_repo_map: bool = False

    def fraction(self, category: str) -> float:
        return self.allocation.get(category, 0.0)


# allocation entries override only the named categories of tokens.allocation
_BUILTIN: dict[str, dict[str, Any]] = {
    "general": {"description": "Balanced default."},
    "coding": {
        "description": "Implementing or changing code: favours source files and the conventions around them.",
        "allocation": {"project_knowledge": 0.13, "code": 0.50, "historical": 0.05, "task_instructions": 0.12},
        "kind_boost": {"code": 1.15, "doc": 0.9},
        "weights": {"weight_lexical": 0.60, "weight_semantic": 0.25},
        "test_boost": 0.9,
    },
    "debugging": {
        "description": "Finding a fault: code, recent changes and earlier resolved bugs.",
        "allocation": {"project_knowledge": 0.10, "code": 0.42, "historical": 0.18, "task_instructions": 0.10},
        "kind_boost": {"code": 1.1},
        "weights": {"weight_lexical": 0.50, "weight_semantic": 0.20, "weight_recency": 0.25, "weight_metadata": 0.05},
    },
    "architecture": {
        "description": "Design and trade-off work: documents, decisions and a repository map over raw code.",
        "allocation": {"project_knowledge": 0.32, "code": 0.18, "historical": 0.12, "constraints": 0.18, "task_instructions": 0.10},
        "kind_boost": {"doc": 1.2, "memory": 1.15, "code": 0.85},
        "weights": {"weight_lexical": 0.45, "weight_semantic": 0.40, "weight_recency": 0.10, "weight_metadata": 0.05},
        "include_repo_map": True,
    },
    "testing": {
        "description": "Writing or fixing tests: code under test plus existing tests.",
        "allocation": {"project_knowledge": 0.10, "code": 0.50, "historical": 0.08, "task_instructions": 0.12},
        "kind_boost": {"code": 1.1, "doc": 0.85},
        "test_boost": 1.4,
    },
    "documentation": {
        "description": "Writing documentation: existing docs first, then the code being described.",
        "allocation": {"project_knowledge": 0.35, "code": 0.25, "historical": 0.10, "task_instructions": 0.10},
        "kind_boost": {"doc": 1.25},
        "weights": {"weight_semantic": 0.35, "weight_lexical": 0.50},
        "test_boost": 0.7,
    },
    "research": {
        "description": "Investigation: knowledge, past findings and semantic recall over code detail.",
        "allocation": {"project_knowledge": 0.30, "code": 0.15, "historical": 0.22, "constraints": 0.08, "task_instructions": 0.15},
        "kind_boost": {"doc": 1.15, "memory": 1.1, "code": 0.9},
        "weights": {"weight_lexical": 0.40, "weight_semantic": 0.45, "weight_recency": 0.10, "weight_metadata": 0.05},
        "include_repo_map": True,
    },
}


def profile_names(settings: Settings) -> list[str]:
    return sorted({*_BUILTIN, *(n.lower() for n in settings.assembly.profiles)})


def _normalized(raw: dict[str, float], where: str) -> dict[str, float]:
    for k, v in raw.items():
        if k not in CATEGORIES:
            raise ConfigError(f"{where}: unknown allocation category {k!r}", hint=f"valid: {', '.join(CATEGORIES)}")
        if not isinstance(v, (int, float)) or v < 0:
            raise ConfigError(f"{where}: allocation for {k!r} must be a non-negative number")
    full = {c: float(raw.get(c, 0.0)) for c in CATEGORIES}
    total = sum(full.values())
    if total <= 0:
        raise ConfigError(f"{where}: allocation sums to zero")
    full = {c: v / total for c, v in full.items()}  # normalise so fractions always sum to 1
    if full["headroom"] >= 0.9:
        raise ConfigError(f"{where}: headroom leaves no room for content")
    return full


def _check_map(raw: Any, allowed: tuple[str, ...], where: str) -> dict[str, float]:
    if not isinstance(raw, dict):
        raise ConfigError(f"{where} must be a mapping")
    for k, v in raw.items():
        if k not in allowed:
            raise ConfigError(f"{where}: unknown key {k!r}", hint=f"valid: {', '.join(allowed)}")
        if not isinstance(v, (int, float)) or v < 0:
            raise ConfigError(f"{where}: {k!r} must be a non-negative number")
    return {k: float(v) for k, v in raw.items()}


def resolve_profile(name: str | None, settings: Settings) -> Profile:
    key = (name or "general").strip().lower()
    user = {n.lower(): v for n, v in settings.assembly.profiles.items()}
    if key not in _BUILTIN and key not in user:
        raise InvalidInput(f"unknown profile {name!r}", hint=f"valid profiles: {', '.join(profile_names(settings))}")
    spec: dict[str, Any] = {**_BUILTIN.get(key, _BUILTIN["general"])}
    override = user.get(key, {})
    base_alloc = {**settings.tokens.allocation, **spec.get("allocation", {})}
    # tokens.allocation is the "general" baseline; a profile overrides only the categories it names
    alloc = {**base_alloc, **(_check_map(override["allocation"], CATEGORIES, f"profile {key}.allocation") if "allocation" in override else {})}
    kind_boost = {**spec.get("kind_boost", {})}
    if "kind_boost" in override:
        kind_boost.update(_check_map(override["kind_boost"], _KINDS, f"profile {key}.kind_boost"))
    weights = {**spec.get("weights", {})}
    if "weights" in override:
        weights.update(_check_map(override["weights"], _WEIGHT_KEYS, f"profile {key}.weights"))
    return Profile(
        name=key,
        description=str(override.get("description", spec.get("description", "custom profile"))),
        allocation=_normalized(alloc, f"profile {key}"),
        kind_boost=kind_boost,
        weights=weights,
        test_boost=float(override.get("test_boost", spec.get("test_boost", 1.0))),
        include_repo_map=bool(override.get("include_repo_map", spec.get("include_repo_map", False))),
    )

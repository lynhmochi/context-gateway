"""Shared helpers for tool modules."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any

from pydantic import Field

from ..code.git import changed_files
from ..errors import InvalidInput
from ..retrieval.types import Filters
from ..security.untrusted import detect_injection, wrap_untrusted
from ..services import Services

PID = Annotated[str, Field(description="Project id returned by context_assemble(root_path=...) or project registration.", min_length=1, max_length=64)]


def wrap_memory(svc: Services, m: dict[str, Any]) -> dict[str, Any]:
    """Memory text (full content or the archive preview) is untrusted data when it reaches a model: label it and flag
    injection-looking content. Titles, tags and metadata stay verbatim structured fields."""
    if not svc.settings.security.wrap_untrusted:
        return m
    source = f"memory/L{m['level']} {m['kind']}: {m['title']}"
    for key in ("content", "preview"):
        if isinstance(m.get(key), str):
            m[key] = wrap_untrusted(m[key], item_id=m["memory_id"], source=source, kind="memory",
                                    suspicious=bool(detect_injection(m[key])))
            m["content_wrapped"] = True
    return m


def wrap_task(svc: Services, t: dict[str, Any]) -> dict[str, Any]:
    """Task summary/outcome are agent-written prose: wrapped like memory text. The title stays a verbatim label."""
    if not svc.settings.security.wrap_untrusted:
        return t
    for key in ("summary", "outcome"):
        if isinstance(t.get(key), str) and t[key]:
            t[key] = wrap_untrusted(t[key], item_id=t["task_id"], source=f"task {key}: {t['title']}", kind="task",
                                    suspicious=bool(detect_injection(t[key])))
            t["text_wrapped"] = True
    return t


def parse_when(text: str | None) -> float | None:
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.strip().replace("Z", "+00:00")).timestamp()
    except ValueError as exc:
        raise InvalidInput(f"invalid timestamp {text!r}; use ISO 8601, e.g. 2025-01-31 or 2025-01-31T12:00:00Z") from exc


def build_filters(
    svc: Services,
    project_id: str,
    *,
    path_prefix: str | None = None,
    languages: list[str] | None = None,
    kinds: list[str] | None = None,
    changed_only: bool = False,
    git_base: str | None = None,
    modified_after: str | None = None,
    **memory_filters: Any,
) -> tuple[Filters, list[str]]:
    warnings: list[str] = []
    f = Filters(
        path_prefix=path_prefix,
        languages=[x.lower() for x in languages] if languages else None,
        kinds=set(kinds) if kinds else None,
        modified_after=parse_when(modified_after),
        **memory_filters,
    )
    if changed_only or git_base:
        paths, reason = changed_files(svc.projects.root_of(project_id), git_base)
        if paths is None:
            warnings.append(f"changed_only ignored: {reason}")
        else:
            f.changed_paths = paths
            if not paths:
                warnings.append("changed_only: no changed files detected, so no code results can match")
    return f, warnings

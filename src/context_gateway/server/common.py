"""Shared helpers for tool modules."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any

from pydantic import Field

from ..code.git import changed_files
from ..errors import InvalidInput
from ..retrieval.types import Filters
from ..services import Services

PID = Annotated[str, Field(description="Project id returned by project_register.", min_length=1, max_length=64)]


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

"""Project tools: register / state / decisions / task history."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import Field

from ..indexing.indexer import IndexReport
from ..services import Services
from .runtime import gateway_tool

PID = Annotated[str, Field(description="Project id returned by project_register.", min_length=1, max_length=64)]


def report_summary(r: IndexReport) -> dict[str, Any]:
    return {
        "status": r.status,
        "mode": r.mode,
        "files_seen": r.files_seen,
        "new": r.indexed,
        "updated": r.updated,
        "unchanged": r.unchanged,
        "skipped": r.skipped,
        "removed": r.removed,
        "chunks_written": r.chunks_written,
        "symbols_written": r.symbols_written,
        "tokens_indexed_estimate": r.tokens_indexed,
        "duration_s": r.duration_s,
        "error_count": len(r.errors),
        "errors": r.errors[:5],
        "truncated": r.truncated,
        "skipped_reasons": r.skipped_reasons,
        "warnings": r.warnings,
        "recovered_interrupted_runs": r.recovered_runs,
    }


def register(server: Any, svc: Services) -> None:
    @gateway_tool(
        server,
        svc,
        "project_register",
        "Register a workspace directory as a project (idempotent) and optionally index it. Returns the project_id "
        "that every other tool requires. Call once per repository before any retrieval.",
    )
    def project_register(
        root_path: Annotated[str, Field(description="Absolute path of the repository/workspace root.")],
        project_id: Annotated[str | None, Field(description="Stable id; defaults to a slug of the folder name.")] = None,
        name: str | None = None,
        description: str | None = None,
        index: Annotated[bool, Field(description="Index the repository now (incremental, safe to repeat).")] = True,
    ) -> dict[str, Any]:
        info, created = svc.projects.register(root_path, project_id=project_id, name=name, description=description)
        out: dict[str, Any] = {**info, "created": created, "isolation": "all data is scoped to this project_id"}
        if index:
            out["index"] = report_summary(svc.index(info["project_id"]))
        return out

    @gateway_tool(
        server,
        svc,
        "project_get_state",
        "Get the current project state: freeform state document + version, index status, decision and memory "
        "counts, and recent tasks. Cheap orientation call for a coordinator starting or resuming work.",
    )
    def project_get_state(project_id: PID) -> dict[str, Any]:
        info = svc.projects.get(project_id)
        out: dict[str, Any] = {**info, **svc.projects.get_state(project_id), "index": svc.index_status(project_id)}
        out["token_counting"] = svc.tokens.describe()
        return out

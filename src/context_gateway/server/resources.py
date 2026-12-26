"""MCP resources: stable, read-only project information a client can read instead of calling tools repeatedly.

Resources never carry file or memory *bodies* (no chunk text, no memory content/preview/metadata). They do include
titles, the freeform project state and recent tasks, which are agent- or user-written text: task summaries/outcomes
are wrapped as untrusted data like memory text; titles and the state document are verbatim data.
Use context_retrieve / memory_get (which wrap content as untrusted data) for bodies.
"""

from __future__ import annotations

from typing import Any

from ..code.git import changed_files
from ..services import Services
from .common import wrap_task
from .runtime import gateway_resource

URI_PROJECTS = "context-gateway://projects"
URI_STATE = "context-gateway://project/{project_id}/state"
URI_DECISIONS = "context-gateway://project/{project_id}/decisions"
URI_REPO_MAP = "context-gateway://project/{project_id}/repository-map"


def register(server: Any, svc: Services) -> None:
    @gateway_resource(server, svc, URI_PROJECTS, "projects", "Registered projects (ids, names, roots). Start here to find a project_id.")
    def projects() -> dict[str, Any]:
        return {"projects": svc.projects.list()}

    @gateway_resource(
        server, svc, URI_STATE, "project-state",
        "Project state document, index status, memory counts and recent tasks (same data as project_get_state; task "
        "summaries/outcomes wrapped as untrusted data).",
    )
    def project_state(project_id: str) -> dict[str, Any]:
        out: dict[str, Any] = {**svc.projects.get(project_id), **svc.projects.get_state(project_id), "index": svc.index_status(project_id)}
        scope = svc.scope(project_id)
        out["memory"] = svc.memory.counts(scope)
        out["recent_tasks"] = [wrap_task(svc, t) for t in svc.memory.recent_tasks(scope, 5)]
        return out

    @gateway_resource(
        server, svc, URI_DECISIONS, "project-decisions",
        "Active decisions (id, title, status, tags, updated). Content is NOT included: fetch one with memory_get, or memory_search with stage='chunk'.",
    )
    def project_decisions(project_id: str) -> dict[str, Any]:
        listing = svc.memory.list(svc.scope(project_id), kinds=["decision"], status="active", limit=100)
        listing["memories"] = [{k: v for k, v in m.items() if k not in ("preview", "metadata")} for m in listing["memories"]]
        return {"project_id": project_id, **listing}

    @gateway_resource(
        server, svc, URI_REPO_MAP, "repository-map",
        "Token-budgeted (about 2000 tokens) map of the most important files and their symbols; git-changed files first.",
    )
    def repository_map(project_id: str) -> dict[str, Any]:
        changed = None
        if svc.settings.indexing.git_diff:
            changed, _ = changed_files(svc.projects.root_of(project_id))
        return {"project_id": project_id, **svc.intel.repository_map(svc.scope(project_id), max_tokens=2000, changed_paths=changed)}

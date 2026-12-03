from __future__ import annotations

import json
from pathlib import Path

import pytest
from mcp import Client

from context_gateway.server.app import build_server
from context_gateway.services import Services


@pytest.fixture
def server(svc: Services):
    return build_server(svc)


# SPEC section 4 enumerates 26 tools (the task brief said 28; the SPEC is authoritative).
SPEC_TOOLS = frozenset("""
project_register project_get_state project_update_state project_record_decision project_task_history
memory_search memory_get memory_create memory_update memory_archive memory_link memory_conflicts
context_search context_retrieve context_assemble context_diff context_explain context_deduplicate
code_search code_symbol_lookup code_find_references code_related_files code_repository_map
token_estimate token_budget_check token_usage_report
""".split())


async def test_all_spec_tools_are_registered(server):
    async with Client(server) as c:
        listed = (await c.list_tools()).tools
    assert len(SPEC_TOOLS) == 26
    assert {t.name for t in listed} == SPEC_TOOLS and len(listed) == 26
    assert all(t.description and t.input_schema for t in listed)


async def call(c: Client, name: str, args: dict) -> dict:
    r = await c.call_tool(name, args)
    assert not r.is_error, r.content
    return r.structured_content


async def test_register_and_state_over_mcp(server, repo: Path):
    async with Client(server) as c:
        listed = {t.name for t in (await c.list_tools()).tools}
        assert {"project_register", "project_get_state"} <= listed
        reg = await call(c, "project_register", {"root_path": str(repo), "project_id": "demo"})
        assert reg["created"] and reg["index"]["new"] >= 7 and reg["index"]["error_count"] == 0
        again = await call(c, "project_register", {"root_path": str(repo), "project_id": "demo"})
        assert again["created"] is False and again["index"]["new"] == 0
        state = await call(c, "project_get_state", {"project_id": "demo"})
        assert state["index"]["files_by_status"]["indexed"] >= 7
        assert state["token_counting"]["label"].startswith("ESTIMATE")


async def test_stable_project_info_is_exposed_as_resources(server, repo: Path):
    async with Client(server) as c:
        await call(c, "project_register", {"root_path": str(repo), "project_id": "demo"})
        await call(c, "project_record_decision", {"project_id": "demo", "title": "Use SQLite", "decision": "Persist everything in SQLite."})
        static = {str(r.uri) for r in (await c.list_resources()).resources}
        templates = {t.uri_template for t in (await c.list_resource_templates()).resource_templates}
        assert static == {"context-gateway://projects"}
        assert len(templates) == 3 and all(t.startswith("context-gateway://project/{project_id}/") for t in templates)
        projects = json.loads((await c.read_resource("context-gateway://projects")).contents[0].text)
        assert [p["project_id"] for p in projects["projects"]] == ["demo"]
        state = json.loads((await c.read_resource("context-gateway://project/demo/state")).contents[0].text)
        assert state["memory"]["active_decisions"] == 1 and state["index"]["files_by_status"]["indexed"] >= 7
        decisions = json.loads((await c.read_resource("context-gateway://project/demo/decisions")).contents[0].text)
        assert decisions["total"] == 1 and "Persist everything" not in json.dumps(decisions)  # metadata only, no content
        rmap = json.loads((await c.read_resource("context-gateway://project/demo/repository-map")).contents[0].text)
        assert rmap["project_id"] == "demo"
        with pytest.raises(Exception, match="PROJECT_NOT_FOUND"):
            await c.read_resource("context-gateway://project/missing/state")


async def test_errors_are_clean_tool_errors(server, repo: Path):
    async with Client(server) as c:
        r = await c.call_tool("project_get_state", {"project_id": "missing"})
        assert r.is_error and "PROJECT_NOT_FOUND" in r.content[0].text and "Traceback" not in r.content[0].text
        r = await c.call_tool("project_register", {"root_path": str(repo / "nope")})
        assert r.is_error and "INVALID_INPUT" in r.content[0].text
        r = await c.call_tool("project_get_state", {})  # schema validation
        assert r.is_error

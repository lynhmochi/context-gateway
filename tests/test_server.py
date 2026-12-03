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


async def test_errors_are_clean_tool_errors(server, repo: Path):
    async with Client(server) as c:
        r = await c.call_tool("project_get_state", {"project_id": "missing"})
        assert r.is_error and "PROJECT_NOT_FOUND" in r.content[0].text and "Traceback" not in r.content[0].text
        r = await c.call_tool("project_register", {"root_path": str(repo / "nope")})
        assert r.is_error and "INVALID_INPUT" in r.content[0].text
        r = await c.call_tool("project_get_state", {})  # schema validation
        assert r.is_error

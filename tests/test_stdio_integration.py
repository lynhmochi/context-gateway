"""End-to-end: the real server in a child process, spoken to over stdio with the MCP SDK client."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters, stdio_client

from .conftest import make_repo
from .test_server import CORE, SPEC_TOOLS

pytestmark = pytest.mark.slow


def params(workspace: Path, *serve_args: str) -> StdioServerParameters:
    env = {**os.environ, "CG_TOKENS__TIKTOKEN_MODE": "off", "PYTHONUTF8": "1"}
    return StdioServerParameters(command=sys.executable, args=["-m", "context_gateway", "serve", *serve_args], cwd=workspace, env=env)


async def call(c: Client, name: str, args: dict) -> dict:
    r = await c.call_tool(name, args)
    assert not r.is_error, (name, r.content)
    return r.structured_content


async def test_real_stdio_server_exposes_all_tools_and_serves_every_group(tmp_path: Path):
    ws = make_repo(tmp_path / "ws")
    async with Client(stdio_client(params(ws))) as c:
        tools = (await c.list_tools()).tools
        assert {t.name for t in tools} == SPEC_TOOLS and len(tools) == 26

        reg = await call(c, "project_register", {"root_path": str(ws), "project_id": "e2e"})
        assert reg["created"] and reg["index"]["new"] >= 7 and reg["index"]["error_count"] == 0
        pid = "e2e"

        # context group
        found = await call(c, "context_search", {"project_id": pid, "query": "hash password", "stage": "chunk"})
        assert found["results"]
        got = await call(c, "context_retrieve", {"project_id": pid, "item_ids": [found["results"][0]["item_id"]]})
        assert got["items"]
        asm = await call(c, "context_assemble", {"project_id": pid, "task": "fix the login password hashing", "token_budget": 3000})
        assert asm["status"] == "ok" and asm["budget"]["within_budget"] and asm["receipt"]["item_ids"]
        assert (await call(c, "context_diff", {"project_id": pid, "package_id": asm["package_id"]}))["changed"] is False
        assert (await call(c, "context_explain", {"project_id": pid, "package_id": asm["package_id"]}))["explanation"]
        dd = await call(c, "context_deduplicate", {"project_id": pid, "items": [{"text": "same text " * 30}, {"text": "same text " * 30}]})
        assert dd["tokens_saved"] > 0

        # memory group
        mem = await call(c, "memory_create", {"project_id": pid, "title": "Token format", "kind": "interface",
                                              "content": "Session tokens are 64 hex characters."})
        ref = mem["memory"]["memory_id"]
        got_mem = await call(c, "memory_get", {"project_id": pid, "memory_id": ref})
        assert "64 hex characters" in got_mem["memory"]["content"] and got_mem["memory"]["version"] == 1
        assert (await call(c, "memory_search", {"project_id": pid, "query": "session token format"}))["count"] >= 1
        upd = await call(c, "memory_update", {"project_id": pid, "memory_id": ref, "content": "Tokens are 64 hex chars.", "expected_version": 1})
        assert upd["memory"]["version"] == 2
        dec = await call(c, "project_record_decision", {"project_id": pid, "title": "Database", "decision": "Use SQLite for persistence.",
                                                        "rationale": "Zero ops.", "decided_by": "user"})
        await call(c, "memory_link", {"project_id": pid, "from_id": ref, "to_id": dec["memory"]["memory_id"], "relation": "supports"})
        assert "conflicts" in await call(c, "memory_conflicts", {"project_id": pid})
        assert (await call(c, "memory_archive", {"project_id": pid, "memory_id": ref, "reason": "e2e"}))["memory"]["status"] == "archived"

        # project group
        await call(c, "project_update_state", {"project_id": pid, "state": {"phase": "e2e"}})
        assert (await call(c, "project_get_state", {"project_id": pid}))["token_counting"]["label"].startswith("ESTIMATE")
        assert (await call(c, "project_task_history", {"project_id": pid}))["total"] == 0

        # code group
        assert (await call(c, "code_search", {"project_id": pid, "query": "login password"}))["results"]
        assert (await call(c, "code_symbol_lookup", {"project_id": pid, "name": "hash_password"}))["results"]
        assert (await call(c, "code_find_references", {"project_id": pid, "symbol": "hash_password"}))["total"] >= 1
        assert (await call(c, "code_related_files", {"project_id": pid, "path": "app/auth.py"}))["related"]
        assert "app/" in (await call(c, "code_repository_map", {"project_id": pid, "max_tokens": 300}))["map"]

        # token group
        est = await call(c, "token_estimate", {"project_id": pid, "texts": ["hello world " * 20]})
        assert est["is_estimate"] and "ESTIMATE" in est["token_method"]
        assert (await call(c, "token_budget_check", {"project_id": pid, "token_budget": 5000, "texts": [{"text": "short"}]}))["fits"]
        rep = await call(c, "token_usage_report", {"project_id": pid})
        assert rep["estimated_savings"]["label"].startswith("ESTIMATED")
        tools_seen = {t["tool"] for t in rep["tool_calls"]["by_tool"]}
        assert {"context_assemble", "memory_create", "token_estimate", "project_record_decision"} <= tools_seen

        # resources (stable project info without a tool call)
        res_state = json.loads((await c.read_resource(f"context-gateway://project/{pid}/state")).contents[0].text)
        assert res_state["project_id"] == pid and res_state["state"]["phase"] == "e2e"

        # failure modes surface as clean tool errors, not crashes
        bad = await c.call_tool("project_get_state", {"project_id": "missing"})
        assert bad.is_error and "PROJECT_NOT_FOUND" in bad.content[0].text and "Traceback" not in bad.content[0].text
        assert (await c.call_tool("token_estimate", {})).is_error
        assert len((await c.list_tools()).tools) == 26  # still alive after the errors


async def test_real_stdio_tool_contracts_reject_unknown_and_lax_arguments_and_type_every_result(tmp_path: Path):
    ws = make_repo(tmp_path / "ws")
    async with Client(stdio_client(params(ws))) as c:
        tools = (await c.list_tools()).tools
        assert len(tools) == 26
        for t in tools:
            assert t.input_schema.get("additionalProperties") is False, t.name
            for name, sub in t.input_schema.get("$defs", {}).items():
                assert sub.get("additionalProperties") is False, (t.name, name)
            assert (t.output_schema or {}).get("properties"), t.name  # no untyped object results
        mem_schema = next(t for t in tools if t.name == "memory_get").output_schema
        assert "memory_id" in json.dumps(mem_schema) and "epistemic_status" in json.dumps(mem_schema)

        await call(c, "project_register", {"root_path": str(ws), "project_id": "s", "index": False})
        for name, args, field in [
            ("project_get_state", {"project_id": "s", "typo_unrecognized": True}, "typo_unrecognized"),
            ("context_search", {"project_id": "s", "query": "login", "limit": "1"}, "limit"),
            ("context_search", {"project_id": "s", "query": "login", "limit": 1.0}, "limit"),
            ("memory_search", {"project_id": "s", "query": "x", "include_archived": 1}, "include_archived"),
            ("project_update_state", {"project_id": "s", "task": {"title": "t", "typo": 1}}, "typo"),
        ]:
            r = await c.call_tool(name, args)
            assert r.is_error and field in r.content[0].text, (name, args, r.content)

        meta = {"any_key": {"nested": [1, "x"]}, "Free Form": True}
        m = await call(c, "memory_create", {"project_id": "s", "title": "Open metadata", "content": "metadata stays open",
                                            "metadata": meta})
        assert m["memory"]["metadata"] == meta
        r = await c.call_tool("memory_get", {"project_id": "s", "memory_id": m["memory"]["memory_id"]})
        assert json.loads(r.content[0].text) == r.structured_content  # text and structured forms agree, no null padding
        # documented SDK compatibility: an array argument sent as JSON text is still decoded
        got = await call(c, "memory_search", {"project_id": "s", "query": "metadata", "kinds": '["note"]'})
        assert got["results"]


async def test_stdio_deduplicate_checks_memory_authority_and_unknown_receipt_state(tmp_path: Path, monkeypatch):
    ws = make_repo(tmp_path / "ws")
    data = tmp_path / "data"
    monkeypatch.setenv("CG_STORAGE__DATA_DIR", str(data))
    async with Client(stdio_client(params(ws))) as c:
        await call(c, "project_register", {"root_path": str(ws), "project_id": "s", "index": False})
        memory = (await call(c, "memory_create", {"project_id": "s", "title": "Blue invariant",
                                                "content": "Replacement blue invariant holds for every order.",
                                                "epistemic_status": "verified"}))["memory"]
        mid = memory["memory_id"]
        package = await call(c, "context_assemble", {"project_id": "s", "task": "Replacement blue invariant"})
        assert mid in package["receipt"]["memory_ids"]
        args = {"project_id": "s", "item_ids": [mid], "previous_context_ids": [package["package_id"]]}
        unchanged = await call(c, "context_deduplicate", args)
        assert [r["id"] for r in unchanged["already_supplied"]] == [mid]

        with sqlite3.connect(data / "gateway.db") as db:
            db.execute("UPDATE receipt_items SET state_hash = NULL WHERE package_id = ?", (package["package_id"],))
        unknown = await call(c, "context_deduplicate", args)
        assert [r["id"] for r in unknown["unique"]] == [mid] and not unknown["already_supplied"]
        assert any("CHANGED" in w and mid in w for w in unknown["warnings"])

        package = await call(c, "context_assemble", {"project_id": "s", "task": "Replacement blue invariant"})
        args["previous_context_ids"] = [package["package_id"]]
        await call(c, "memory_update", {"project_id": "s", "memory_id": mid, "epistemic_status": "hypothesis"})
        changed = await call(c, "context_deduplicate", args)
        assert [r["id"] for r in changed["unique"]] == [mid] and not changed["already_supplied"]
        assert any("hypothesis" in w and mid in w for w in changed["warnings"])
        await call(c, "memory_archive", {"project_id": "s", "memory_id": mid, "reason": "No longer applicable"})
        revoked = await call(c, "context_deduplicate", args)
        assert not revoked["already_supplied"]
        assert any("REVOKED" in w and mid in w for w in revoked["warnings"])


async def test_stdio_memory_content_hash_does_not_borrow_another_delivery_state(tmp_path: Path):
    ws = make_repo(tmp_path / "ws")
    async with Client(stdio_client(params(ws))) as c:
        await call(c, "project_register", {"root_path": str(ws), "project_id": "s", "index": False})
        memory = (await call(c, "memory_create", {"project_id": "s", "title": "Blue invariant",
                                                "content": "Replacement blue invariant holds for every order.",
                                                "epistemic_status": "verified"}))["memory"]
        mid = memory["memory_id"]
        args = {"project_id": "s", "task": "Replacement blue invariant", "include_repo_map": False}
        first = await call(c, "context_assemble", args)
        assert mid in first["receipt"]["memory_ids"]
        await call(c, "memory_update", {"project_id": "s", "memory_id": mid, "epistemic_status": "hypothesis"})
        second = await call(c, "context_assemble", args)
        assert mid in second["receipt"]["memory_ids"]
        for content_hash in (memory["content_hash"], memory["content_hash"][:12]):
            ambiguous = await call(c, "context_assemble", {**args, "previous_context_ids": [f"{mid}@{content_hash}"]})
            assert mid in ambiguous["receipt"]["memory_ids"]
            assert not any(o["item_id"] == mid and o["reason"] == "already_supplied" for o in ambiguous["omitted"])
            assert "UPDATED" in ambiguous["text"] and "hypothesis" in ambiguous["text"]
        same_delivery = await call(c, "context_assemble", {**args, "previous_context_ids": [second["package_id"]]})
        assert mid not in same_delivery["receipt"]["memory_ids"]


async def test_stdio_budget_verdict_includes_hard_category_maxima(tmp_path: Path, monkeypatch):
    ws = make_repo(tmp_path / "ws")
    monkeypatch.setenv("CG_TOKENS__CATEGORY_MAX", '{"code":20}')
    async with Client(stdio_client(params(ws))) as c:
        await call(c, "project_register", {"root_path": str(ws), "project_id": "s", "index": False})
        for tokens in (19, 20, 50):
            budget = await call(c, "token_budget_check", {
                "project_id": "s", "token_budget": 4000, "texts": [{"text": "x " * (tokens * 2), "category": "code"}],
            })
            assert budget["total_tokens"] == tokens and budget["remaining"] > 0
            assert budget["fits"] is (tokens <= 20)
            assert budget["categories"]["code"]["over_max_by"] == max(0, tokens - 20)
        soft = await call(c, "token_budget_check", {
            "project_id": "s", "token_budget": 4000,
            "texts": [{"text": "x " * 2000, "category": "project_knowledge"}],
        })
        assert soft["fits"] and soft["categories"]["project_knowledge"]["over_by"] > 0


@pytest.mark.parametrize("policy", ["redact", "reject", "allow"])
async def test_stdio_receipt_and_search_history_apply_secret_policy_before_truncation(tmp_path: Path, monkeypatch, policy: str):
    ws = make_repo(tmp_path / "ws")
    data = tmp_path / "data"
    monkeypatch.setenv("CG_STORAGE__DATA_DIR", str(data))
    monkeypatch.setenv("CG_SECURITY__MEMORY_SECRET_POLICY", policy)
    monkeypatch.setenv("CG_SECURITY__EXTRA_SECRET_PATTERNS", json.dumps([r"AUDITLOG_[A-Z]{24}"]))
    token = "ghp_" + "Y" * 36
    password = "SyntheticQueryPassword123"
    custom = "AUDITLOG_" + "Q" * 24
    query = f"hash password {token} password={password} ".ljust(490) + custom
    tools = ("context_search", "code_search", "memory_search")

    async with Client(stdio_client(params(ws))) as c:
        await call(c, "project_register", {"root_path": str(ws), "project_id": "s"})
        await call(c, "memory_create", {"project_id": "s", "title": "Hash password",
                                      "content": "Hash each password with a distinct salt."})
        for tool in tools:
            result = await call(c, tool, {"project_id": "s", "query": query})
            assert result["results"]
            warning = "not recorded" if policy == "reject" else (
                "stored as-is" if policy == "allow" else "redacted before storing")
            assert any(warning in w for w in result["warnings"])
            assert token not in str(result["warnings"]) and password not in str(result["warnings"])
        item_id = result["results"][0]["item_id"]
        assembly_args = {"project_id": "s", "task": f"hash password {token} password={password} {custom}",
                         "role": f"reviewer {token}"}
        if policy == "reject":
            rejected = await c.call_tool("context_assemble", assembly_args)
            assert rejected.is_error and "SECRET_DETECTED" in rejected.content[0].text
        else:
            package = await call(c, "context_assemble", assembly_args)
            assert package["receipt"]["item_ids"] and any(warning in w for w in package["warnings"])

    with sqlite3.connect(data / "gateway.db") as db:
        rows = db.execute("SELECT tool, query FROM retrieval_log").fetchall()
        receipts = db.execute("SELECT task, role, explain_json FROM context_receipts").fetchall()
        dump = "\n".join(db.iterdump())
    if policy == "reject":
        assert rows == [] and receipts == []
    else:
        assert {r[0] for r in rows} == {*tools, "context_assemble"} and len(receipts) == 1
        if policy == "allow":
            assert all(r[1] == query[:500] for r in rows if r[0] in tools)
            assert receipts[0][0] == assembly_args["task"]
        else:
            assert all("[REDACTED:github_token]" in r[1] and len(r[1]) <= 500 for r in rows)
    if policy != "allow":
        assert token not in dump and password not in dump and "AUDITLOG_" not in dump

    async with Client(stdio_client(params(ws))) as c:
        explanation = await call(c, "context_explain", {"project_id": "s", "item_id": item_id})
        history = explanation["item"]["retrievals"]
        assert bool(history) is (policy != "reject")
        if policy == "redact":
            assert token not in str(history) and password not in str(history) and "AUDITLOG_" not in str(history)
            receipt = await call(c, "context_explain", {"project_id": "s", "package_id": package["package_id"]})
            assert token not in str(receipt) and password not in str(receipt) and "AUDITLOG_" not in str(receipt)


async def test_stdio_server_stdout_carries_only_protocol_frames(tmp_path: Path):
    """A stray print() on stdout would corrupt the JSON-RPC stream; send a raw request and check every line parses."""
    ws = make_repo(tmp_path / "ws")
    env = {**os.environ, "CG_TOKENS__TIKTOKEN_MODE": "off", "PYTHONUTF8": "1"}
    proc = subprocess.Popen([sys.executable, "-m", "context_gateway", "serve", "--register-cwd", "--index"], cwd=ws, env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    try:
        init = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "raw", "version": "0"}}}
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps(init) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        msg = json.loads(line)
        assert msg["id"] == 1 and "result" in msg
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


async def test_stdio_one_call_start_with_lean_responses(tmp_path: Path, monkeypatch):
    """The path an agent takes: context_assemble(root_path=...) with no prior project_register, over the real protocol,
    with the lean setting supplied through the environment the way mcp-config.json supplies it."""
    ws = make_repo(tmp_path / "ws")
    monkeypatch.setenv("CG_SERVER__RESPONSE_DETAIL", "lean")
    async with Client(stdio_client(params(ws, "--watch"))) as c:
        r = await c.call_tool("context_assemble", {"root_path": str(ws), "task": "fix login password check", "strategy": "compact", "token_budget": 3000})
        assert not r.is_error, r.content
        text = r.content[0].text
        assert text.startswith("# CONTEXT PACKAGE pkg_") and "app/auth.py" in text and "· project ws ·" in text
        assert "registered project 'ws'" in text and "text" not in r.structured_content
        state = await call(c, "project_get_state", {"project_id": "ws"})  # the id from the footer works in later calls
        assert state["index"]["files_by_status"]["indexed"] >= 7


async def test_stdio_core_tools_from_the_environment(tmp_path: Path, monkeypatch):
    ws = make_repo(tmp_path / "ws")
    monkeypatch.setenv("CG_SERVER__TOOLS", "core")
    async with Client(stdio_client(params(ws))) as c:
        assert {t.name for t in (await c.list_tools()).tools} == CORE
        package = await call(c, "context_assemble", {"root_path": str(ws), "task": "fix login password check"})
        assert "app/auth.py" in package["text"]


async def test_stdio_server_with_watch_indexes_new_files(tmp_path: Path):
    ws = make_repo(tmp_path / "ws")
    async with Client(stdio_client(params(ws, "--watch"))) as c:
        reg = await call(c, "project_register", {"root_path": str(ws), "project_id": "w"})
        assert reg.get("watching") is True
        time.sleep(0.5)
        (ws / "app" / "late_arrival.py").write_text("def late_arrival_okapi():\n    return 'watched'\n", encoding="utf-8")
        deadline = time.time() + 20
        hit = False
        while time.time() < deadline and not hit:
            hit = bool((await call(c, "context_search", {"project_id": "w", "query": "late_arrival_okapi", "stage": "chunk"}))["results"])
            if not hit:
                time.sleep(0.5)
        assert hit, "the watcher never indexed the new file"

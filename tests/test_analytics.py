"""Phase 5: usage analytics (events, report, ESTIMATED savings, retention, isolation, MCP + CLI surfaces)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from mcp import Client

from context_gateway.assembly.engine import AssembleRequest
from context_gateway.cli import main
from context_gateway.server.app import build_server
from context_gateway.services import Services

from .conftest import make_repo, make_settings

TASK = "fix the login password hashing in authentication"


def paths_of(res) -> set[str]:
    return {s.cand.path for s in res.placed if s.cand.kind != "memory" and s.rep != "reference" and s.cand.path}


def report(svc: Services, pid: str, **kw) -> dict:
    return svc.usage.report(svc.scope(pid), **kw)


def test_retrieval_events_and_cache_hits(svc: Services, project: str):
    r1 = svc.search(project, "hash password", via="context_search")
    r2 = svc.search(project, "hash password", via="context_search")
    svc.search(project, "xqzvbn flurp unmatched", via="code_search")
    rep = report(svc, project)["retrieval"]
    assert rep["requests"] == 3 and rep["by_entry_point"] == {"context_search": 2, "code_search": 1}
    assert rep["cache_hits"] == int(r1.cache_hit) + int(r2.cache_hit) and r2.cache_hit
    assert rep["cache_hit_rate"] == round(rep["cache_hits"] / 3, 3)
    assert rep["results_matched"] == len(r1.items) + len(r2.items) and rep["zero_result_requests"] == 1
    lat = rep["latency_ms"]
    assert lat["avg"] > 0 and lat["p50"] <= lat["p95"] <= lat["max"]


def test_assembly_event_and_savings_math(svc: Services, project: str):
    res = svc.assemble(project, AssembleRequest(task=TASK, profile="coding"))
    rep = report(svc, project)
    asm = rep["assembly"]
    assert asm["packages"] == 1 and asm["total_package_tokens_estimate"] == res.budget["used"]
    assert asm["avg_budget_utilization"] == res.budget["utilization"] and asm["items_placed"] == len(res.placed)
    files = paths_of(res)
    expected = sum(int(svc.scope(project).scalar(
        "SELECT token_count FROM sources WHERE project_id = :project_id AND path = :p", {"p": p}, default=0)) for p in files)
    sv = rep["estimated_savings"]
    one = sv["vs_selected_files"]
    assert files and one["baseline_tokens"] == expected and one["package_tokens"] == res.budget["used"]
    assert one["saved_tokens"] == expected - res.budget["used"]
    index_total = svc.index_status(project)["indexed_tokens_estimate"]
    assert sv["vs_full_index"]["baseline_tokens"] == index_total > one["baseline_tokens"]
    assert sv["label"].startswith("ESTIMATED") and "not provider billing" in sv["label"]
    assert "prompt caching" in sv["label"]  # stated only to disclaim it
    assert rep["token_method"].startswith("ESTIMATE")
    top = {s["source_id"] for s in rep["sources_used"]["top"]}
    assert "file:app/auth.py" in top and rep["sources_used"]["distinct"] >= 1
    assert "coordinator" not in top


def test_savings_are_signed_when_package_exceeds_baseline(svc: Services, tmp_path: Path):
    root = tmp_path / "tiny"
    root.mkdir()
    (root / "tiny.py").write_text("def zorbulate(x):\n    return x\n", encoding="utf-8")
    svc.projects.register(str(root), project_id="tiny")
    svc.index("tiny")
    res = svc.assemble("tiny", AssembleRequest(task="explain zorbulate " + "and give a long careful walkthrough " * 12))
    assert "tiny.py" in paths_of(res)
    one = report(svc, "tiny")["estimated_savings"]["vs_selected_files"]
    assert one["saved_tokens"] < 0 and one["packages_larger_than_baseline"] == 1
    assert one["saved_pct"] < 0


def test_duplicate_context_avoided_is_counted(svc: Services, project: str):
    first = svc.assemble(project, AssembleRequest(task=TASK, profile="coding"))
    again = svc.assemble(project, AssembleRequest(task=TASK, profile="coding", previous_context_ids=[first.package_id]))
    assert again.dedup["tokens_avoided"] > 0
    dup = report(svc, project)["duplicates_avoided"]
    assert dup["context_assemble"]["tokens_avoided"] == first.dedup["tokens_avoided"] + again.dedup["tokens_avoided"]
    assert dup["context_assemble"]["items_removed"] == first.dedup["removed"] + again.dedup["removed"] > 0
    assert dup["total_tokens_avoided"] >= dup["context_assemble"]["tokens_avoided"]


def test_time_window_filters_events(svc: Services, project: str):
    svc.search(project, "hash password")
    assert report(svc, project, since=time.time() - 60)["retrieval"]["requests"] == 1
    future = report(svc, project, since=time.time() + 3600)
    assert future["window"]["events"] == 0 and future["retrieval"]["requests"] == 0
    assert future["retrieval"]["latency_ms"]["avg"] is None and future["estimated_savings"]["vs_selected_files"]["saved_pct"] is None
    assert report(svc, project, until=time.time() - 3600)["window"]["events"] == 0


def test_usage_is_isolated_per_project(svc: Services, project: str, tmp_path: Path):
    other = make_repo(tmp_path / "other")
    svc.projects.register(str(other), project_id="proj-b")
    svc.index("proj-b")
    svc.assemble("proj-b", AssembleRequest(task="render invoice total", profile="coding"))
    svc.search("proj-b", "invoice")
    assert report(svc, project)["window"]["events"] == 0
    b = report(svc, "proj-b")
    assert b["assembly"]["packages"] == 1 and b["retrieval"]["requests"] == 1
    svc.search(project, "login")
    assert report(svc, project)["retrieval"]["requests"] == 1 and report(svc, "proj-b")["retrieval"]["requests"] == 1


def test_retention_prune_and_disabled(tmp_path: Path, repo: Path):
    svc = Services(make_settings(tmp_path, analytics={"retention_days": 30}), tmp_path)
    try:
        svc.projects.register(str(repo), project_id="p")
        sc = svc.scope("p")
        for age_days in (45, 5):
            sc.insert("usage_events", {"ts": time.time() - age_days * 86400, "tool": "search", "kind": "retrieval", "items": 1})
        assert svc.usage.prune() == 1
        assert report(svc, "p")["retrieval"]["requests"] == 1
    finally:
        svc.close()
    off = Services(make_settings(tmp_path / "off", analytics={"enabled": False}), tmp_path / "off")
    try:
        off.projects.register(str(repo), project_id="p")
        off.index("p")
        off.search("p", "login")
        off.assemble("p", AssembleRequest(task=TASK))
        rep = report(off, "p")
        assert rep["window"]["events"] == 0 and any("DISABLED" in n for n in rep["notes"])
        assert off.usage.record_client_usage("p", input_tokens=5, output_tokens=None) is False
    finally:
        off.close()


@pytest.fixture
def server(svc: Services):
    return build_server(svc)


async def call(c: Client, name: str, args: dict) -> dict:
    r = await c.call_tool(name, args)
    assert not r.is_error, r.content
    return r.structured_content


async def test_mcp_report_roundtrip(server, svc: Services, project: str):
    async with Client(server) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        assert "token_usage_report" in names
        await call(c, "context_search", {"project_id": project, "query": "hash password"})
        await call(c, "context_search", {"project_id": project, "query": "hash password"})
        asm = await call(c, "context_assemble", {"project_id": project, "task": TASK, "profile": "coding"})
        await call(c, "token_estimate", {"project_id": project, "texts": ["hello world"]})
        bad = await c.call_tool("token_budget_check", {"project_id": project})
        assert bad.is_error and "INVALID_INPUT" in bad.content[0].text
        dd = await call(c, "context_deduplicate", {"project_id": project, "items": [{"text": "same text here " * 20}, {"text": "same text here " * 20}]})
        assert dd["tokens_saved"] > 0

        rep = await call(c, "token_usage_report", {"project_id": project})
        tools = {t["tool"]: t for t in rep["tool_calls"]["by_tool"]}
        assert tools["context_search"]["calls"] == 2 and tools["context_assemble"]["calls"] == 1
        assert tools["context_assemble"]["response_tokens_estimate"] > 0 and tools["context_assemble"]["avg_latency_ms"] > 0
        assert tools["token_budget_check"]["errors"] == 1 and rep["tool_calls"]["errors_by_code"] == {"INVALID_INPUT": 1}
        assert rep["retrieval"]["requests"] == 2 and rep["retrieval"]["by_entry_point"] == {"context_search": 2}
        assert rep["retrieval"]["cache_hits"] == 1
        assert rep["assembly"]["packages"] == 1 and rep["assembly"]["total_package_tokens_estimate"] == asm["budget"]["used"]
        assert rep["duplicates_avoided"]["context_deduplicate_tool"]["tokens_avoided"] == dd["tokens_saved"]
        assert rep["estimated_savings"]["label"].startswith("ESTIMATED")
        assert rep["client_reported_usage"]["reports"] == 0 and rep["client_reported_usage"]["input_tokens"] is None

        # the model's own token counts are only ever client-reported and kept separate
        rep = await call(c, "token_usage_report", {"project_id": project, "client_input_tokens": 1200,
                                                  "client_output_tokens": 300, "client_model": "test-model"})
        cu = rep["client_reported_usage"]
        assert cu["reports"] == 1 and cu["input_tokens"] == 1200 and cu["output_tokens"] == 300 and "unverified" in cu["label"]
        assert rep["assembly"]["total_package_tokens_estimate"] == asm["budget"]["used"]  # not mixed into estimates

        r = await c.call_tool("token_usage_report", {"project_id": project, "since": "not-a-date"})
        assert r.is_error and "INVALID_INPUT" in r.content[0].text
        r = await c.call_tool("token_usage_report", {"project_id": "missing"})
        assert r.is_error and "PROJECT_NOT_FOUND" in r.content[0].text


async def test_every_retrieval_route_records_what_it_actually_returned(server, svc: Services, project: str):
    scope = svc.scope(project)

    def logged(tool: str) -> list[tuple]:
        return [tuple(r) for r in scope.query(
            "SELECT item_id, source_id, representation FROM retrieval_log WHERE project_id = :project_id AND tool = :t "
            "ORDER BY id", {"t": tool})]

    async with Client(server) as c:
        full = await call(c, "context_retrieve", {"project_id": project, "path": "app/billing.py", "full_source": True,
                                                  "max_tokens": 100})
        returned = full["items"][0]["item_id"]
        assert logged("context_retrieve") == [(returned, "file:app/billing.py", "full_source")]
        exp = await call(c, "context_explain", {"project_id": project, "item_id": returned})  # the id it handed out
        assert [r["tool"] for r in exp["item"]["retrievals"]] == ["context_retrieve"] and exp["item"]["current"] is None

        s = await call(c, "context_search", {"project_id": project, "query": "password login invoice payment connection",
                                             "stage": "chunk", "limit": 20, "max_response_tokens": 100})
        assert s["unlisted_results"] > 0  # ranked but never returned: must not appear as retrieved
        assert logged("context_search") == [(r["item_id"], r["source_id"], r["representation"]) for r in s["results"]]
        ix = await call(c, "code_search", {"project_id": project, "query": "invoice", "stage": "index"})
        assert ix["results"] and {r["representation"] for r in ix["results"]} == {"index"}
        assert logged("code_search") == [(r["item_id"], r["source_id"], "index") for r in ix["results"]]

        m = await call(c, "memory_create", {"project_id": project, "title": "Billing rounding",
                                            "content": "Invoices round half up to cents."})
        mid = m["memory"]["memory_id"]
        await call(c, "memory_get", {"project_id": project, "memory_id": mid})
        assert logged("memory_get") == [(mid, mid, "memory")]
        rep = (await call(c, "token_usage_report", {"project_id": project}))["retrieval"]
        assert rep["by_entry_point"] == {"context_retrieve": 1, "context_search": 1, "code_search": 1, "memory_get": 1}
        assert rep["items_returned"] == 1 + s["count"] + ix["count"] + 1
        pointers = sum(r["representation"] == "index" for r in s["results"] + ix["results"])
        assert rep["pointers_returned"] == pointers >= ix["count"] > 0
        assert rep["bodies_delivered"] == rep["items_returned"] - pointers
        docs = {"file:app/billing.py", mid} | {r["source_id"] for r in s["results"] + ix["results"]}
        assert rep["documents_retrieved"] == len(docs) < rep["items_returned"]
        fetches = 2  # context_retrieve + memory_get: resolved, never scored as search candidates
        assert rep["candidates_considered"] >= rep["results_matched"] - fetches
        assert rep["results_matched"] > rep["items_returned"]  # the unlisted ranked results were not returned
        assert rep["cache_hit_rate"] == 0.0  # only search requests can hit the query cache


async def test_failed_retrieval_history_write_is_reported_not_hidden(server, svc: Services, project: str):
    svc.db.execute("ALTER TABLE retrieval_log RENAME TO retrieval_log_moved")
    try:
        async with Client(server) as c:
            s = await call(c, "context_search", {"project_id": project, "query": "hash password"})
            r = await call(c, "context_retrieve", {"project_id": project, "path": "app/auth.py", "start_line": 1,
                                                   "end_line": 3})
    finally:
        svc.db.execute("ALTER TABLE retrieval_log_moved RENAME TO retrieval_log")
    assert s["results"] and r["items"]  # the useful result is intact
    for out in (s, r):
        assert any("retrieval history was not recorded" in w for w in out["warnings"]), out["warnings"]


async def test_project_register_call_is_attributed_to_the_new_project(server, svc: Services, repo: Path):
    async with Client(server) as c:
        await call(c, "project_register", {"root_path": str(repo), "project_id": "demo"})
        rep = await call(c, "token_usage_report", {"project_id": "demo"})
        assert {t["tool"] for t in rep["tool_calls"]["by_tool"]} == {"project_register"}


@pytest.fixture
def cli_ws(tmp_path: Path, monkeypatch):
    ws = make_repo(tmp_path / "ws")
    monkeypatch.chdir(ws)
    monkeypatch.setenv("CG_TOKENS__TIKTOKEN_MODE", "off")
    return ws


def test_cli_stats_and_usage(cli_ws: Path, capsys):
    def run(*argv: str) -> tuple[int, str]:
        code = main(list(argv))
        return code, capsys.readouterr().out

    assert run("init")[0] == 0
    assert run("search", "login password")[0] == 0
    assert run("assemble", TASK, "--profile", "coding")[0] == 0
    code, out = run("stats")
    assert code == 0 and "retrieval: 1 requests" in out and "assembly: 1 packages" in out
    assert "ESTIMATED savings vs. selected files" in out and "not provider billing" in out and "Memory:" in out
    code, out = run("--json", "usage")
    rep = json.loads(out)
    assert code == 0 and rep["retrieval"]["by_entry_point"] == {"cli_search": 1} and rep["assembly"]["packages"] == 1
    code, out = run("usage", "--since", "2999-01-01")
    assert code == 0 and "0 events" in out and "Assembly: 0 packages" in out
    code, _ = run("usage", "--since", "garbage")
    assert code == 2

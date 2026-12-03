from __future__ import annotations

import json
from pathlib import Path

import pytest

from context_gateway.cli import main

from .conftest import make_repo


@pytest.fixture
def cli_ws(tmp_path: Path, monkeypatch):
    ws = make_repo(tmp_path / "ws")
    monkeypatch.chdir(ws)
    monkeypatch.setenv("CG_TOKENS__TIKTOKEN_MODE", "off")
    return ws


def run(capsys, *argv: str) -> tuple[int, str]:
    code = main(list(argv))
    return code, capsys.readouterr().out


def test_init_index_stats_doctor(cli_ws: Path, capsys):
    code, out = run(capsys, "--json", "init")
    data = json.loads(out)
    assert code == 0 and data["created"] and data["index"]["new"] >= 7
    assert (cli_ws / ".context-gateway" / "gateway.db").exists()
    assert (cli_ws / ".context-gateway" / ".gitignore").read_text() == "*\n"
    # init is idempotent
    code, out = run(capsys, "--json", "init", "--no-index")
    assert code == 0 and json.loads(out)["created"] is False
    code, out = run(capsys, "index", ".")
    assert code == 0 and "0 new, 0 updated" in out
    code, out = run(capsys, "--json", "stats")
    st = json.loads(out)
    assert code == 0 and st["index"]["chunks"] > 0
    code, out = run(capsys, "doctor")
    assert code == 0 and "[OK" in out and "0 failed" in out and "embeddings" in out
    code, out = run(capsys, "--json", "search", "calculate invoice total", "--stage", "chunk", "--limit", "3")
    res = json.loads(out)
    assert code == 0 and res["results"][0]["location"].startswith("app/billing.py") and "content" in res["results"][0]
    code, out = run(capsys, "search", "xqzvbn flurp")
    assert code == 0 and out.startswith("0 result(s)")
    code, out = run(capsys, "search", "login", "--kind", "code", "--path", "tests")
    assert code == 0 and "tests/test_auth.py" in out and "app/auth.py" not in out


def test_index_without_project_is_a_clear_error(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CG_TOKENS__TIKTOKEN_MODE", "off")
    code = main(["index"])
    assert code == 2 and "context-gateway init" in capsys.readouterr().err


def test_memory_list_inspect_add(cli_ws: Path, capsys):
    assert run(capsys, "init")[0] == 0
    code, out = run(capsys, "--json", "memory", "add", "Cache decision", "Use an in-process LRU cache for sessions.", "--kind", "decision", "--tag", "cache")
    added = json.loads(out)
    ref = added["memory"]["memory_id"]
    assert code == 0 and added["created"] and added["memory"]["protected"]
    code, out = run(capsys, "memory", "list")
    assert code == 0 and out.startswith("1 memories (active)") and ref in out and "PROTECTED" in out
    code, out = run(capsys, "memory", "list", "--query", "no-such-thing-xyz")
    assert code == 0 and out.startswith("0 memories")
    code, out = run(capsys, "memory", "inspect", ref)
    assert code == 0 and "in-process LRU cache" in out and "history v1" in out and "tags: cache" in out
    code, out = run(capsys, "memory", "inspect", "mem_missing")
    assert code != 0

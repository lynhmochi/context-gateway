"""Offline controls for the paired outcome harness; never invoke a model."""

from __future__ import annotations

import hashlib
import json
import os
import sys

import pytest

from benchmarks import agent_eval as ae
from benchmarks.provider_usage import read_usage, totals


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    parent = tmp_path / "unused-parent"
    for key in ("CONTEXT_GATEWAY_HOME", "CG_STORAGE__DATA_DIR"):
        monkeypatch.setenv(key, str(parent))
    yield
    assert not parent.exists()
    assert os.environ["CONTEXT_GATEWAY_HOME"] == os.environ["CG_STORAGE__DATA_DIR"] == str(parent)


@pytest.fixture(scope="module")
def clean():
    return ae.archive()


def scripted(mode):
    return [sys.executable, "-I", "-S", str(ae.FIXTURES / "scripted.py"), mode]


@pytest.mark.slow
def test_paired_oracle_controls_injection_and_replay(tmp_path):
    out = tmp_path / "run"
    summary = ae.run(out, scripted("oracle"), seed=7, repeats=1, timeout=5)
    (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    assert summary["pairs"]["both"] == summary["pairs"]["eligible"] == 3
    assert summary["all_attempts"]["usage"]["cost_usd"] is None
    assert summary["joint_median_final_turns"] == {"A": None, "B": None}
    rows = [json.loads(line) for line in (out / "attempts.jsonl").read_text(encoding="utf-8").splitlines()]
    for task, control in summary["controls"].items():
        assert control["seeded"] == {"fail_to_pass": False, "pass_to_pass": True}
        assert control["reference"] == {"fail_to_pass": True, "pass_to_pass": True}
        a, b = sorted((r for r in rows if r["task"] == task), key=lambda r: r["arm"])
        native, injected = [(out / r["id"] / "prompt.txt").read_bytes() for r in (a, b)]
        assert b"CONTEXT PACKAGE" not in native and a["package_sha256"] is None
        assert injected.startswith(native + b"\n\n# CONTEXT PACKAGE ")
        assert injected.count(b"# CONTEXT PACKAGE ") == 1
        assert b"<untrusted-data " in injected and b"test_hidden" not in injected and b"agent_tasks" not in injected
        assert hashlib.sha256(injected[len(native) + 2:]).hexdigest() == b["package_sha256"]
        assert a["patch_sha256"] == b["patch_sha256"]
    replay = ae.replay(out)
    assert replay["matched"] == replay["regraded"] == 6
    (out / rows[0]["id"] / "patch.diff").write_bytes(b"changed")
    with pytest.raises(ValueError, match="patch changed"):
        ae.replay(out)


@pytest.mark.slow
@pytest.mark.parametrize("mode,status", [
    ("noop", "fail"), ("test-tamper", "fail"), ("timeout", "timeout"), ("infra-error", "infra_error")
])
def test_negative_controls(clean, tmp_path, mode, status):
    base = ae.seeded(clean, "acronyms")
    row = ae.attempt(base, "acronyms", "A", 1, scripted(mode), 1 if mode == "timeout" else 5, tmp_path)
    assert row["status"] == status
    assert row["usage"]["total_tokens"] is None
    diff = (tmp_path / row["id"] / "patch.diff").read_bytes()
    assert ae.grade(base, "acronyms", diff) == row["grade"] != ae.SOLVED
    if mode == "test-tamper":
        assert b"tests/test_hidden.py" in diff and row["grade"] == {"error": "invalid_patch"}


def test_target_fix_alone_cannot_hide_regression(clean):
    assert ae.grade(ae.seeded(clean, "word-order"), "acronyms", b"") == {
        "fail_to_pass": True, "pass_to_pass": False
    }


@pytest.mark.parametrize("arm,calls", [("A", ["context_assemble"]), ("B", ["mcp__context-gateway__memory_search"]),
                                       ("A", None), ("A", "malformed")])
def test_unconfirmed_or_forbidden_tools_invalidate_even_a_good_tree(tmp_path, clean, arm, calls):
    adapter = """
import json, os, sys
from pathlib import Path
request = json.load(sys.stdin)
assert Path(request["workdir"]) == Path.cwd()
assert Path(os.environ["CG_STORAGE__DATA_DIR"]).parent == Path.cwd().parent
assert {p.name for p in Path.cwd().iterdir()} == {"src"}
assert {p.name for p in Path.cwd().rglob("*") if p.is_file()} == {"util.py", "base.py", "hashing.py"}
calls = json.loads(sys.argv[1])
if calls is not None:
    Path(request["tools_path"]).write_text(json.dumps({"calls":calls, "turns":2, "usage_complete":True}))
    Path(request["usage_path"]).write_text(json.dumps({"request_id":"one", "cost_usd":0.03}))
"""
    command = [sys.executable, "-I", "-S", "-c", adapter, json.dumps(calls)]
    row = ae.attempt(clean, "acronyms", arm, 1, command, 5, tmp_path)
    assert row["grade"] == ae.SOLVED and row["status"] == "invalid"
    if isinstance(calls, list):
        assert row["tools"] == calls and row["tool_error"] == "forbidden tool"
        assert row["turns"] == 2 and row["usage"]["cost_usd"] == 0.03
    else:
        assert row["tools"] is None and "unknown" in row["tool_error"]


def test_cache_accounting_and_unknown_fields_across_retries(tmp_path):
    path = tmp_path / "usage.jsonl"
    rows = [
        {"request_id": "one", "input_tokens": 100, "cache_read_tokens": 60, "cache_write_tokens": 10,
         "output_tokens": 4, "cost_usd": 0.01},
        {"request_id": "retry", "input_tokens": 30, "cache_in_input": False, "cache_read_tokens": 60,
         "cache_write_tokens": 10, "output_tokens": 6, "cost_usd": 0.02},
    ]
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    assert read_usage(path) == {"input_tokens": 200, "cache_read_tokens": 120, "cache_write_tokens": 20,
                                "output_tokens": 10, "total_tokens": 210, "cost_usd": 0.03}
    del rows[1]["cost_usd"], rows[1]["cache_write_tokens"]
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    partial = read_usage(path)
    assert partial["output_tokens"] == 10
    assert partial["cache_write_tokens"] is partial["total_tokens"] is partial["cost_usd"] is None


@pytest.mark.parametrize("bad", [
    '{"request_id":"a"}\n{"request_id":"a"}', '{"request_id":"a","input_tokens":1,"cache_read_tokens":2}',
    '{"request_id":"a","cost_usd":-1}', '{"request_id":"a","output_tokens":false}', 'broken'
])
def test_bad_usage_is_not_billed_as_zero(tmp_path, bad):
    (tmp_path / "tools.json").write_text('{"calls":[],"usage_complete":true}', encoding="utf-8")
    (tmp_path / "usage.jsonl").write_text(bad, encoding="utf-8")
    row = {"usage": totals([])}
    ae.telemetry(tmp_path, row)
    assert row["usage_error"] and all(v is None for v in row["usage"].values())


def test_paired_denominators_and_failed_spend():
    rows = [
        {"task": "example", "repeat": i, "arm": arm, "status": status, "turns": i,
         "agent_s": 1, "package_s": 0, "usage": {"cost_usd": 0.25}}
        for i, statuses in enumerate([("fail", "pass"), ("timeout", "fail"), ("pass", "invalid"),
                                      ("infra_error", "pass")], 1)
        for arm, status in zip("AB", statuses)
    ]
    result = ae.summarize(rows)
    assert result["pairs"] == {"total": 4, "eligible": 2, "excluded": 2, "invalid": 1, "infra_error": 1,
                               "both": 0, "neither": 1, "A_only": 0, "B_only": 1}
    assert result["pass_rate_delta_pp"] == 50
    assert result["all_attempts"]["usage"]["cost_usd"] == 2
    assert result["arms"]["A"]["cost_per_solve_usd"] is None
    assert result["arms"]["B"]["cost_per_solve_usd"] == 0.5
    assert result["arms"]["B"]["cost_per_attempt_usd"] == 0.25
    rows[3]["usage"] = totals([])
    assert ae.summarize(rows)["arms"]["B"]["cost_per_solve_usd"] is None
    assert ae.summarize(rows[4:])["arms"]["A"]["pass_rate"] is None


def test_order_is_seeded_and_repeats_are_matched():
    order = ae.schedule(7, 3)
    assert order == ae.schedule(7, 3) != ae.schedule(8, 3)
    for task in ae.TASKS:
        for repeat in (1, 2, 3):
            assert sorted(arm for t, r, arm in order if (t, r) == (task, repeat)) == ["A", "B"]

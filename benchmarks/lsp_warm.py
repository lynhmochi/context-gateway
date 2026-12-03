"""Warm vs per-request language server for position-less Python reference lookups.

For symbols with exactly one indexed Python definition (so the gateway can resolve the position itself) the same
lookup is run with `code.lsp_idle_s = 0` (one pylsp process per request, the previous behaviour) and with a warm
session. Reported: latency, that both modes return the identical (path, line) sets, how often the language server
changes the answer of the Python syntax analysis, spawn/reuse counts and the server's resident memory.

Registered in run_benchmarks.py as the section `lsp-warm` (needs the `lsp` extra)."""

from __future__ import annotations

import hashlib
import shutil
import statistics as st
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refs_eval  # noqa: E402


def _tree_rss_mb(pid: int) -> float | None:
    """Resident set of a process plus its direct children (the Windows venv launcher re-spawns the interpreter)."""
    try:
        if sys.platform == "win32":
            cmd = ["powershell", "-NoProfile", "-Command",
                   f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid} OR ParentProcessId={pid}' | "
                   "Measure-Object WorkingSetSize -Sum).Sum"]
            return round(int(subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()) / 2**20, 1)
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 1)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return None


def _services(work: Path, name: str, idle_s: float):
    from context_gateway.config import Settings
    from context_gateway.services import Services

    data = work / f"lspwarm_data_{name}_{int(idle_s)}"
    shutil.rmtree(data, ignore_errors=True)
    settings = Settings.model_validate({
        "storage": {"data_dir": str(data)}, "tokens": {"tiktoken_mode": "off"},
        "code": {"lsp": "pylsp", "lsp_idle_s": idle_s, "lsp_timeout_s": 120},
    })
    return Services(settings, work)


def _ms(xs: list[float]) -> dict[str, float]:
    s = sorted(xs)
    return {"median": round(1000 * st.median(s), 1), "p90": round(1000 * s[min(len(s) - 1, int(0.9 * len(s)))], 1),
            "max": round(1000 * s[-1], 1)}


def _pick(svc, pid: str, count: int) -> list[str]:
    scope = svc.scope(pid)
    defs: dict[str, int] = {}
    for r in scope.query(
        "SELECT y.name FROM symbols y JOIN sources s ON s.id = y.source_id AND s.project_id = y.project_id "
        "WHERE y.project_id = :project_id AND s.language = 'python'"
    ):
        defs[r["name"]] = defs.get(r["name"], 0) + 1
    names = sorted((n for n, c in defs.items() if c == 1 and len(n) >= 4 and not n.startswith("__")),
                   key=lambda n: hashlib.sha1(n.encode()).hexdigest())
    picked: list[str] = []
    for n in names:
        if len(picked) >= count:
            break
        if svc.intel.find_references(scope, n, limit=500)["total"] >= 3:  # same filter as the refs benchmark
            picked.append(n)
    return picked


def bench_lsp_warm(work: Path, root: Path, per_corpus: int = 12) -> dict[str, Any]:
    from context_gateway.code.lsp import NullLspAdapter, PylspAdapter

    if not PylspAdapter(work_dir=work / "probe").available():
        return {"skipped": "python-lsp-server is not installed (pip install 'context-gateway[lsp]')"}
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 5000))
    result: dict[str, Any] = {"sample_per_corpus": per_corpus, "corpora": {}}
    for name, croot in refs_eval._corpora(work, root).items():
        if name == "mcp":
            continue
        pid = name.strip("_")
        runs: dict[str, dict[str, Any]] = {}
        for mode, idle in (("per_request", 0.0), ("warm", 300.0)):
            svc = _services(work, name, idle)
            try:
                svc.projects.register(str(croot), project_id=pid)
                svc.index(pid)
                scope = svc.scope(pid)
                symbols = _pick(svc, pid, per_corpus) if mode == "per_request" else runs["per_request"]["symbols"]
                times: list[float] = []
                sets: dict[str, set[tuple[str, int]]] = {}
                methods = set()
                rss_after_first = None
                for i, sym in enumerate(symbols):
                    t = time.perf_counter()
                    out = svc.intel.find_references(scope, sym, limit=500, root=croot)
                    times.append(time.perf_counter() - t)
                    methods.add(out["method"].split(" ")[0])
                    sets[sym] = {(r["path"], r["line"]) for r in out["references"]}
                    if mode == "warm" and i == 0:
                        rss_after_first = _tree_rss_mb(next(iter(svc.lsp._sessions.values())).rpc.proc.pid)
                rss_end = None
                if mode == "warm" and svc.lsp._sessions:
                    rss_end = _tree_rss_mb(next(iter(svc.lsp._sessions.values())).rpc.proc.pid)
                syntax: dict[str, set[tuple[str, int]]] = {}
                if mode == "warm":
                    real, svc.intel.lsp = svc.intel.lsp, NullLspAdapter()
                    try:
                        for sym in symbols:
                            out = svc.intel.find_references(scope, sym, limit=500, root=croot)
                            syntax[sym] = {(r["path"], r["line"]) for r in out["references"] if r["type"] in refs_eval.CODE_TYPES}
                    finally:
                        svc.intel.lsp = real
                runs[mode] = {"symbols": symbols, "times": times, "sets": sets, "methods": sorted(methods),
                              "stats": dict(getattr(svc.lsp, "stats", {})), "rss": (rss_after_first, rss_end), "syntax": syntax}
            finally:
                svc.close()
        cold, warm = runs["per_request"], runs["warm"]
        same = sum(cold["sets"][s] == warm["sets"][s] for s in cold["symbols"])
        lsp_lines = sum(len(warm["sets"][s]) for s in warm["symbols"])
        syn_lines = sum(len(warm["syntax"][s]) for s in warm["symbols"])
        extra = sum(len(warm["syntax"][s] - warm["sets"][s]) for s in warm["symbols"])
        missed = sum(len(warm["sets"][s] - warm["syntax"][s]) for s in warm["symbols"])
        result["corpora"][name] = {
            "symbols": len(cold["symbols"]), "methods": {"per_request": cold["methods"], "warm": warm["methods"]},
            "per_request_ms": _ms(cold["times"]),
            "warm_first_request_ms": round(1000 * warm["times"][0], 1),
            "warm_later_requests_ms": _ms(warm["times"][1:]) if len(warm["times"]) > 1 else None,
            "identical_results": f"{same}/{len(cold['symbols'])}",
            "spawned_reused": {"per_request": [cold["stats"].get("spawned"), cold["stats"].get("reused")],
                               "warm": [warm["stats"].get("spawned"), warm["stats"].get("reused")]},
            "server_rss_mb": {"after_first_request": warm["rss"][0], "after_all_requests": warm["rss"][1]},
            "lines": {"language_server": lsp_lines, "python_syntax_analysis": syn_lines,
                      "syntax_lines_the_server_does_not_return": extra, "server_lines_the_syntax_analysis_misses": missed},
        }
    return result

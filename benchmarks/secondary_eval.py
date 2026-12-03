"""Secondary-evidence labels for the 18 `SELF_TASKS` and the fill-vs-compact comparison over them.

The primary labels say which file implements a task. A package can also be useful through the files a developer opens
next: the callers of the implementation, the tests that pin its behaviour, and the doc that explains it. Those were
labelled by hand (from the import graph and the section headings of ARCHITECTURE.md / docs/SPEC.md) before any run,
parallel to `SELF_TASKS`. Callers are relative to `src/context_gateway/`; tests and docs are relative to the repo root.
"""

from __future__ import annotations

import statistics as st
from typing import Any

from context_gateway.assembly.engine import AssembleRequest

SECONDARY: list[dict[str, list[str]]] = [
    {"callers": ["server/tools_assembly.py", "services.py"], "tests": ["tests/test_assembly.py"], "docs": ["docs/SPEC.md", "ARCHITECTURE.md"]},
    {"callers": ["memory/engine.py"], "tests": ["tests/test_memory.py"], "docs": ["docs/SPEC.md"]},
    {"callers": ["indexing/indexer.py", "storage/backup.py"], "tests": ["tests/test_hardening.py"], "docs": ["ARCHITECTURE.md"]},
    {"callers": ["indexing/indexer.py", "memory/engine.py"], "tests": ["tests/test_units.py"], "docs": ["ARCHITECTURE.md"]},
    {"callers": ["server/tools_context.py", "code/intel.py"], "tests": ["tests/test_units.py"], "docs": ["ARCHITECTURE.md"]},
    {"callers": ["services.py", "server/tools_project.py"], "tests": ["tests/test_indexing.py"], "docs": ["ARCHITECTURE.md"]},
    {"callers": ["indexing/indexer.py"], "tests": ["tests/test_units.py"], "docs": ["ARCHITECTURE.md"]},
    {"callers": ["indexing/indexer.py"], "tests": ["tests/test_indexing.py"], "docs": ["ARCHITECTURE.md"]},
    {"callers": ["indexing/indexer.py", "code/tree_symbols.py"], "tests": ["tests/test_units.py"], "docs": ["docs/SPEC.md"]},
    {"callers": ["assembly/engine.py", "memory/source.py"], "tests": ["tests/test_assembly.py"], "docs": ["docs/SPEC.md"]},
    {"callers": ["services.py"], "tests": ["tests/test_analytics.py"], "docs": ["docs/SPEC.md"]},
    {"callers": ["embeddings/providers.py"], "tests": ["tests/test_retrieval.py"], "docs": ["ARCHITECTURE.md"]},
    {"callers": ["cli.py"], "tests": ["tests/test_hardening.py"], "docs": ["ARCHITECTURE.md"]},
    {"callers": ["memory/engine.py", "indexing/indexer.py"], "tests": ["tests/test_retrieval.py"], "docs": ["ARCHITECTURE.md"]},
    {"callers": ["services.py"], "tests": ["tests/test_hardening.py", "tests/test_watcher_clock.py"], "docs": ["ARCHITECTURE.md"]},
    {"callers": ["services.py", "assembly/engine.py"], "tests": ["tests/test_retrieval.py"], "docs": ["docs/SPEC.md", "ARCHITECTURE.md"]},
    {"callers": ["cli.py"], "tests": ["tests/test_hardening.py", "tests/test_units.py"], "docs": ["config.example.yaml"]},
    {"callers": ["memory/engine.py", "assembly/engine.py"], "tests": ["tests/test_dedup_layout.py"], "docs": ["docs/SPEC.md"]},
]
CLASSES = ("callers", "tests", "docs")


def labels(index: int, prefix: str) -> dict[str, list[str]]:
    sec = SECONDARY[index]
    return {"callers": [prefix + p for p in sec["callers"]], "tests": sec["tests"], "docs": sec["docs"]}


def evaluate(svc: Any, pid: str, tasks: list[tuple[str, list[str]]], prefix: str, *, strategy: str,
             budgets: tuple[int, ...] = (2000, 4000, 8000)) -> dict[str, Any]:
    """Per budget: size, primary-file recall and secondary recall per class, as delivered content and in any form."""
    assert len(tasks) == len(SECONDARY)
    out: dict[str, Any] = {}
    for budget in budgets:
        acc: dict[str, list[float]] = {"tokens": [], "primary_content": []}
        for c in CLASSES:
            acc[f"{c}_content"], acc[f"{c}_any"] = [], []
        acc["secondary_content"], acc["secondary_any"] = [], []
        for i, (task, gold_rel) in enumerate(tasks):
            res = svc.assemble(pid, AssembleRequest(task=task, profile="coding", budget=budget, strategy=strategy))
            body = {s.cand.path for s in res.placed if s.cand.kind != "memory" and s.cand.path and s.rep != "reference"}
            anyp = {s.cand.path for s in res.placed if s.cand.kind != "memory" and s.cand.path}
            acc["tokens"].append(res.budget["used"])
            gold = [prefix + g for g in gold_rel]
            acc["primary_content"].append(sum(g in body for g in gold) / len(gold))
            lab = labels(i, prefix)
            flat = [p for c in CLASSES for p in lab[c]]
            for c in CLASSES:
                acc[f"{c}_content"].append(sum(p in body for p in lab[c]) / len(lab[c]))
                acc[f"{c}_any"].append(sum(p in anyp for p in lab[c]) / len(lab[c]))
            acc["secondary_content"].append(sum(p in body for p in flat) / len(flat))
            acc["secondary_any"].append(sum(p in anyp for p in flat) / len(flat))
        out[str(budget)] = {"tasks": len(tasks), "mean_package_tokens": round(st.fmean(acc["tokens"])),
                            **{k: round(st.fmean(v), 3) for k, v in acc.items() if k != "tokens"}}
    return out

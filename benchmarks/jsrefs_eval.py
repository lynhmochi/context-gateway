"""JS/TS reference benchmark: lexical vs syntax-aware references, scored against the TypeScript language service.

Corpora (all real code, none written for this benchmark): the JavaScript of the npm CLI that ships with Node (`lib`,
`@npmcli/arborist`, `semver`) and the TypeScript sources of rxjs 7.8.1 (public npm tarball). Ground truth is the
TypeScript 5.9.3 language service `findReferences` at every definition of the name that the gateway's own index holds
(union over those definitions, as in the Python benchmark; see benchmarks/ts_refs_oracle.mjs), scored per (path, line). A
local variable that merely reuses the name is therefore not part of the truth. The oracle is checker-based but works on
plain JavaScript through inference, so it too misses uses through receivers it cannot type: precision is a lower bound
and recall shows whether a filter drops a line the oracle can prove is a reference.

Needs `node` and `npm` (it installs the public `typescript` package into the work directory and, for rxjs, downloads
its tarball); no repository code or private data leaves the machine. Registered in run_benchmarks.py as `js-refs`."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import statistics as st
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Any

from refs_eval import CODE_TYPES, _score, _services, aggregate

TS_VERSION = "5.9.3"
RXJS_VERSION = "7.8.1"
LANGS = ("javascript", "typescript")


def _run(cmd: list[str], cwd: Path, timeout: float = 600) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")


def _npm() -> str | None:
    return shutil.which("npm.cmd") or shutil.which("npm")


def _copy_filtered(src: Path, dst: Path, exts: set[str]) -> None:
    if dst.exists():
        return
    for p in src.rglob("*"):
        rel = p.relative_to(src)
        if p.is_file() and "node_modules" not in rel.parts and p.suffix in exts and not p.name.endswith(".d.ts"):
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst / rel)


def _corpora(work: Path) -> dict[str, Path]:
    node = shutil.which("node")
    npm = _npm()
    out: dict[str, Path] = {}
    if not node or not npm:
        return out
    base = Path(node).resolve().parent / "node_modules" / "npm"
    if not base.is_dir():
        base = Path(node).resolve().parent.parent / "lib" / "node_modules" / "npm"
    js_exts = {".js", ".mjs", ".cjs"}
    for name, rel in (("npmlib", "lib"), ("arborist", "node_modules/@npmcli/arborist"), ("semver", "node_modules/semver")):
        if (base / rel).is_dir():
            dest = work / "jsrefs" / name
            _copy_filtered(base / rel, dest, js_exts)
            out[name] = dest
    rx = work / "jsrefs" / "rxjs"
    if not rx.exists():
        tgz = work / "jsrefs" / f"rxjs-{RXJS_VERSION}.tgz"
        if not tgz.exists():
            _run([npm, "pack", f"rxjs@{RXJS_VERSION}", "--silent"], tgz.parent)
        if tgz.exists():
            with tarfile.open(tgz) as tf:
                for m in tf.getmembers():
                    if m.isfile() and m.name.startswith("package/src/") and m.name.endswith(".ts") and not m.name.endswith(".d.ts"):
                        target = rx / m.name[len("package/"):]
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(tf.extractfile(m).read())
    if rx.exists():
        out["rxjs"] = rx
    return out


def _oracle_dir(work: Path) -> Path | None:
    d = work / "tsoracle"
    if not (d / "node_modules" / "typescript").is_dir():
        npm = _npm()
        if not npm:
            return None
        d.mkdir(parents=True, exist_ok=True)
        (d / "package.json").write_text('{"name":"tsoracle","private":true}', encoding="utf-8")
        _run([npm, "install", f"typescript@{TS_VERSION}", "--no-audit", "--no-fund", "--loglevel=error"], d)
    return d if (d / "node_modules" / "typescript").is_dir() else None


def _truth(oracle: Path, croot: Path, defs: dict[str, list[tuple[str, int]]], tmp: Path) -> dict[str, dict[str, Any]]:
    sym = tmp / f"{croot.name}_defs.json"
    out = tmp / f"{croot.name}_truth.json"
    sym.write_text(json.dumps(defs), encoding="utf-8")
    env = {**os.environ, "TS_ORACLE_DIR": str(oracle)}
    script = Path(__file__).with_name("ts_refs_oracle.mjs")
    proc = subprocess.run(["node", str(script), str(croot), str(sym), str(out)], capture_output=True, text=True, env=env, timeout=1200)
    if proc.returncode != 0 or not out.exists():
        raise RuntimeError(f"oracle failed: {proc.stderr[-400:]}")
    return json.loads(out.read_text(encoding="utf-8"))["symbols"]


def bench_js_refs(work: Path, per_corpus: int = 60, candidates: int = 160) -> dict[str, Any]:
    corpora = _corpora(work)
    oracle = _oracle_dir(work) if corpora else None
    if not corpora or oracle is None:
        return {"skipped": "needs node + npm and network access to the public npm registry (typescript, rxjs)"}
    tmp = work / "jsrefs"
    result: dict[str, Any] = {"typescript_oracle": TS_VERSION, "sample_per_corpus": per_corpus, "corpora": {}}
    rows_all: list[dict[str, Any]] = []
    for name, croot in corpora.items():
        svc = _services(work, "js_" + name)
        try:
            pid = "js-" + name
            svc.projects.register(str(croot), project_id=pid)
            svc.index(pid)
            scope = svc.scope(pid)
            by_name: dict[str, list[tuple[str, bool, int]]] = {}
            for r in scope.query(
                "SELECT y.name, s.path, y.kind, y.parent, y.start_line FROM symbols y JOIN sources s ON s.id = y.source_id AND "
                "s.project_id = y.project_id WHERE y.project_id = :project_id AND s.language IN ('javascript', 'typescript')"
            ):
                if r["name"] not in {"constructor"} and len(r["name"]) >= 4 and re.fullmatch(r"[A-Za-z_$][\w$]*", r["name"]):
                    by_name.setdefault(r["name"], []).append((r["path"], bool(r["parent"]) or r["kind"] == "method", int(r["start_line"])))
            names = sorted(by_name, key=lambda n: hashlib.sha1(n.encode()).hexdigest())
            skipped = {"few_matches": 0, "candidate_limit": 0, "no_truth": 0, "not_sampled": 0}
            pool: list[str] = []
            old: dict[str, dict[str, Any]] = {}
            for sym in names:
                if len(pool) >= candidates:
                    break
                o = svc.intel.find_references(scope, sym, limit=500)
                if o["total"] < 3:
                    skipped["few_matches"] += 1
                elif "candidate limit" in o["note"]:
                    skipped["candidate_limit"] += 1
                else:
                    pool.append(sym)
                    old[sym] = o
            truth = _truth(oracle, croot, {s: [(p, ln) for p, _m, ln in by_name[s]] for s in pool}, tmp)
            rows: list[dict[str, Any]] = []
            t_old: list[float] = []
            t_new: list[float] = []
            for sym in pool:
                if len(rows) >= per_corpus:
                    skipped["not_sampled"] += 1
                    continue
                tr = truth.get(sym)
                if not tr or not tr["lines"]:
                    skipped["no_truth"] += 1
                    continue
                gt = {(p, int(ln)) for p, ln in (x.rsplit(":", 1) for x in tr["lines"])}
                t = time.perf_counter()
                svc.intel.find_references(scope, sym, limit=500)
                t_old.append(time.perf_counter() - t)
                t = time.perf_counter()
                new = svc.intel.find_references(scope, sym, limit=500, root=croot)
                t_new.append(time.perf_counter() - t)
                raw = svc.intel.find_references(scope, sym, limit=500, root=croot, include_unrelated=True)
                lines = lambda o, types=None: {(x["path"], x["line"]) for x in o["references"] if types is None or x["type"] in types}  # noqa: E731
                o_s, n_all, n_code, raw_all = lines(old[sym]), lines(new), lines(new, CODE_TYPES), lines(raw)
                rows.append({
                    "corpus": name, "symbol": sym, "defs": len(by_name[sym]), "member": any(d[1] for d in by_name[sym]),
                    "truth": len(gt), "old": _score(o_s, gt), "new_code": _score(n_code, gt), "new_all": _score(n_all, gt),
                    "n_old": len(o_s), "n_new_code": len(n_code), "n_new_all": len(n_all),
                    "filtered": sum(new.get("filtered", {}).values()), "lost": sorted((raw_all - n_all) & gt),
                    "missed": sorted(gt - n_all)[:6], "hit_old": len(o_s & gt), "hit_new_code": len(n_code & gt),
                    "hit_new_all": len(n_all & gt), "method": new["method"],
                })
        finally:
            svc.close()
        rows_all.extend(rows)
        result["corpora"][name] = {
            "files": len(list(croot.rglob("*.*"))), "symbols": len(rows), "skipped": skipped,
            "oracle_files": None, "latency_ms": {"old_median": round(1000 * st.median(t_old), 1) if t_old else None,
                                                  "new_median": round(1000 * st.median(t_new), 1) if t_new else None},
        }
    result["overall"] = aggregate(rows_all)
    result["by_stratum"] = {
        "single_definition": aggregate([r for r in rows_all if r["defs"] == 1]),
        "name_shared_by_several_definitions": aggregate([r for r in rows_all if r["defs"] > 1]),
        "syntax_filter_changed_result": aggregate([r for r in rows_all if r["filtered"]]),
        "syntax_filter_no_effect": aggregate([r for r in rows_all if not r["filtered"]]),
    }
    for sub in ("javascript", "typescript"):
        part = [r for r in rows_all if (r["corpus"] == "rxjs") == (sub == "typescript")]
        result["by_stratum"][f"{sub}_corpora"] = aggregate(part)
    result["lost_examples"] = [{"symbol": r["symbol"], "corpus": r["corpus"], "lines": r["lost"][:5]} for r in rows_all if r["lost"]][:20]
    result["_rows"] = [{k: r[k] for k in ("corpus", "symbol", "defs", "truth", "n_old", "n_new_all", "hit_old", "hit_new_all", "lost", "missed", "method")} for r in rows_all]
    return result

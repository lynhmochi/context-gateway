"""Paired, injection-only outcome harness for trusted adapters. See docs/BENCHMARKS.md."""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "benchmarks" / "agent_tasks"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from benchmarks.provider_usage import read_usage, totals
from context_gateway.assembly.engine import AssembleRequest
from context_gateway.config import Settings
from context_gateway.errors import GatewayError
from context_gateway.services import Services
from context_gateway.util import jdumps, sha256_bytes, sha256_text

MANIFEST = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
TASKS = MANIFEST["tasks"]
GRADER = (FIXTURES / "grader.py").read_text(encoding="utf-8")
SUITE_HASH = sha256_text(jdumps(MANIFEST) + GRADER)
GIT = ["git", "-c", "core.autocrlf=false"]
ALLOWED = {"list", "read", "search", "edit", "test"}
SOLVED = {"fail_to_pass": True, "pass_to_pass": True}
Tree = dict[str, bytes]
Record = dict[str, Any]


def archive() -> Tree:
    raw = subprocess.check_output(
        [*GIT, "archive", "--format=zip", MANIFEST["source_commit"], "--", *MANIFEST["files"]], cwd=ROOT
    )
    with ZipFile(io.BytesIO(raw)) as source:
        return {name: source.read(name) for name in MANIFEST["files"]}


def seeded(clean: Tree, task: str) -> Tree:
    spec = TASKS[task]
    name, original = spec["file"], spec["original"].encode()
    if clean[name].count(original) != 1:
        raise ValueError(f"{task}: expected exactly one seed location")
    return {**clean, name: clean[name].replace(original, spec["seed"].encode())}


def materialize(root: Path, tree: Tree) -> None:
    for name, data in tree.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def make_patch(root: Path, base: Tree) -> bytes:
    materialize(root / "base", base)
    diff = subprocess.run(
        [*GIT, "diff", "--no-index", "--no-ext-diff", "--binary", "--no-renames",
         "--src-prefix=a/", "--dst-prefix=b/", "--", "base", "work"],
        cwd=root, capture_output=True,
    )
    if diff.returncode not in (0, 1):  # --no-index returns 1 for a difference.
        raise RuntimeError(diff.stderr.decode(errors="replace"))
    return diff.stdout


def grade(base: Tree, task: str, diff: bytes) -> Record:
    if diff:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            materialize(root, base)
            applied = subprocess.run(
                [*GIT, "apply", "-p2", "--whitespace=nowarn", "-"], input=diff, cwd=root, capture_output=True
            )
            files = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() or p.is_symlink()}
            if applied.returncode or files != set(base) or any((root / name).is_symlink() for name in base):
                return {"error": "invalid_patch"}
            base = {name: (root / name).read_bytes() for name in base}

    result = {}
    for group in SOLVED:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            materialize(root, base)
            hidden = root / "tests" / "test_hidden.py"
            hidden.parent.mkdir()
            hidden.write_text(GRADER, encoding="utf-8")
            try:
                check = subprocess.run(
                    [sys.executable, "-I", "-S", "-B", str(hidden), task, group],
                    cwd=root, capture_output=True, timeout=10,
                )
                result[group] = check.returncode == 0 and check.stdout.strip() == b"passed"
            except subprocess.TimeoutExpired:
                result[group] = False
    return result


def package(work: Path, issue: str) -> str:
    with tempfile.TemporaryDirectory() as data:
        settings = Settings.model_validate({
            "storage": {"data_dir": data}, "embedding": {"provider": "hashing"}, "tokens": {"tiktoken_mode": "off"}
        })
        # Settings.data_dir consults CONTEXT_GATEWAY_HOME even with explicit storage settings.
        env = {"CG_STORAGE__DATA_DIR": data, "CONTEXT_GATEWAY_HOME": data, "CG_TEST_CRASH_AFTER_FILES": "0"}
        with patch.dict(os.environ, env), closing(Services(settings, Path(data))) as svc:
            svc.projects.register(str(work), project_id="fixture")
            report = svc.index("fixture")
            vectors = svc.embeddings.vector_count(svc.scope("fixture"))
            if report.errors or report.indexed != len(MANIFEST["files"]) or not vectors:
                raise RuntimeError(f"incomplete fixture index: {report.errors} {report.warnings}")
            request = AssembleRequest(task=issue, profile="coding", strategy="fill", budget=4000)
            result = svc.assemble("fixture", request)
            if result.status != "ok" or not result.placed:
                raise RuntimeError(f"unusable package: {result.status}")
            return result.text


def telemetry(folder: Path, row: Record) -> None:
    try:
        log = json.loads((folder / "tools.json").read_text(encoding="utf-8"))
        if not isinstance(log, dict):
            raise ValueError("expected a tool log object")
    except (OSError, ValueError) as exc:
        row["tool_error"] = f"unknown tool use: {exc}"
        return
    calls = log.get("calls")
    if not isinstance(calls, list) or not all(isinstance(t, str) and t for t in calls):
        row["tool_error"] = "unknown tool use: expected a calls array of tool names"
    else:
        row["tools"] = calls
        if set(calls) - ALLOWED:
            row["tool_error"] = "forbidden tool"
    turns = log.get("turns")
    if turns is not None and (type(turns) is not int or turns < 0):
        row["turn_error"] = "invalid turns"
    else:
        row["turns"] = turns
    if log.get("usage_complete") is True:
        try:
            row["usage"] = read_usage(folder / "usage.jsonl")
        except (OSError, ValueError) as exc:
            row["usage_error"] = str(exc)


def attempt(base: Tree, task: str, arm: str, repeat: int, command: list[str], timeout: float, out: Path) -> Record:
    folder = out / f"{task}-{repeat}-{arm}"
    folder.mkdir()
    row: Record = {
        "id": folder.name, "task": task, "repeat": repeat, "arm": arm, "suite_sha256": SUITE_HASH,
        "status": "infra_error", "grade": None, "patch_sha256": None, "package_sha256": None,
        "tools": None, "turns": None, "usage": totals([]), "agent_s": None, "package_s": 0.0,
    }
    with tempfile.TemporaryDirectory() as tmp:
        root, work = Path(tmp), Path(tmp) / "work"
        materialize(work, base)
        issue = TASKS[task]["issue"]
        prompt = issue + "\nModify only existing source files. Use only native list, read, search, edit and test tools."
        if arm == "B":
            start = time.perf_counter()
            try:
                text = package(work, issue)
            except (GatewayError, OSError, sqlite3.Error, RuntimeError) as exc:
                row["error"] = f"package: {exc}"
                return row
            finally:
                row["package_s"] = time.perf_counter() - start
            row["package_sha256"] = sha256_text(text)
            prompt += "\n\n" + text
        (folder / "prompt.txt").write_bytes(prompt.encode())
        request = {
            "workdir": str(work), "prompt": prompt, "timeout_s": timeout,
            "tools_path": str(root / "tools.json"), "usage_path": str(root / "usage.jsonl"),
        }
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("CG_", "CONTEXT_GATEWAY_", "GIT_", "PYTHONPATH", "PYTHONHOME"))}
        env.update(CG_STORAGE__DATA_DIR=str(root / "data"), CONTEXT_GATEWAY_HOME=str(root / "data"),
                   PYTHONDONTWRITEBYTECODE="1")
        start = time.perf_counter()
        try:
            proc = subprocess.run(command, cwd=work, env=env, input=json.dumps(request).encode(),
                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout)
            if proc.returncode:
                row["error"] = f"adapter exit {proc.returncode}: {proc.stderr[-500:].decode(errors='replace')}"
        except subprocess.TimeoutExpired:
            row["status"] = "timeout"
        except OSError as exc:
            row["error"] = f"adapter: {exc}"
        row["agent_s"] = time.perf_counter() - start
        for name in ("tools.json", "usage.jsonl"):
            if (root / name).is_file():
                shutil.copyfile(root / name, folder / name)
        telemetry(folder, row)
        diff = make_patch(root, base)
    (folder / "patch.diff").write_bytes(diff)
    row["patch_sha256"] = sha256_bytes(diff)
    row["grade"] = grade(base, task, diff)
    if "error" not in row:
        if "tool_error" in row:
            row["status"] = "invalid"
        elif row["status"] != "timeout":
            row["status"] = "pass" if row["grade"] == SOLVED else "fail"
    return row


def arm_metrics(rows: list[Record]) -> Record:
    solved = sum(r["status"] == "pass" for r in rows)
    usage = totals([r["usage"] for r in rows])
    cost = usage["cost_usd"]
    times = sorted(r["agent_s"] for r in rows)
    turns = [r["turns"] for r in rows if r["turns"] is not None]
    return {
        "attempts": len(rows), "solved": solved, "failed": len(rows) - solved,
        "timeouts": sum(r["status"] == "timeout" for r in rows),
        "pass_rate": solved / len(rows) if rows else None,
        "median_final_turns": statistics.median(turns) if turns else None, "turns_reported": len(turns),
        "agent_p50_s": statistics.median(times) if times else None,
        "agent_p95_s": times[math.ceil(len(times) * .95) - 1] if times else None,
        "package_s": sum(r["package_s"] for r in rows), "usage": usage,
        "cost_per_attempt_usd": cost / len(rows) if cost is not None and rows else None,
        "cost_per_solve_usd": cost / solved if cost is not None and solved else None,
    }


def summarize(rows: list[Record]) -> Record:
    pairs: dict[tuple[str, int], dict[str, Record]] = defaultdict(dict)
    for row in rows:
        pair = pairs[row["task"], row["repeat"]]
        if row["arm"] in pair:
            raise ValueError("duplicate arm")
        pair[row["arm"]] = row
    counts = dict.fromkeys(("both", "A_only", "B_only", "neither", "invalid", "infra_error"), 0)
    eligible = []
    matched_turns = []
    for pair in pairs.values():
        if set(pair) != {"A", "B"}:
            raise ValueError("missing arm")
        excluded = {r["status"] for r in pair.values()} & {"infra_error", "invalid"}
        if excluded:
            for reason in excluded:
                counts[reason] += 1
            continue
        eligible.append(pair)
        solved = [k for k in "AB" if pair[k]["status"] == "pass"]
        if len(solved) == 2:
            counts["both"] += 1
            if all(r["turns"] is not None for r in pair.values()):
                matched_turns.append(pair)
        else:
            counts[f"{solved[0]}_only" if solved else "neither"] += 1
    n = len(eligible)
    return {
        "pairs": {"total": len(pairs), "eligible": n, "excluded": len(pairs) - n, **counts},
        "pass_rate_delta_pp": 100 * (counts["B_only"] - counts["A_only"]) / n if n else None,
        "joint_solves_with_turns": len(matched_turns),
        "joint_median_final_turns": {
            k: statistics.median(p[k]["turns"] for p in matched_turns) if matched_turns else None for k in "AB"
        },
        "arms": {arm: arm_metrics([p[arm] for p in eligible]) for arm in "AB"},
        "all_attempts": {"statuses": dict(Counter(r["status"] for r in rows)),
                         "usage": totals([r["usage"] for r in rows])},
    }


def schedule(seed: int, repeats: int) -> list[tuple[str, int, str]]:
    rng = random.Random(seed)
    return [(task, repeat, arm) for task in TASKS for repeat in range(1, repeats + 1) for arm in rng.sample("AB", 2)]


def run(out: Path, command: list[str], seed: int, repeats: int, timeout: float) -> Record:
    clean = archive()
    bases = {task: seeded(clean, task) for task in TASKS}
    controls = {}
    for task, base in bases.items():
        before, reference = grade(base, task, b""), grade(clean, task, b"")
        if before != {**SOLVED, "fail_to_pass": False} or reference != SOLVED:
            raise RuntimeError(f"{task}: invalid seed, grading controls or reference")
        controls[task] = {"seeded": before, "reference": reference}
    out.mkdir(parents=True)
    rows = []
    with (out / "attempts.jsonl").open("x", encoding="utf-8") as trace:
        for task, repeat, arm in schedule(seed, repeats):
            row = attempt(bases[task], task, arm, repeat, command, timeout, out)
            print(jdumps(row), file=trace, flush=True)
            rows.append(row)
    return {
        "version": MANIFEST["version"], "source_commit": MANIFEST["source_commit"], "suite_sha256": SUITE_HASH,
        "seed": seed, "repeats": repeats, "timeout_s": timeout, "command_sha256": sha256_text(jdumps(command)),
        "controls": controls, **summarize(rows),
    }


def replay(out: Path) -> Record:
    clean = archive()
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    expected = schedule(summary["seed"], summary["repeats"])
    lines = (out / "attempts.jsonl").read_text(encoding="utf-8").splitlines()
    results = []
    for (task, repeat, arm), line in zip(expected, lines, strict=True):
        row = json.loads(line)
        if row["id"] != f"{task}-{repeat}-{arm}" or row["suite_sha256"] != SUITE_HASH:
            raise ValueError("schedule, suite or grader changed")
        if row["patch_sha256"] is None:
            if row["status"] != "infra_error":
                raise ValueError(f"{row['id']}: missing patch")
            continue
        diff = (out / row["id"] / "patch.diff").read_bytes()
        if sha256_bytes(diff) != row["patch_sha256"]:
            raise ValueError(f"{row['id']}: patch changed")
        result = grade(seeded(clean, task), task, diff)
        results.append({"id": row["id"], "grade": result, "match": row["grade"] == result})
    return {"regraded": len(results), "skipped": len(lines) - len(results),
            "matched": sum(r["match"] for r in results), "results": results}


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    start = commands.add_parser("run")
    start.add_argument("--out", type=Path, required=True, help="new directory")
    start.add_argument("--seed", type=int, default=7)
    start.add_argument("--repeats", type=int, default=1)
    start.add_argument("--timeout", type=float, default=10)
    agents = start.add_mutually_exclusive_group(required=True)
    agents.add_argument("--scripted", choices=["oracle", "noop", "test-tamper", "timeout", "infra-error"])
    agents.add_argument("--adapter", nargs=argparse.REMAINDER, help="trusted command and args; must be last")
    commands.add_parser("replay").add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.action == "run":
        if args.repeats < 1 or not math.isfinite(args.timeout) or args.timeout <= 0 or args.adapter == []:
            cli.error("expected positive repeats and timeout and a nonempty command")
        command = args.adapter or [sys.executable, "-I", "-S", str(FIXTURES / "scripted.py"), args.scripted]
        result = run(args.out, command, args.seed, args.repeats, args.timeout)
        result["adapter"] = args.scripted or "external"
        name = "summary.json"
    else:
        result = replay(args.out)
        name = "replay.json"
    text = json.dumps(result, indent=2, allow_nan=False)
    (args.out / name).write_text(text + "\n", encoding="utf-8")
    print(text)
    if args.action == "replay" and result["matched"] != result["regraded"]:
        sys.exit("replay grade mismatch")


if __name__ == "__main__":
    main()

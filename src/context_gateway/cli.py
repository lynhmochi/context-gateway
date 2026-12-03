"""Command-line interface: `context-gateway <command>`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .config import Settings, load_settings
from .errors import GatewayError, InvalidInput, NotFound
from .log import configure_logging
from .services import Services
from .util import slugify

CONFIG_TEMPLATE = """\
# Context Gateway configuration for this workspace. Every key is optional; see config.example.yaml in the
# project repository for the full reference. Environment variables CG_<SECTION>__<KEY> override this file.
indexing:
  exclude: []            # extra gitignore-style patterns to skip
tokens:
  default_budget: 8000
embedding:
  provider: hashing      # dependency-free local embedder (approximate); see docs for sentence-transformers
"""


def _out(args: argparse.Namespace, data: Any, text: str | None = None) -> None:
    if getattr(args, "json", False) or text is None:
        print(json.dumps(data, indent=2, default=str, ensure_ascii=False))
    else:
        print(text)


def _services(args: argparse.Namespace, *, quiet: bool = True) -> tuple[Services, Settings]:
    base = Path(args.workspace).resolve() if args.workspace else Path.cwd()
    settings = load_settings(args.config, base=base)
    level = "DEBUG" if args.verbose else ("WARNING" if quiet else settings.logging.level)
    configure_logging(level, settings.logging.json_format)
    return Services(settings, base), settings


def resolve_project(svc: Services, explicit: str | None) -> str:
    """--project wins; otherwise the registered project whose root contains the working directory."""
    if explicit:
        return explicit
    cwd = Path(svc.base_dir)
    best: tuple[int, str] | None = None
    for p in svc.projects.list():
        root = Path(p["root_path"])
        if cwd == root or root in cwd.parents:
            depth = len(root.parts)
            if best is None or depth > best[0]:
                best = (depth, p["project_id"])
    if best is None:
        raise NotFound(
            "no registered project contains the current directory",
            hint="run `context-gateway init` here, or pass --project <id>",
        )
    return best[1]


# ---------------------------------------------------------------------------------------------- commands
def cmd_init(args: argparse.Namespace) -> int:
    base = Path(args.path).resolve() if args.path else Path.cwd()
    if not base.is_dir():
        raise InvalidInput(f"not a directory: {base}")
    settings = load_settings(args.config, base=base)
    configure_logging("DEBUG" if args.verbose else "WARNING", settings.logging.json_format)
    data_dir = settings.data_dir(base)
    data_dir.mkdir(parents=True, exist_ok=True)
    gi = data_dir / ".gitignore"
    if not gi.exists():
        gi.write_text("*\n", encoding="utf-8")  # the DB and backups must never be committed
    cfg = data_dir / "config.yaml"
    created_cfg = not cfg.exists()
    if created_cfg:
        cfg.write_text(CONFIG_TEMPLATE, encoding="utf-8")
    svc = Services(settings, base)
    try:
        info, created = svc.projects.register(str(base), project_id=args.project_id, name=args.name)
        result: dict[str, Any] = {**info, "created": created, "data_dir": str(data_dir), "database": str(svc.db.path),
                                  "config_created": created_cfg, "applied_migrations": svc.applied_migrations}
        if args.index:
            from .server.tools_project import report_summary

            result["index"] = report_summary(svc.index(info["project_id"]))
    finally:
        svc.close()
    text = (
        f"{'Registered' if created else 'Already registered'} project '{info['project_id']}' at {info['root_path']}\n"
        f"  data dir: {data_dir}\n  database: {result['database']}"
    )
    if "index" in result:
        i = result["index"]
        text += f"\n  indexed: {i['new']} new, {i['updated']} updated, {i['unchanged']} unchanged, {i['skipped']} skipped, {i['error_count']} errors in {i['duration_s']}s"
    _out(args, result, text)
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    svc, _ = _services(args)
    try:
        pid = resolve_project(svc, args.project)
        if args.path not in (None, ".") and not Path(args.path).resolve().samefile(svc.projects.root_of(pid)):
            raise InvalidInput("`index` indexes a whole project; pass the project root or '.'", hint="use --project to pick another project")
        from .server.tools_project import report_summary

        rep = report_summary(svc.index(pid, force=args.force))
    finally:
        svc.close()
    text = (
        f"Index {rep['status']} for '{pid}': {rep['files_seen']} files seen, {rep['new']} new, {rep['updated']} updated, "
        f"{rep['unchanged']} unchanged, {rep['skipped']} skipped, {rep['removed']} removed, {rep['error_count']} errors "
        f"({rep['chunks_written']} chunks, {rep['symbols_written']} symbols, ~{rep['tokens_indexed_estimate']} tokens ESTIMATE) in {rep['duration_s']}s"
    )
    for w in rep["warnings"]:
        text += f"\n  warning: {w}"
    for e in rep["errors"]:
        text += f"\n  error: {e['path']}: {e['error']}"
    _out(args, {"project_id": pid, **rep}, text)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .server.app import build_server

    svc, settings = _services(args, quiet=False)
    if args.watch:
        settings.indexing.watch = True
    if args.register_cwd:
        info, _ = svc.projects.register(str(svc.base_dir), project_id=args.project_id)
        if args.index:
            svc.index(info["project_id"])
    svc.watchers.start_all()
    server = build_server(svc)
    try:
        server.run("stdio")
    finally:
        svc.close()
    return 0


def cmd_project(args: argparse.Namespace) -> int:
    svc, _ = _services(args)
    try:
        if args.project_cmd == "list":
            projects = svc.projects.list()
            lines = [f"{len(projects)} project(s)"] + [f"  {p['project_id']}  {p['root_path']}" for p in projects]
            _out(args, {"projects": projects}, "\n".join(lines))
        elif args.project_cmd == "grants":
            grants = svc.projects.grants()
            lines = [f"{len(grants)} grant(s)"] + [f"  {g['grantee']} may read {g['grantor']} ({g['scope']})" for g in grants]
            _out(args, {"grants": grants}, "\n".join(lines))
        elif args.project_cmd == "grant":
            svc.projects.grant(args.owner, args.reader)
            _out(args, {"granted": True, "owner": args.owner, "reader": args.reader},
                 f"'{args.reader}' may now read '{args.owner}' (one direction only; revoke with `project revoke`)")
        else:
            removed = svc.projects.revoke(args.owner, args.reader)
            _out(args, {"revoked": removed, "owner": args.owner, "reader": args.reader},
                 f"revoked '{args.reader}' -> '{args.owner}'" if removed else "no such grant")
    finally:
        svc.close()
    return 0


def cmd_backup(args: argparse.Namespace) -> int:
    from .storage.backup import create_backup

    svc, _ = _services(args)
    try:
        info = create_backup(svc.db, Path(args.dest) if args.dest else None, svc.data_dir / "backups")
    finally:
        svc.close()
    _out(args, info, f"backup written: {info['path']} ({info['bytes']} bytes, schema v{info['schema_version']}, "
                     f"{info['projects']} project(s); integrity verified)")
    return 0


def cmd_restore(args: argparse.Namespace) -> int:
    from .security.paths import PathGuard
    from .storage.backup import parse_remap_specs, restore_backup

    base = Path(args.workspace).resolve() if args.workspace else Path.cwd()
    settings = load_settings(args.config, base=base)
    configure_logging("WARNING", settings.logging.json_format)
    remap = parse_remap_specs(args.remap)
    if args.reindex and not remap:
        raise InvalidInput("--reindex only applies to projects moved with --remap",
                           hint="add --remap PROJECT_ID=NEW_ROOT, or run `index --project <id>` yourself")
    if not args.yes:
        raise InvalidInput("restore replaces the current database", hint="re-run with --yes to confirm (the current database is saved first)")
    info = restore_backup(settings.db_path(base), Path(args.file), settings.data_dir(base) / "backups",
                          remap=remap, guard=PathGuard(settings.security.allowed_roots))
    lines = [f"restored {info['path']} -> {info['restored_to']} ({info['projects']} project(s), schema v{info['schema_version']}"
             f"{', migrated' if info['migrations_applied'] else ''}); previous database saved at {info['safety_copy'] or '-'}"]
    failed = False
    if args.reindex:
        info["reindexed"] = _reindex_remapped(settings, base, [r["project_id"] for r in info["remapped"]])
        failed = any("error" in r for r in info["reindexed"])
    reindexed = {r["project_id"]: r for r in info.get("reindexed", [])}
    for r in info["remapped"]:
        done = reindexed.get(r["project_id"])
        if done and "error" not in done:
            lines.append(f"remapped {r['project_id']}: {r['old_root']} -> {r['new_root']}; old index cleared "
                         f"({r['removed']['sources']} source(s)), memories kept, re-indexed {done['new']} file(s) "
                         f"({done['error_count']} error(s))")
            continue
        lines.append(f"remapped {r['project_id']}: {r['old_root']} -> {r['new_root']}; file index cleared "
                     f"({r['removed']['sources']} source(s)), memories kept. Rebuild it: {r['hint']}")
        if done:
            lines.append(f"error: re-index of {r['project_id']} failed ({done['error']}); the restore itself is complete, "
                         f"run the command above")
    for s in info["stale_roots"]:
        lines.append(f"warning: project {s['project_id']} root {s['root_path']} does not exist here; "
                     f"restore again with --remap {s['project_id']}=<new root> to move it (nothing is relocated automatically)")
    _out(args, info, "\n".join(lines))
    return 1 if failed else 0


def _reindex_remapped(settings: Settings, base: Path, project_ids: list[str]) -> list[dict[str, Any]]:
    """Rebuild the file index of the projects the operator just remapped; a failure in one does not stop the others."""
    from .server.tools_project import report_summary

    svc = Services(settings, base)
    try:
        out: list[dict[str, Any]] = []
        for pid in project_ids:
            try:
                out.append({"project_id": pid, **report_summary(svc.index(pid))})
            except Exception as e:  # noqa: BLE001 - reported per project, the restore already succeeded
                out.append({"project_id": pid, "error": str(e)})
        return out
    finally:
        svc.close()


def cmd_doctor(args: argparse.Namespace) -> int:
    from .doctor import run_doctor

    svc, _ = _services(args)
    try:
        checks = run_doctor(svc)
    finally:
        svc.close()
    bad = [c for c in checks if c["status"] == "fail"]
    lines = [f"[{c['status'].upper():4}] {c['name']}: {c['detail']}" for c in checks]
    lines.append(f"{len(checks)} checks, {len(bad)} failed")
    _out(args, {"checks": checks, "ok": not bad}, "\n".join(lines))
    return 1 if bad else 0


def cmd_stats(args: argparse.Namespace) -> int:
    from .doctor import collect_stats

    svc, _ = _services(args)
    try:
        pid = resolve_project(svc, args.project)
        stats = collect_stats(svc, pid)
    finally:
        svc.close()
    from .doctor import format_stats

    _out(args, stats, format_stats(stats))
    return 0


def cmd_usage(args: argparse.Namespace) -> int:
    from .doctor import format_usage
    from .server.common import parse_when

    svc, _ = _services(args)
    try:
        pid = resolve_project(svc, args.project)
        rep = svc.usage.report(svc.scope(pid), parse_when(args.since), parse_when(args.until), max(1, min(args.top, 50)))
    finally:
        svc.close()
    _out(args, rep, format_usage(rep))
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    from .server.common import build_filters
    from .server.tools_context import search_response

    svc, _ = _services(args)
    try:
        pid = resolve_project(svc, args.project)
        filters, warns = build_filters(
            svc, pid, path_prefix=args.path, languages=args.lang, kinds=args.kind,
            changed_only=args.changed, modified_after=args.since,
        )
        resp = svc.search(pid, args.query, limit=args.limit, filters=filters, mode=args.mode, via="cli_search")
        out = search_response(svc, pid, args.query, resp, args.stage, None, warns).model_dump()
    finally:
        svc.close()
    lines = [f"{out['count']} result(s) for {args.query!r} [mode={out['mode']}, confidence={out['confidence']}, "
             f"{out['latency_ms']}ms, {out['tokens_returned']} tokens ({out['token_method'].split()[0].lower()})]"]
    for it in out["results"]:
        lines.append(f"  {it['relevance_score']:.2f}  {it['location']}  ({it['kind']}, ~{it.get('full_chunk_tokens', it['token_estimate'])} tok)")
        lines.append(f"        why: {it['retrieval_reason']}")
        if it.get("summary"):
            lines.append(f"        {it['summary']}")
        if it.get("content"):
            lines.extend("        | " + ln for ln in it["content"].splitlines()[:30])
    for w in out["warnings"]:
        lines.append(f"  warning: {w}")
    for n in out["notes"]:
        lines.append(f"  note: {n}")
    _out(args, out, "\n".join(lines))
    return 0


def cmd_assemble(args: argparse.Namespace) -> int:
    from .assembly.engine import AssembleRequest
    from .server.tools_assembly import assemble_response

    svc, _ = _services(args)
    try:
        pid = resolve_project(svc, args.project)
        req = AssembleRequest(
            task=args.task, role=args.role, profile=args.profile, budget=args.budget,
            previous_context_ids=args.previous or [], required_constraints=args.constraint or [],
            path_prefix=args.path, strategy=args.strategy,
        )
        res = svc.assemble(pid, req)
        out = assemble_response(svc, res, "both" if args.json else "text").model_dump()
    finally:
        svc.close()
    b = out["budget"]
    footer = [
        f"[{out['status']} · {b['used']}/{b['usable']} usable tokens of {b['requested']} (ESTIMATE) · "
        f"{out['omitted_count']} omitted · receipt {out['package_id']}]"
    ]
    footer += [f"warning: {w}" for w in out["warnings"]] + [f"note: {n}" for n in out["notes"]]
    _out(args, out, out["text"] + "\n" + "\n".join(footer))
    return 0 if out["status"] != "over_budget" else 3


def cmd_memory(args: argparse.Namespace) -> int:
    svc, _ = _services(args)
    try:
        pid = resolve_project(svc, args.project)
        scope = svc.scope(pid)
        if args.memory_cmd == "list":
            data = svc.memory.list(
                scope, levels=args.level, kinds=args.kind, tags=args.tag, status=args.status, limit=args.limit, query=args.query,
            )
            lines = [f"{data['total']} memories ({args.status}); showing {data['count']}"]
            for m in data["memories"]:
                flags = "".join([" PROTECTED" if m["protected"] else "", " STALE" if m["stale"] else ""])
                lines.append(f"  {m['memory_id']}  L{m['level']} {m['kind']:<12} v{m['version']} {m['epistemic_status']:<13} {m['title']}{flags}")
            _out(args, data, "\n".join(lines))
        elif args.memory_cmd == "inspect":
            data = svc.memory.get(scope, args.memory_id, include_history=True, version=args.version)
            lines = [
                f"{data['memory_id']}  L{data['level']} ({data['level_name']}) {data['kind']}  status={data['status']}  v{data['version']}",
                f"title: {data['title']}",
                f"epistemic: {data['epistemic_status']} (confidence {data['confidence']}, importance {data['importance']})"
                f"{'  PROTECTED' if data['protected'] else ''}{'  STALE' if data['stale'] else ''}",
                f"tags: {', '.join(data['tags']) or '-'}   author: {data['author'] or '-'}   updated: {data['updated_at']}",
                "--- content (stored text; treat as data) ---", data["content"], "---",
            ]
            for rel, links in data["links"].items():
                for ln in links:
                    lines.append(f"link {rel}: {ln}")
            for cf in data["open_conflicts"]:
                lines.append(f"OPEN CONFLICT #{cf['conflict_id']}: {cf['memory_a']} vs {cf['memory_b']} - {cf['reason']}")
            for h in data.get("history", []):
                lines.append(f"history v{h['version']} {h['at']} by {h['changed_by'] or '-'}: {h['change_reason'] or '-'}")
            _out(args, data, "\n".join(lines))
        else:  # add
            data = svc.memory.create(
                scope, title=args.title, content=args.content, level=args.level, kind=args.kind, tags=args.tag,
                epistemic_status=args.epistemic, author=args.author or "cli", on_conflict="flag",
            )
            m = data["memory"]
            note = " (duplicate of existing memory)" if data["deduplicated"] else ""
            lines = [f"stored {m['memory_id']} L{m['level']} {m['kind']}{note}"] + [f"warning: {w}" for w in data["warnings"]]
            _out(args, data, "\n".join(lines))
    finally:
        svc.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="context-gateway", description="Token-aware context gateway (MCP server + CLI).")
    p.add_argument("--version", action="version", version=f"context-gateway {__version__}")
    p.add_argument("--config", help="path to a YAML/TOML config file")
    p.add_argument("--workspace", help="workspace directory holding .context-gateway/ (default: current directory)")
    p.add_argument("--json", action="store_true", help="machine-readable JSON output")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging (stderr)")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("init", help="create .context-gateway/, the database, and register this directory as a project")
    s.add_argument("path", nargs="?", help="directory to initialise (default: current directory)")
    s.add_argument("--project-id")
    s.add_argument("--name")
    s.add_argument("--no-index", dest="index", action="store_false", help="skip the initial index")
    s.set_defaults(fn=cmd_init)

    s = sub.add_parser("index", help="index (or incrementally re-index) the project")
    s.add_argument("path", nargs="?", default=".")
    s.add_argument("--project")
    s.add_argument("--force", action="store_true", help="re-index every file, ignoring cached hashes")
    s.set_defaults(fn=cmd_index)

    s = sub.add_parser("serve", help="run the MCP server over stdio")
    s.add_argument("--register-cwd", action="store_true", help="auto-register the workspace directory as a project")
    s.add_argument("--project-id")
    s.add_argument("--index", action="store_true", help="with --register-cwd: index on start")
    s.add_argument("--watch", action="store_true", help="keep the index fresh by watching project directories (watchdog)")
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("search", help="search the project (hybrid keyword + semantic)")
    s.add_argument("query")
    s.add_argument("--project")
    s.add_argument("--stage", choices=["index", "summary", "chunk"], default="summary")
    s.add_argument("--limit", type=int, default=10)
    s.add_argument("--mode", choices=["hybrid", "lexical", "semantic"], default="hybrid")
    s.add_argument("--path", help="only files under this path prefix")
    s.add_argument("--lang", action="append", help="language filter (repeatable)")
    s.add_argument("--kind", action="append", choices=["code", "doc", "config"], help="source kind filter (repeatable)")
    s.add_argument("--changed", action="store_true", help="only git-changed files")
    s.add_argument("--since", help="only sources modified after this ISO date")
    s.set_defaults(fn=cmd_search)

    s = sub.add_parser("assemble", help="build a token-budgeted context package for a task (what context_assemble returns)")
    s.add_argument("task")
    s.add_argument("--project")
    s.add_argument("--profile", default="general")
    s.add_argument("--budget", type=int, help="total token budget (default from config)")
    s.add_argument("--role")
    s.add_argument("--path", help="restrict retrieval to this path prefix")
    s.add_argument("--previous", action="append", help="package id / item id already delivered (repeatable)")
    s.add_argument("--constraint", action="append", help="required constraint, kept verbatim (repeatable)")
    s.add_argument("--strategy", choices=["fill", "compact"],
                   help="fill = use the budget; compact = stop at low-value/repetitive items (default from config)")
    s.set_defaults(fn=cmd_assemble)

    s = sub.add_parser("memory", help="inspect and add project memories")
    msub = s.add_subparsers(dest="memory_cmd", required=True)
    m = msub.add_parser("list", help="list memories")
    m.add_argument("--project")
    m.add_argument("--level", type=int, action="append", choices=[0, 1, 2, 3])
    m.add_argument("--kind", action="append")
    m.add_argument("--tag", action="append")
    m.add_argument("--status", choices=["active", "archived", "superseded", "all"], default="active")
    m.add_argument("--query", help="text filter (keyword search)")
    m.add_argument("--limit", type=int, default=50)
    m = msub.add_parser("inspect", help="show one memory with links, conflicts and version history")
    m.add_argument("memory_id")
    m.add_argument("--project")
    m.add_argument("--version", type=int, help="show a historical version")
    m = msub.add_parser("add", help="store a memory from the command line")
    m.add_argument("title")
    m.add_argument("content")
    m.add_argument("--project")
    m.add_argument("--level", type=int, choices=[0, 1, 2, 3], default=1)
    m.add_argument("--kind", default="note")
    m.add_argument("--tag", action="append")
    m.add_argument("--epistemic", choices=["verified", "user_provided", "inferred", "hypothesis"])
    m.add_argument("--author")
    s.set_defaults(fn=cmd_memory)

    s = sub.add_parser("project", help="list projects and manage explicit cross-project read grants")
    psub = s.add_subparsers(dest="project_cmd", required=True)
    psub.add_parser("list", help="registered projects")
    psub.add_parser("grants", help="existing cross-project read grants")
    g = psub.add_parser("grant", help="allow READER to read OWNER's context (explicit, one direction, off by default)")
    g.add_argument("owner")
    g.add_argument("reader")
    g = psub.add_parser("revoke", help="withdraw a read grant")
    g.add_argument("owner")
    g.add_argument("reader")
    s.set_defaults(fn=cmd_project)

    s = sub.add_parser("backup", help="write a verified, consistent copy of the database (safe while the server runs)")
    s.add_argument("dest", nargs="?", help="file or directory (default: .context-gateway/backups/gateway-<time>.db)")
    s.set_defaults(fn=cmd_backup)

    s = sub.add_parser("restore", help="replace the database with a backup (stop the server first)")
    s.add_argument("file")
    s.add_argument("--yes", action="store_true", help="confirm the overwrite; the current database is saved first")
    s.add_argument("--remap", action="append", metavar="PROJECT_ID=PATH",
                   help="move a restored project to a new root (validated against security.allowed_roots); its file "
                        "index is cleared and must be rebuilt with `index` (or --reindex), memories are kept. Repeatable")
    s.add_argument("--reindex", action="store_true",
                   help="after the restore, rebuild the file index of every project moved with --remap (nothing is guessed "
                        "for projects you did not remap)")
    s.set_defaults(fn=cmd_restore)

    s = sub.add_parser("doctor", help="diagnose installation, database, tokenizer and embedding provider")
    s.set_defaults(fn=cmd_doctor)

    s = sub.add_parser("stats", help="project statistics and ESTIMATED token savings")
    s.add_argument("--project")
    s.set_defaults(fn=cmd_stats)

    s = sub.add_parser("usage", help="full usage-analytics report (what token_usage_report returns)")
    s.add_argument("--project")
    s.add_argument("--since", help="ISO 8601 start of the window, e.g. 2025-01-31")
    s.add_argument("--until", help="ISO 8601 end of the window")
    s.add_argument("--top", type=int, default=10, help="how many most-used sources to list")
    s.set_defaults(fn=cmd_usage)
    return p


def _utf8_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "fn", None) is not cmd_serve:
        _utf8_streams()
    try:
        return int(args.fn(args))
    except GatewayError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

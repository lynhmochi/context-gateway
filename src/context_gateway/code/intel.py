"""Code intelligence over the index: symbol lookup, references, related files, repository map.

Honest scope: everything here is derived from the gateway's own index (AST, tree-sitter or regex extraction)
plus text matching. Reference finding is LEXICAL by default: it cannot distinguish two unrelated symbols that share
a name. With `code.lsp = "pylsp"` and a position (path + line), Python references are resolved semantically by a
local language server (code/lsp.py); results are still limited to indexed files under the project root."""

from __future__ import annotations

import posixpath
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..config import Settings
from ..errors import GatewayError, InvalidInput, NotFound
from ..security.untrusted import detect_injection, wrap_untrusted
from ..storage.scope import ProjectScope
from ..tokens.counter import TokenCounter
from ..util import sha256_bytes, split_identifier
from . import jsrefs, pyrefs
from .lsp import LspAdapter, NullLspAdapter, utf16_to_index
from .pyrefs import AnalysisCache, FileAnalysis, Selected
from .pyrefs import select as select_python_occurrences
from .source import SourceReader, decode_bytes

_IDENT = re.compile(r"^[A-Za-z_$][A-Za-z0-9_$]*$")
_IMPORT_LINE = re.compile(r"^\s*(?:from\s+\S+\s+import\b|import\b|(?:const|let|var)\s+.*=\s*require\(|use\s|using\s|#include\b|require\b)")
_COMMENT_LINE = re.compile(r"^\s*(?:#|//|\*|/\*|--|\"\"\"|''')")
_KIND_RANK = {"class": 0, "interface": 0, "struct": 0, "enum": 0, "trait": 0, "function": 1, "method": 1, "type": 2}
_TEST_RE = re.compile(r"(^|/)(tests?|__tests__|spec)/|(^|/)test_[^/]+$|_test\.[a-z]+$|\.(test|spec)\.[a-z]+$", re.I)


def _like_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _prefix_clause(prefix: str | None, params: dict[str, Any], col: str = "s.path") -> str:
    if not prefix:
        return ""
    p = prefix.replace("\\", "/").lstrip("./").rstrip("/")
    params["pp_exact"] = p
    params["pp_like"] = _like_escape(p) + "/%"
    return f" AND ({col} = :pp_exact OR {col} LIKE :pp_like ESCAPE '\\')"


def is_test_path(path: str) -> bool:
    return bool(_TEST_RE.search(path))


_LEXICAL_METHOD = ("lexical (text-based word-boundary match over indexed chunks; not semantic: same-named unrelated "
                   "symbols are not distinguished)")
_SYNTAX_PARTS = {
    "python": ("python", "Python files are re-read and tokenized so strings and comments are typed separately and "
               "parameters, keyword arguments, function-local shadows and import-path parts are filtered (attribute "
               "accesses are always kept)"),
    "js": ("javascript/typescript", "JavaScript/TypeScript files are re-read and parsed with tree-sitter so strings, "
           "template/JSX text and comments are typed separately and parameters, function-local shadows, object-literal keys "
           "and JSX attribute names are filtered (member accesses are always kept)"),
}
_SYNTAX_TAIL = ("with counts in `filtered`; not type inference: same-named members of different classes are not "
                "distinguished)")


def _syntax_method(groups: list[str]) -> str:
    return (f"lexical + {' and '.join(_SYNTAX_PARTS[g][0] for g in groups)} syntax (word match over indexed chunks; "
            f"{'; '.join(_SYNTAX_PARTS[g][1] for g in groups)} {_SYNTAX_TAIL}")
_REF_ORDER = {"definition": 0, "import": 1, "call": 2, "reference": 3, "string": 4, "comment": 5}


def _group_of(language: str | None) -> str | None:
    """Syntax-analysis group of an index language: "python", "js" (JS and TS share one name space) or None."""
    if language == "python":
        return "python"
    if language in ("javascript", "typescript") and jsrefs.available():
        return "js"
    return None
_CANDIDATE_CHUNKS = 400  # chunk rows scanned per reference lookup
_DEF_SCAN_LINES = 20  # lines after a definition's first (decorator) line searched for its `def`/`class` keyword


def _word_re(symbol: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![\w$]){re.escape(symbol)}(?![\w$])")


def _norm_prefix(prefix: str | None) -> str:
    return (prefix or "").replace("\\", "/").lstrip("./").rstrip("/")


def _ref_type(text: str, is_definition: bool, call_re: re.Pattern[str]) -> str:
    if is_definition:
        return "definition"
    if _IMPORT_LINE.match(text):
        return "import"
    if _COMMENT_LINE.match(text):
        return "comment"
    if call_re.search(text):
        return "call"
    return "reference"


def _references_out(symbol: str, refs: list[dict[str, Any]], limit: int, method: str, note: str) -> dict[str, Any]:
    refs.sort(key=lambda x: (_REF_ORDER[x["type"]], x["is_test"], x["path"], x["line"], x.get("column", 0)))
    by_type: dict[str, int] = defaultdict(int)
    for x in refs:
        by_type[x["type"]] += 1
    return {
        "symbol": symbol, "references": refs[:limit], "total": len(refs), "returned": min(len(refs), limit),
        "truncated": len(refs) > limit, "by_type": dict(by_type), "files": sorted({x["path"] for x in refs})[:100],
        "method": method, "note": note,
    }


class CodeIntel:
    def __init__(self, settings: Settings, tokens: TokenCounter, reader: SourceReader, lsp: LspAdapter | None = None):
        self.settings = settings
        self.tokens = tokens
        self.reader = reader
        self.lsp: LspAdapter = lsp or NullLspAdapter()
        self._syntax_cache = AnalysisCache()

    # ------------------------------------------------------------------ symbols
    def symbol_lookup(
        self,
        scope: ProjectScope,
        root: Path,
        name: str,
        *,
        kind: str | None = None,
        path_prefix: str | None = None,
        language: str | None = None,
        include_body: bool = False,
        limit: int = 10,
        max_body_tokens: int = 800,
    ) -> dict[str, Any]:
        name = (name or "").strip()
        if not name or len(name) > 200:
            raise InvalidInput("name must be a non-empty symbol name (<= 200 chars)")
        limit = max(1, min(limit, 50))
        params: dict[str, Any] = {}
        filt = _prefix_clause(path_prefix, params)
        if kind:
            filt += " AND y.kind = :kind"
            params["kind"] = kind.lower()
        if language:
            filt += " AND y.language = :lang"
            params["lang"] = language.lower()
        cols = (
            "y.id AS yid, y.name, y.qualified_name, y.kind, y.start_line, y.end_line, y.signature, y.parent, y.doc, "
            "y.language, y.source_id, s.path"
        )
        base = f"SELECT {cols} FROM symbols y JOIN sources s ON s.id = y.source_id AND s.project_id = y.project_id WHERE y.project_id = :project_id"
        found: dict[int, tuple[float, str, Any]] = {}  # yid -> (rank, match, row)

        def add(rows, rank: float, match: str) -> None:
            for r in rows:
                found.setdefault(int(r["yid"]), (rank, match, r))

        last = name.split(".")[-1]
        add(scope.query(f"{base}{filt} AND (y.name = :n COLLATE NOCASE OR y.qualified_name = :q COLLATE NOCASE) LIMIT 200",
                        {**params, "n": last, "q": name}), 0, "exact")
        if len(found) < limit:
            add(scope.query(f"{base}{filt} AND y.name LIKE :pre ESCAPE '\\' LIMIT 100", {**params, "pre": _like_escape(last) + "%"}), 1, "prefix")
        if len(found) < limit:
            add(scope.query(f"{base}{filt} AND y.name LIKE :con ESCAPE '\\' LIMIT 100", {**params, "con": "%" + _like_escape(last) + "%"}), 2, "contains")
        qparts = set(split_identifier(last))
        if len(found) < limit and qparts:
            like_parts = " OR ".join(f"y.name LIKE :p{i} ESCAPE '\\'" for i in range(len(qparts)))
            pparams = {f"p{i}": "%" + _like_escape(p) + "%" for i, p in enumerate(sorted(qparts))}
            for r in scope.query(f"{base}{filt} AND ({like_parts}) LIMIT 300", {**params, **pparams}):
                parts = set(split_identifier(r["name"]))
                overlap = len(qparts & parts)
                if overlap / len(qparts) >= 0.5 and int(r["yid"]) not in found:
                    found[int(r["yid"])] = (3 - overlap / len(qparts | parts), "fuzzy", r)  # better overlap sorts first

        ordered = sorted(found.values(), key=lambda t: (t[0], _KIND_RANK.get(t[2]["kind"], 3), t[2]["path"], t[2]["start_line"]))
        total = len(ordered)
        results = []
        for rank, match, r in ordered[:limit]:
            entry: dict[str, Any] = {
                "name": r["name"], "qualified_name": r["qualified_name"], "kind": r["kind"], "match": match,
                "path": r["path"], "start_line": r["start_line"], "end_line": r["end_line"],
                "location": f"{r['path']}:{r['start_line']}-{r['end_line']}", "language": r["language"],
                "signature": r["signature"], "parent": r["parent"],
                "doc": (r["doc"] or "").strip().splitlines()[0][:200] if r["doc"] else None,
            }
            ref = scope.scalar(
                "SELECT ref FROM chunks WHERE project_id = :project_id AND source_id = :sid AND start_line <= :a AND end_line >= :a ORDER BY ordinal LIMIT 1",
                {"sid": r["source_id"], "a": r["start_line"]},
            )
            if ref:
                entry["item_id"] = ref
            if include_body:
                sl = self.reader.read_lines(scope, root, r["path"], r["start_line"], r["end_line"], max_tokens=max_body_tokens)
                body = sl.content
                if self.settings.security.wrap_untrusted:
                    body = wrap_untrusted(body, item_id=entry.get("item_id", r["qualified_name"]), source=entry["location"],
                                          kind="code", suspicious=bool(detect_injection(sl.content)))
                entry.update({"body": body, "body_tokens": sl.token_count, "freshness": sl.freshness})
                if sl.truncated:
                    entry["body_truncated"] = True
            results.append(entry)
        return {
            "query": name, "results": results, "total_matches": total, "returned": len(results),
            "truncated": total > len(results),
            "note": "" if results else "no indexed declaration matched; extraction coverage depends on the language and installed grammars",
        }

    # ------------------------------------------------------------------ references
    def find_references(
        self,
        scope: ProjectScope,
        symbol: str,
        *,
        path_prefix: str | None = None,
        limit: int = 50,
        include_tests: bool = True,
        root: Path | None = None,
        path: str | None = None,
        line: int | None = None,
        column: int | None = None,
        include_unrelated: bool = False,
    ) -> dict[str, Any]:
        symbol_parts = (symbol or "").strip().split(".")
        symbol = symbol_parts[-1]
        qualifier = symbol_parts[-2] if len(symbol_parts) > 1 else None
        if not _IDENT.match(symbol):
            raise InvalidInput("symbol must be an identifier (letters, digits, _ or $)")
        limit = max(1, min(limit, 500))
        fallback_reason = None
        defs: list[Any] | None = None
        if path is not None or line is not None or column is not None:
            if path is None or line is None or root is None:
                raise InvalidInput("position-based lookup needs path and line (column is optional)")
            result, fallback_reason = self._lsp_references(
                scope, root, symbol, path, line, column, path_prefix=path_prefix, limit=limit,
                include_tests=include_tests,
            )
            if result is not None:
                return result
        elif root is not None and not include_unrelated:
            defs = self._definitions(scope, symbol)
            pos, fallback_reason = self._unique_definition_position(root, symbol, qualifier, defs)
            if pos is not None:
                result, fallback_reason = self._lsp_references(
                    scope, root, symbol, pos[0], pos[1], pos[2], path_prefix=path_prefix, limit=limit,
                    include_tests=include_tests,
                )
                if result is not None and (result["references"] or path_prefix):
                    result["position_source"] = f"unique indexed definition ({pos[0]}:{pos[1]})"
                    return result
                if result is not None:
                    fallback_reason = "the language server returned nothing for the indexed definition"
        params: dict[str, Any] = {}
        filt = _prefix_clause(path_prefix, params)
        pattern = _word_re(symbol)
        call_re = re.compile(rf"(?<![\w$]){re.escape(symbol)}\s*\(")
        chunk_rows = scope.query(
            "SELECT c.start_line, c.content, s.path, s.language, s.content_hash, s.mtime_ns, s.size "
            "FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
            "JOIN sources s ON s.id = c.source_id AND s.project_id = c.project_id "
            f"WHERE chunks_fts MATCH :q AND c.project_id = :project_id{filt} ORDER BY s.path, c.start_line LIMIT {_CANDIDATE_CHUNKS}",
            {"q": f'"{symbol}"', **params},
        )
        if defs is None:
            defs = self._definitions(scope, symbol)
        def_lines = {(d["path"], int(d["start_line"])) for d in defs}
        # per syntax-analysis group ("python", "js"): are there indexed definitions of the symbol, and is one a class member
        group_defs: dict[str, list[Any]] = {"python": [], "js": []}
        for d in defs:
            g = _group_of(d["language"])
            if g:
                group_defs[g].append(d)
        known = {g: bool(ds) for g, ds in group_defs.items()}  # without an indexed definition nothing can be called unrelated
        member_def = {g: any(d["parent"] or d["kind"] == "method" for d in ds) for g, ds in group_defs.items()}
        by_path: dict[str, list[Any]] = defaultdict(list)
        for r in chunk_rows:
            if include_tests or not is_test_path(r["path"]):
                by_path[r["path"]].append(r)
        loaded: dict[str, tuple[str, FileAnalysis, str] | None] = {}
        attempted: dict[str, int] = defaultdict(int)
        if root is not None:
            for rel_path, rows in by_path.items():
                g = _group_of(rows[0]["language"])
                if g:
                    attempted[g] += 1
                    loaded[rel_path] = self._load_analysis(root, rows[0], g)
                    got_members = getattr(loaded[rel_path][1], "members", ()) if loaded[rel_path] else ()
                    if symbol in got_members:
                        member_def[g] = True  # declared as a member (`this.x = …`, class field, object method) in a candidate file
        refs: list[dict[str, Any]] = []
        filtered: dict[str, int] = defaultdict(int)
        analysed: dict[str, int] = defaultdict(int)
        for rel_path, rows in by_path.items():
            got = loaded.get(rel_path)
            if got is not None:
                g, analysis, text = got
                result = self._select_refs(
                    rel_path, analysis, text, symbol, def_lines={ln for (p, ln) in def_lines if p == rel_path},
                    known=known[g], member_def=member_def[g], keep_all=include_unrelated,
                )
                if result is not None:
                    refs.extend(result[0])
                    for reason, n in result[1].items():
                        filtered[reason] += n
                    analysed[g] += 1
                    continue
            seen: set[int] = set()
            for r in rows:
                for i, text in enumerate(r["content"].split("\n")):
                    ln = int(r["start_line"]) + i
                    if ln in seen or not pattern.search(text):
                        continue
                    seen.add(ln)
                    refs.append({"path": rel_path, "line": ln, "type": _ref_type(text, (rel_path, ln) in def_lines, call_re),
                                 "text": text.strip()[:200], "is_test": is_test_path(rel_path)})
        used = [g for g in ("python", "js") if analysed[g]]
        out = _references_out(symbol, refs, limit, _syntax_method(used) if used else _LEXICAL_METHOD,
                              "" if refs else "no references found in the indexed sources")
        if used:
            out["filtered"] = dict(filtered)
            out["syntax_analysis"] = {}
            for g in ("python", "js"):
                if attempted[g]:
                    out["syntax_analysis"][f"{g}_files_analysed"] = analysed[g]
                    out["syntax_analysis"][f"{g}_files_regex_fallback"] = attempted[g] - analysed[g]
        if len(chunk_rows) >= _CANDIDATE_CHUNKS:
            out["note"] = (f"candidate limit reached ({_CANDIDATE_CHUNKS} chunks, ordered by path): later files were not "
                           f"scanned; narrow with path_prefix. {out['note']}").strip()
        if fallback_reason:
            out["lsp_fallback_reason"] = fallback_reason
            out["note"] = (f"language server not used ({fallback_reason}); lexical results may include unrelated "
                           f"same-named symbols. {out['note']}").strip()
        return out

    def _definitions(self, scope: ProjectScope, symbol: str) -> list[Any]:
        return scope.query(
            "SELECT s.path, s.language, y.start_line, y.kind, y.parent FROM symbols y "
            "JOIN sources s ON s.id = y.source_id AND s.project_id = y.project_id "
            "WHERE y.project_id = :project_id AND y.name = :n",
            {"n": symbol},
        )

    def _definition_lines(self, scope: ProjectScope, symbol: str) -> set[tuple[str, int]]:
        return {(r["path"], int(r["start_line"])) for r in self._definitions(scope, symbol)}

    def _unique_definition_position(
        self, root: Path, symbol: str, qualifier: str | None, defs: list[Any],
    ) -> tuple[tuple[str, int, int] | None, str | None]:
        """(path, line, column) of the one indexed Python definition of `symbol`, or (None, reason-or-None).

        Only an unambiguous definition is used: a guess between same-named definitions would make the language server
        answer for the wrong symbol. `qualifier` is the part before the last dot of "Class.name" / "module.name"."""
        if self.lsp.unavailable_reason() is not None:
            return None, (self.lsp.unavailable_reason() if self.lsp.name != "none" else None)
        if "python" not in self.lsp.languages:
            return None, None
        cands = [d for d in defs if d["language"] == "python"]
        if not cands:
            return None, None
        if qualifier:
            def matches(d: Any) -> bool:
                if d["parent"]:
                    return str(d["parent"]).split(".")[-1] == qualifier
                stem = posixpath.basename(d["path"]).rsplit(".", 1)[0]
                return stem == qualifier or (stem == "__init__" and posixpath.basename(posixpath.dirname(d["path"])) == qualifier)
            cands = [d for d in cands if matches(d)]
            if not cands:
                return None, f"no indexed Python definition of {qualifier}.{symbol}"
        if len(cands) > 1:
            where = ", ".join(f"{d['path']}:{d['start_line']}" for d in sorted(cands, key=lambda d: (d["path"], d["start_line"]))[:4])
            more = f" and {len(cands) - 4} more" if len(cands) > 4 else ""
            return None, (f"{len(cands)} indexed Python definitions of {symbol!r} ({where}{more}); pass path and line, "
                          "or qualify the symbol as Class.name, to use the language server")
        d = cands[0]
        try:
            text = self.reader.guard.resolve_in_project(root, d["path"]).read_text(encoding="utf-8", errors="replace")
        except (OSError, GatewayError):
            return None, f"cannot read {d['path']} to locate the definition"
        lines = text.splitlines()
        first = int(d["start_line"])
        named = re.escape(symbol)
        for rx in (re.compile(rf"^\s*(?:async\s+def|def|class)\s+({named})\b"), re.compile(rf"^\s*({named})\s*(?::[^=]*)?=")):
            for i in range(first - 1, min(len(lines), first - 1 + _DEF_SCAN_LINES)):
                m = rx.match(lines[i])
                if m:
                    return (d["path"], i + 1, m.start(1) + 1), None
        return None, f"the definition of {symbol!r} moved since {d['path']} was indexed; re-index the project"

    def _index_epoch(self, scope: ProjectScope) -> str:
        """Changes whenever an indexed Python file is added, removed or re-indexed: a warm server is then restarted."""
        row = scope.query_one(
            "SELECT COUNT(*) AS c, MAX(indexed_at) AS m, SUM(size) AS s FROM sources "
            "WHERE project_id = :project_id AND language = 'python' AND status = 'indexed'"
        )
        return f"{row['c']}:{row['m']}:{row['s']}" if row else "0"

    def _load_analysis(self, root: Path, row: Any, group: str) -> tuple[str, FileAnalysis, str] | None:
        """(group, syntax analysis, text) of one indexed Python or JS/TS file read from disk, or None to use the chunk-regex
        path (file unreadable/missing, syntax errors, no grammar). A changed file is never served a stale analysis: the
        cache key is the hash of the bytes just read (not the indexed hash: a same-size edit with a restored mtime still
        looks fresh by metadata)."""
        rel = row["path"]
        try:
            state, data = self.reader.freshness(root, row)
            if state == "missing":
                return None
            if data is None:
                data = self.reader.guard.resolve_in_project(root, rel).read_bytes()
        except (OSError, GatewayError):
            return None
        text = decode_bytes(data)
        digest = sha256_bytes(data)
        if group == "python":
            analysis = self._syntax_cache.get(f"py:{digest}", lambda: pyrefs.analyze(text))
        else:
            dialect = jsrefs.dialect_for(rel)
            analysis = self._syntax_cache.get(f"{dialect}:{digest}", lambda: jsrefs.analyze(text, dialect))
        return (group, analysis, text) if analysis is not None else None

    def _select_refs(
        self, rel: str, analysis: FileAnalysis, text: str, symbol: str, *, def_lines: set[int], known: bool, member_def: bool,
        keep_all: bool,
    ) -> tuple[list[dict[str, Any]], dict[str, int]] | None:
        """References to `symbol` in one analysed file, or None when redaction moved line numbers (use the chunk path)."""
        kept, dropped = select_python_occurrences(
            analysis, symbol, def_lines=def_lines, known=known, has_member_def=member_def, keep_all=keep_all,
        )
        if not kept:
            return [], dropped
        if self.settings.security.redact_secrets:
            red = self.reader.secrets.redact(text)
            if red.count and red.text.count("\n") != text.count("\n"):
                return None  # redaction moved line numbers; the indexed (already redacted) chunks are the safe source
            text = red.text
        lines = text.replace("\r\n", "\n").split("\n")
        best: dict[int, Selected] = {}
        for sel in kept:
            cur = best.get(sel.line)
            if cur is None or (_REF_ORDER[sel.type], sel.col) < (_REF_ORDER[cur.type], cur.col):
                best[sel.line] = sel
        tests = is_test_path(rel)
        refs = [
            {"path": rel, "line": ln, "column": sel.col, "type": sel.type,
             "text": (lines[ln - 1] if 0 < ln <= len(lines) else "").strip()[:200], "is_test": tests}
            for ln, sel in sorted(best.items())
        ]
        return refs, dropped

    def _lsp_references(
        self, scope: ProjectScope, root: Path, symbol: str, path: str, line: int, column: int | None, *,
        path_prefix: str | None, limit: int, include_tests: bool,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Semantic references through the configured language server, or (None, reason) to fall back to lexical."""
        row = self.reader.source_row(scope, root, path)  # NotFound unless an indexed (non-excluded) file
        rel = row["path"]
        abs_path = self.reader.guard.resolve_in_project(root, rel)
        try:
            lines = abs_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            raise NotFound(f"cannot read {rel!r}: {exc}") from exc
        if not 1 <= line <= len(lines):
            raise InvalidInput(f"line {line} is outside {rel!r} (1-{len(lines)})")
        word = _word_re(symbol)
        if column is None:
            m = word.search(lines[line - 1])
            if m is None:
                raise InvalidInput(f"{symbol!r} does not occur on line {line} of {rel!r}",
                                   hint="pass the line of a definition or use of the symbol, or omit path/line")
            column = m.start() + 1
        elif not any(m.start() < column <= m.end() for m in word.finditer(lines[line - 1])):
            raise InvalidInput(f"column {column} on line {line} of {rel!r} is not on {symbol!r}")
        reason = self.lsp.unavailable_reason()
        if reason:
            return None, reason
        if row["language"] not in self.lsp.languages:
            return None, f"{self.lsp.name} does not handle {row['language'] or 'this file type'} files"
        try:
            self.lsp.refresh(root, self._index_epoch(scope))
            locations = self.lsp.references(root, abs_path, line, column)
        except Exception as exc:  # the language server is an enhancement; never fail the lookup because of it
            return None, f"{self.lsp.name} failed: {exc}"
        root_resolved = root.resolve()
        prefix = _norm_prefix(path_prefix)
        defs = self._definition_lines(scope, symbol)
        call_re = re.compile(rf"(?<![\w$]){re.escape(symbol)}\s*\(")
        indexed: dict[str, bool] = {rel: True}
        texts: dict[str, list[str]] = {rel: lines}
        dropped = {"outside_root": 0, "not_indexed": 0}
        refs: list[dict[str, Any]] = []
        seen: set[tuple[str, int, int]] = set()
        for loc in locations:
            try:
                resolved = Path(loc.path).resolve()
            except (OSError, RuntimeError):
                dropped["outside_root"] += 1
                continue
            if not resolved.is_relative_to(root_resolved):
                dropped["outside_root"] += 1
                continue
            loc_rel = resolved.relative_to(root_resolved).as_posix()
            if loc_rel not in indexed:
                indexed[loc_rel] = scope.query_one(
                    "SELECT 1 FROM sources WHERE project_id = :project_id AND path = :p AND status = 'indexed'",
                    {"p": loc_rel},
                ) is not None
            if not indexed[loc_rel]:  # excluded, ignored, sensitive, generated or not yet indexed
                dropped["not_indexed"] += 1
                continue
            key = (loc_rel, loc.line, loc.column)
            if key in seen or (prefix and loc_rel != prefix and not loc_rel.startswith(prefix + "/")):
                continue
            if not include_tests and is_test_path(loc_rel):
                continue
            seen.add(key)
            if loc_rel not in texts:
                try:
                    texts[loc_rel] = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
                except OSError:
                    texts[loc_rel] = []
            file_lines = texts[loc_rel]
            text = file_lines[loc.line - 1] if 0 < loc.line <= len(file_lines) else ""
            col = utf16_to_index(text, loc.column - 1) + 1
            if self.settings.security.redact_secrets:
                text = self.reader.secrets.redact(text).text
            refs.append({"path": loc_rel, "line": loc.line, "column": col,
                         "type": _ref_type(text, (loc_rel, loc.line) in defs, call_re),
                         "text": text.strip()[:200], "is_test": is_test_path(loc_rel)})
        out = _references_out(
            symbol, refs, limit,
            f"lsp:{self.lsp.name} (semantic: resolved by a local language server from the given position; only "
            "indexed files under the project root are returned)",
            "" if refs else "the language server found no references in indexed files",
        )
        out.update(position={"path": rel, "line": line, "column": column}, filtered=dropped)
        return out, None

    # ------------------------------------------------------------------ related files
    def related_files(
        self, scope: ProjectScope, path: str, *, limit: int = 15, changed_paths: set[str] | None = None
    ) -> dict[str, Any]:
        rel = path.replace("\\", "/").lstrip("./")
        me = scope.query_one(
            "SELECT id, path, language FROM sources WHERE project_id = :project_id AND path = :p AND status = 'indexed'", {"p": rel}
        )
        if me is None:
            raise NotFound(f"{rel!r} is not an indexed source", hint="check the path or re-index the project")
        sid = int(me["id"])

        def imports_of(s: int) -> list[int]:
            return [int(r["t"]) for r in scope.query(
                "SELECT DISTINCT target_source_id AS t FROM deps WHERE project_id = :project_id AND source_id = :s AND target_source_id IS NOT NULL", {"s": s})]

        def importers_of(s: int) -> list[int]:
            return [int(r["t"]) for r in scope.query(
                "SELECT DISTINCT source_id AS t FROM deps WHERE project_id = :project_id AND target_source_id = :s", {"s": s})]

        paths: dict[int, str] = {}
        score: dict[int, float] = {}
        reasons: dict[int, list[str]] = defaultdict(list)

        def bump(i: int, sc: float, why: str) -> None:
            if i == sid:
                return
            if sc > score.get(i, 0.0):
                score[i] = sc
            if why not in reasons[i]:
                reasons[i].append(why)

        first_out, first_in = imports_of(sid), importers_of(sid)
        for i in first_out:
            bump(i, 1.0, "imported by this file")
        for i in first_in:
            bump(i, 0.9, "imports this file")
        for hop in first_out:
            for i in imports_of(hop):
                bump(i, 0.5, "2 hops: imported via a direct dependency")
            for i in importers_of(hop):
                bump(i, 0.35, "shares a dependency with this file")
        for hop in first_in:
            for i in importers_of(hop):
                bump(i, 0.5, "2 hops: imports a file that imports this one")

        stem_name = posixpath.splitext(posixpath.basename(rel))[0]
        core = re.sub(r"^test_|_test$|\.(test|spec)$", "", stem_name, flags=re.I)
        for r in scope.query(
            "SELECT id, path FROM sources WHERE project_id = :project_id AND status = 'indexed' AND "
            "(path LIKE :a ESCAPE '\\' OR path LIKE :b ESCAPE '\\')",
            {"a": "%/" + _like_escape(core) + "%", "b": _like_escape(core) + "%"},
        ):
            other = r["path"]
            o_stem = posixpath.splitext(posixpath.basename(other))[0]
            o_core = re.sub(r"^test_|_test$|\.(test|spec)$", "", o_stem, flags=re.I)
            if o_core.lower() == core.lower() and is_test_path(other) != is_test_path(rel):
                bump(int(r["id"]), 0.8, "test file for this module" if is_test_path(other) else "module under test")

        folder = posixpath.dirname(rel)
        for r in scope.query(
            "SELECT id FROM sources WHERE project_id = :project_id AND status = 'indexed' AND path LIKE :d ESCAPE '\\' LIMIT 40",
            {"d": (_like_escape(folder) + "/" if folder else "") + "%"},
        ):
            i = int(r["id"])
            p = scope.scalar("SELECT path FROM sources WHERE project_id = :project_id AND id = :i", {"i": i})
            if posixpath.dirname(p) == folder:
                bump(i, 0.2, "same directory")

        out = []
        for i, sc in sorted(score.items(), key=lambda kv: -kv[1])[: max(1, min(limit, 100))]:
            row = scope.query_one(
                "SELECT path, language, token_count FROM sources WHERE project_id = :project_id AND id = :i", {"i": i}
            )
            if row is None:
                continue
            paths[i] = row["path"]
            out.append({
                "path": row["path"], "language": row["language"], "relation_score": round(sc, 2),
                "reasons": reasons[i], "token_estimate": int(row["token_count"]),
                **({"changed": row["path"] in changed_paths} if changed_paths is not None else {}),
            })
        return {"path": rel, "related": out, "total_candidates": len(score),
                "method": "import graph (resolved imports), test-name pairing, directory proximity"}

    # ------------------------------------------------------------------ repository map
    def repository_map(
        self,
        scope: ProjectScope,
        *,
        max_tokens: int = 2000,
        path_prefix: str | None = None,
        changed_paths: set[str] | None = None,
    ) -> dict[str, Any]:
        max_tokens = max(200, min(max_tokens, 50_000))
        params: dict[str, Any] = {}
        filt = _prefix_clause(path_prefix, params)
        rows = scope.query(
            "SELECT s.id, s.path, s.language, s.line_count, s.token_count, "
            "(SELECT COUNT(*) FROM deps d WHERE d.project_id = s.project_id AND d.target_source_id = s.id) AS indeg "
            f"FROM sources s WHERE s.project_id = :project_id AND s.status = 'indexed'{filt}",
            params,
        )
        sym_rows = scope.query(
            "SELECT y.source_id AS sid, y.name, y.kind FROM symbols y WHERE y.project_id = :project_id AND y.parent IS NULL "
            "AND y.kind IN ('class','function','interface','struct','enum','trait','type') ORDER BY y.start_line"
        )
        syms: dict[int, list[str]] = defaultdict(list)
        for r in sorted(sym_rows, key=lambda r: _KIND_RANK.get(r["kind"], 3)):
            if len(syms[int(r["sid"])]) < 4:
                syms[int(r["sid"])].append(r["name"])

        def rank(r) -> float:
            changed = 5.0 if changed_paths and r["path"] in changed_paths else 0.0
            depth_pen = 0.1 * r["path"].count("/")
            test_pen = 0.5 if is_test_path(r["path"]) else 0.0
            return changed + r["indeg"] + 0.05 * len(syms.get(int(r["id"]), [])) - depth_pen - test_pen

        def line_for(r) -> str:
            bits = [f"{r['language'] or 'text'}", f"{r['line_count']}L"]
            if r["indeg"]:
                bits.append(f"used by {r['indeg']}")
            if changed_paths and r["path"] in changed_paths:
                bits.append("CHANGED")
            names = ", ".join(syms.get(int(r["id"]), []))
            return f"{posixpath.basename(r['path'])} [{' '.join(bits)}]" + (f" {names}" if names else "")

        ranked = sorted(rows, key=lambda r: (-rank(r), r["path"]))
        header_cost = 40
        budget = max_tokens - header_cost
        chosen: list[Any] = []
        used = 0
        for r in ranked:
            cost = self.tokens.count(line_for(r)) + 2 + r["path"].count("/")
            if used + cost > budget:
                break
            chosen.append(r)
            used += cost
        chosen.sort(key=lambda r: r["path"])
        lines: list[str] = []
        last_dirs: list[str] = []
        for r in chosen:
            parts = r["path"].split("/")
            dirs = parts[:-1]
            common = 0
            while common < min(len(dirs), len(last_dirs)) and dirs[common] == last_dirs[common]:
                common += 1
            for depth in range(common, len(dirs)):
                lines.append("  " * depth + dirs[depth] + "/")
            last_dirs = dirs
            lines.append("  " * len(dirs) + line_for(r))
        omitted = len(rows) - len(chosen)
        if omitted > 0:
            lines.append(f"... {omitted} more indexed files not shown (raise max_tokens or narrow path_prefix)")
        text = "\n".join(lines)
        if self.settings.security.wrap_untrusted:
            text = wrap_untrusted(text, item_id="repository-map", source=path_prefix or ".", kind="repository-map")
        return {
            "map": text, "files_total": len(rows), "files_shown": len(chosen), "files_omitted": max(0, omitted),
            "token_estimate": self.tokens.count(text), "max_tokens": max_tokens, "token_method": self.tokens.label,
            "ranking": "git-changed first, then import in-degree (most depended-on files), shallower paths, non-tests",
        }

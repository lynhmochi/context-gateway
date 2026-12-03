"""Syntax-aware occurrences of identifiers in Python source, using only the standard library (`tokenize` + `ast`).

This is still a *name-based* analysis, not type inference: it cannot tell which of two same-named class members a
receiver refers to. What it adds over a plain word match is exact syntax: an occurrence is a real NAME token (never
inside a string or comment), and it is classified by its syntactic role and by the scope that binds it, so callers can
separate a call or definition from a keyword argument, a parameter, a function-local variable that shadows the
module-level symbol, a module-path component of an import, or an attribute of an unrelated object."""

from __future__ import annotations

import ast
import io
import re
import tokenize
from collections import OrderedDict, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Lock

_IDENT = re.compile(r"[^\W\d]\w*")


@dataclass(frozen=True)
class Occurrence:
    line: int  # 1-based
    col: int  # 1-based character index
    # def | import | import_path | call | load | store | attr | attr_call | param | kw | except_name | global_decl
    role: str
    bound_in: tuple[int, int] | None = None  # (first, last) line of the function scope that locally binds the name
    recv: str | None = None  # attributes only: `self` (self/cls), `module` (an imported name) or `other`


@dataclass(frozen=True)
class TextMention:
    kind: str  # string | comment | doc
    line: int
    col: int
    text: str


@dataclass
class FileAnalysis:
    names: dict[str, list[Occurrence]] = field(default_factory=dict)
    texts: list[TextMention] = field(default_factory=list)


class _Scope:
    __slots__ = ("kind", "locals", "imports", "globals", "nonlocals", "span")

    def __init__(self, kind: str, span: tuple[int, int] | None = None):
        self.kind = kind  # module | class | function | comp
        self.locals: set[str] = set()
        self.imports: set[str] = set()
        self.globals: set[str] = set()
        self.nonlocals: set[str] = set()
        self.span = span


_COMP_NODES = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _pattern_names(node: ast.AST) -> list[str]:
    out: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, (ast.MatchAs, ast.MatchStar)) and sub.name:
            out.append(sub.name)
        elif isinstance(sub, ast.MatchMapping) and sub.rest:
            out.append(sub.rest)
    return out


def _collect_bindings(nodes: list[ast.AST], scope: _Scope) -> None:
    """Names bound directly in this scope (not in nested function/class/lambda/comprehension scopes)."""
    stack = list(nodes)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope.locals.add(node.name)
            continue  # decorators and defaults are evaluated here but bind nothing
        if isinstance(node, ast.Lambda):
            continue
        if isinstance(node, _COMP_NODES):
            stack.extend(n for n in ast.walk(node) if isinstance(n, ast.NamedExpr))  # walrus binds in the enclosing scope
            continue
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                scope.locals.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name.split(".")[0]
                # `from m import name` inside a function binds the very symbol it names; only a renaming import,
                # or one that shares the name with another local binding, shadows a module-level symbol.
                if alias.asname is None or alias.asname == alias.name:
                    scope.imports.add(bound)
                else:
                    scope.locals.add(bound)
        elif isinstance(node, ast.ExceptHandler):
            if node.name:
                scope.locals.add(node.name)
        elif isinstance(node, ast.Global):
            scope.globals.update(node.names)
        elif isinstance(node, ast.Nonlocal):
            scope.nonlocals.update(node.names)
        elif isinstance(node, ast.match_case):
            scope.locals.update(_pattern_names(node.pattern))
        stack.extend(ast.iter_child_nodes(node))


def _params(args: ast.arguments) -> list[ast.arg]:
    out = [*args.posonlyargs, *args.args, *args.kwonlyargs]
    out.extend(a for a in (args.vararg, args.kwarg) if a is not None)
    return out


class _Analyzer:
    def __init__(self, lines: list[str], tree: ast.Module):
        self.lines = lines
        self.tree = tree
        self.roles: dict[tuple[int, int], tuple[str, tuple[int, int] | None, str | None]] = {}
        self.imported: set[str] = set()
        self.chain: list[_Scope] = []

    def char_col(self, line: int, byte_col: int) -> int:
        raw = self.lines[line - 1].encode("utf-8", "surrogatepass")
        return len(raw[:byte_col].decode("utf-8", "surrogatepass"))

    def put(self, line: int, byte_col: int, role: str, bound: tuple[int, int] | None = None, recv: str | None = None) -> None:
        self.roles[(line, self.char_col(line, byte_col))] = (role, bound, recv)

    def put_at(self, line: int, col: int, role: str, bound: tuple[int, int] | None = None) -> None:
        self.roles[(line, col)] = (role, bound, None)

    def resolve(self, name: str) -> tuple[int, int] | None:
        """Span of the function/lambda/comprehension that binds `name` locally; None for module, class or builtin."""
        innermost = self.chain[-1]
        if name in innermost.globals:
            return None
        for sc in reversed(self.chain):
            if sc.kind == "class" and sc is not innermost:
                continue  # a class body is not an enclosing scope of the functions nested in it
            if sc is innermost and name in sc.nonlocals:
                continue
            if name in sc.locals:
                return sc.span if sc.kind in ("function", "comp") else None
        return None

    def push(self, kind: str, node: ast.AST, body: list[ast.AST], params: list[str] | None = None) -> _Scope:
        sc = _Scope(kind, (node.lineno, node.end_lineno or node.lineno))  # type: ignore[attr-defined]
        sc.locals.update(params or [])
        _collect_bindings(body, sc)
        self.chain.append(sc)
        return sc

    def run(self) -> None:
        module = _Scope("module")
        _collect_bindings(self.tree.body, module)
        self.chain = [module]
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self.imported.update((a.asname or a.name.split(".")[0]) for a in node.names if a.name != "*")
        for stmt in self.tree.body:
            self.visit(stmt, None)

    def visit_all(self, nodes: list[ast.AST], parent: ast.AST) -> None:
        for n in nodes:
            self.visit(n, parent)

    def name_after(self, node: ast.AST, keyword: str) -> None:
        line = node.lineno  # type: ignore[attr-defined]
        m = re.search(rf"\b{keyword}\s+([^\W\d]\w*)", self.lines[line - 1])
        if m:
            self.put_at(line, m.start(1), "def")

    def visit(self, node: ast.AST, parent: ast.AST | None) -> None:
        method = getattr(self, "v_" + type(node).__name__, None)
        if method is not None:
            method(node, parent)
        else:
            for child in ast.iter_child_nodes(node):
                self.visit(child, node)

    # -- scopes ---------------------------------------------------------------------------------------------------
    def v_FunctionDef(self, node: ast.FunctionDef, parent: ast.AST | None) -> None:
        self.visit_all(node.decorator_list, node)
        args = node.args
        self.visit_all([*args.defaults, *(d for d in args.kw_defaults if d is not None)], args)
        params = _params(args)
        self.visit_all([a.annotation for a in params if a.annotation], node)
        if node.returns:
            self.visit(node.returns, node)
        self.name_after(node, "def")
        sc = self.push("function", node, node.body, [a.arg for a in params])
        for a in params:
            self.put(a.lineno, a.col_offset, "param", sc.span)
        self.visit_all(node.body, node)
        self.chain.pop()

    v_AsyncFunctionDef = v_FunctionDef

    def v_Lambda(self, node: ast.Lambda, parent: ast.AST | None) -> None:
        args = node.args
        self.visit_all([*args.defaults, *(d for d in args.kw_defaults if d is not None)], args)
        params = _params(args)
        sc = self.push("function", node, [], [a.arg for a in params])
        for a in params:
            self.put(a.lineno, a.col_offset, "param", sc.span)
        self.visit(node.body, node)
        self.chain.pop()

    def v_ClassDef(self, node: ast.ClassDef, parent: ast.AST | None) -> None:
        self.visit_all(node.decorator_list, node)
        self.visit_all(node.bases, node)
        for kw in node.keywords:
            self.v_keyword(kw, node)
        self.name_after(node, "class")
        self.push("class", node, node.body)
        self.visit_all(node.body, node)
        self.chain.pop()

    def _comp(self, node: ast.AST, parent: ast.AST | None) -> None:
        sc = _Scope("comp", (node.lineno, node.end_lineno or node.lineno))  # type: ignore[attr-defined]
        gens = node.generators  # type: ignore[attr-defined]
        for gen in gens:
            sc.locals.update(n.id for n in ast.walk(gen.target) if isinstance(n, ast.Name))
        self.visit(gens[0].iter, node)  # the first iterable is evaluated in the enclosing scope
        self.chain.append(sc)
        for i, gen in enumerate(gens):
            self.visit(gen.target, gen)
            if i:
                self.visit(gen.iter, gen)
            self.visit_all(gen.ifs, gen)
        parts = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]  # type: ignore[attr-defined]
        self.visit_all(parts, node)
        self.chain.pop()

    v_ListComp = v_SetComp = v_DictComp = v_GeneratorExp = _comp

    # -- names and attributes -------------------------------------------------------------------------------------
    def v_Name(self, node: ast.Name, parent: ast.AST | None) -> None:
        role = "load"
        if isinstance(node.ctx, ast.Store):
            role = "store"
        elif isinstance(parent, ast.Call) and parent.func is node:
            role = "call"
        self.put(node.lineno, node.col_offset, role, self.resolve(node.id))

    def v_Attribute(self, node: ast.Attribute, parent: ast.AST | None) -> None:
        self.visit(node.value, node)
        root: ast.AST = node.value
        while isinstance(root, (ast.Attribute, ast.Call, ast.Subscript)):
            root = root.func if isinstance(root, ast.Call) else root.value
        if isinstance(root, ast.Name) and root.id in ("self", "cls"):
            recv = "self"
        elif isinstance(root, ast.Name) and root.id in self.imported:
            recv = "module"
        else:
            recv = "other"
        role = "attr_call" if isinstance(parent, ast.Call) and parent.func is node else "attr"
        line = node.end_lineno or node.lineno
        self.put(line, (node.end_col_offset or 0) - len(node.attr.encode("utf-8")), role, None, recv)

    def v_keyword(self, node: ast.keyword, parent: ast.AST | None) -> None:
        if node.arg is not None:
            self.put(node.lineno, node.col_offset, "kw")
        self.visit(node.value, node)

    def v_Call(self, node: ast.Call, parent: ast.AST | None) -> None:
        self.visit(node.func, node)
        self.visit_all(node.args, node)
        for kw in node.keywords:
            self.v_keyword(kw, node)

    # -- statements that name things without ast positions --------------------------------------------------------
    def v_Import(self, node: ast.Import | ast.ImportFrom, parent: ast.AST | None) -> None:
        if isinstance(node, ast.ImportFrom):
            m = re.search(r"\bfrom\s+(\.*)([\w.]*)", self.lines[node.lineno - 1])
            if m:
                for part in _IDENT.finditer(m.group(2)):
                    self.put_at(node.lineno, m.start(2) + part.start(), "import_path")
        for alias in node.names:
            line, col = alias.lineno, self.char_col(alias.lineno, alias.col_offset)
            for i, part in enumerate(_IDENT.finditer(alias.name)):
                bound = isinstance(node, ast.ImportFrom) or (i == 0 and not alias.asname)
                self.put_at(line, col + part.start(), "import" if bound else "import_path")
            if alias.asname:
                tail = re.compile(rf"\bas\s+({re.escape(alias.asname)})\b").search(self.lines[line - 1], col)
                if tail:
                    self.put_at(line, tail.start(1), "import")

    v_ImportFrom = v_Import

    def v_ExceptHandler(self, node: ast.ExceptHandler, parent: ast.AST | None) -> None:
        if node.type:
            self.visit(node.type, node)
        if node.name:
            for lineno in range(node.lineno, min(node.lineno + 3, len(self.lines)) + 1):
                m = re.search(rf"\bas\s+({re.escape(node.name)})\b", self.lines[lineno - 1])
                if m:
                    self.put_at(lineno, m.start(1), "except_name", self.resolve(node.name))
                    break
        self.visit_all(node.body, node)

    def v_Global(self, node: ast.Global | ast.Nonlocal, parent: ast.AST | None) -> None:
        for lineno in range(node.lineno, (node.end_lineno or node.lineno) + 1):
            for part in _IDENT.finditer(self.lines[lineno - 1]):
                if part.group(0) in node.names:
                    self.put_at(lineno, part.start(), "global_decl")

    v_Nonlocal = v_Global

    def v_match_case(self, node: ast.match_case, parent: ast.AST | None) -> None:
        for sub in ast.walk(node.pattern):  # capture names stay plain tokens; class and value patterns are real uses
            if isinstance(sub, ast.MatchClass):
                self.visit(sub.cls, sub)
            elif isinstance(sub, ast.MatchValue):
                self.visit(sub.value, sub)
        if node.guard:
            self.visit(node.guard, node)
        self.visit_all(node.body, node)


def analyze(text: str) -> FileAnalysis | None:
    """Occurrences of every identifier and every string/comment mention, or None if the file does not parse."""
    text = text.replace("\r\n", "\n")
    if "\r" in text:
        return None  # a lone CR is a line break to Python but not to the indexer; keep the regex path for such files
    try:
        tree = ast.parse(text)
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
        an = _Analyzer(text.split("\n"), tree)
        an.run()
    except (SyntaxError, ValueError, tokenize.TokenError, RecursionError, MemoryError):
        return None
    doc_starts: set[tuple[int, int]] = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body:
            first = n.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                doc_starts.add((first.value.lineno, an.char_col(first.value.lineno, first.value.col_offset)))
    out = FileAnalysis()
    by_name: dict[str, list[Occurrence]] = defaultdict(list)
    for tok in tokens:
        if tok.type == tokenize.NAME:
            role, bound, recv = an.roles.get(tok.start, ("load", None, None))
            by_name[tok.string].append(Occurrence(tok.start[0], tok.start[1] + 1, role, bound, recv))
        elif tok.type == tokenize.COMMENT:
            out.texts.append(TextMention("comment", tok.start[0], tok.start[1] + 1, tok.string))
        elif tok.type == tokenize.STRING:
            out.texts.append(TextMention("doc" if tok.start in doc_starts else "string", tok.start[0], tok.start[1] + 1, tok.string))
        elif tok.type == getattr(tokenize, "FSTRING_MIDDLE", -1):
            out.texts.append(TextMention("string", tok.start[0], tok.start[1] + 1, tok.string))
    out.names = dict(by_name)
    return out


@dataclass(frozen=True)
class Selected:
    line: int
    col: int
    type: str  # definition | import | call | reference | string | comment


def select(
    an: FileAnalysis, symbol: str, *, def_lines: set[int], known: bool, has_member_def: bool, keep_all: bool = False,
) -> tuple[list[Selected], dict[str, int]]:
    """Occurrences of `symbol` in one analysed file, minus those that cannot be a reference to a symbol of that name.

    `known` says the index holds at least one definition of the symbol; only then is anything dropped (without a
    definition there is no basis to call a same-named parameter or attribute unrelated). `def_lines` are this file's
    definition lines, `has_member_def` whether any definition is a class member."""
    kept: list[Selected] = []
    dropped: dict[str, int] = defaultdict(int)

    def in_def_scope(span: tuple[int, int] | None) -> bool:
        # a definition nested inside the scope (the scope's own `def` line does not count: a local that reuses the
        # function's name inside its body is a different variable)
        return span is not None and any(span[0] < d <= span[1] for d in def_lines)

    for oc in an.names.get(symbol, ()):
        reason = None
        if known and not keep_all:
            if oc.role in ("param", "kw", "except_name", "global_decl"):
                reason = None if in_def_scope(oc.bound_in) else "binding_or_keyword_argument"
            elif oc.role == "import_path":
                reason = "import_module_path"
            elif oc.role in ("load", "store", "call") and oc.bound_in is not None and not in_def_scope(oc.bound_in):
                reason = "local_variable_shadow"
            elif oc.role in ("attr", "attr_call") and not has_member_def and oc.recv != "module":
                reason = "attribute_of_unrelated_object"
            elif oc.role == "key" and not has_member_def:
                reason = "object_key_or_attribute_name"
        if reason:
            dropped[reason] += 1
            continue
        if oc.role == "def" or (oc.line in def_lines and oc.role == "store"):
            typ = "definition"
        elif oc.role == "import":
            typ = "import"
        elif oc.role in ("call", "attr_call"):
            typ = "call"
        else:
            typ = "reference"
        kept.append(Selected(oc.line, oc.col, typ))
    pattern = re.compile(rf"(?<![\w$]){re.escape(symbol)}(?![\w$])")
    for tm in an.texts:
        for m in pattern.finditer(tm.text):
            before = tm.text[: m.start()]
            nl = before.rfind("\n")
            line = tm.line + before.count("\n")
            col = tm.col + m.start() if nl < 0 else m.start() - nl
            kept.append(Selected(line, col, "comment" if tm.kind in ("comment", "doc") else "string"))
    return kept, dict(dropped)


class AnalysisCache:
    """Small LRU of per-file analyses keyed by content hash, so a changed file is never served from a stale entry."""

    def __init__(self, max_files: int = 64):
        self.max_files = max_files
        self._items: OrderedDict[str, FileAnalysis | None] = OrderedDict()
        self._lock = Lock()

    def get(self, key: str, compute: Callable[[], FileAnalysis | None]) -> FileAnalysis | None:
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
        value = compute()
        with self._lock:
            self._items[key] = value
            while len(self._items) > self.max_files:
                self._items.popitem(last=False)
        return value

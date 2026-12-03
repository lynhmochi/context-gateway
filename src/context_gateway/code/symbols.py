"""Symbol and import extraction: Python AST, optional JS/TS tree-sitter grammars, and regex fallback."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

EXT_LANGUAGE: dict[str, str] = {
    ".py": "python", ".pyi": "python",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "typescript", ".mts": "typescript", ".cts": "typescript",
    ".go": "go", ".rs": "rust", ".java": "java", ".kt": "kotlin", ".kts": "kotlin", ".cs": "csharp",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp",
    ".rb": "ruby", ".php": "php", ".swift": "swift", ".scala": "scala", ".sh": "shell", ".bash": "shell",
    ".ps1": "powershell", ".lua": "lua", ".dart": "dart", ".r": "r",
    ".md": "markdown", ".markdown": "markdown", ".rst": "rst", ".txt": "text", ".adoc": "text",
    ".json": "json", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml", ".ini": "ini", ".cfg": "ini",
    ".xml": "xml", ".html": "html", ".htm": "html", ".css": "css", ".scss": "css", ".sql": "sql",
    ".proto": "proto", ".graphql": "graphql", ".tf": "terraform", ".gradle": "gradle", ".vue": "vue",
    ".svelte": "svelte", ".csv": "text", ".log": "log",
}
CODE_LANGUAGES = {
    "python", "javascript", "typescript", "go", "rust", "java", "kotlin", "csharp", "c", "cpp", "ruby", "php",
    "swift", "scala", "shell", "powershell", "lua", "dart", "r", "vue", "svelte",
}
BRACE_LANGUAGES = {"javascript", "typescript", "go", "rust", "java", "kotlin", "csharp", "c", "cpp", "php",
                   "swift", "scala", "dart", "vue", "svelte"}
SPECIAL_NAMES = {"dockerfile": "dockerfile", "makefile": "make", "rakefile": "ruby", "gemfile": "ruby"}


def detect_language(path: str) -> str | None:
    p = PurePosixPath(path)
    return EXT_LANGUAGE.get(p.suffix.lower()) or SPECIAL_NAMES.get(p.name.lower())


@dataclass
class SymbolDraft:
    name: str
    qualified_name: str
    kind: str
    start_line: int
    end_line: int
    signature: str = ""
    parent: str | None = None
    doc: str = ""


@dataclass
class ImportDraft:
    target: str
    line: int
    names: list[str] = field(default_factory=list)
    level: int = 0  # python relative-import dots


@dataclass
class Extraction:
    symbols: list[SymbolDraft] = field(default_factory=list)
    imports: list[ImportDraft] = field(default_factory=list)
    parse_error: str | None = None
    extractor: str = "none"


# ---------------------------------------------------------------- python (ast)

def _py_sig(node: ast.AST) -> str:
    try:
        if isinstance(node, ast.ClassDef):
            bases = ", ".join(ast.unparse(b) for b in node.bases)
            return f"class {node.name}({bases})" if bases else f"class {node.name}"
        assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
        return f"{prefix} {node.name}({ast.unparse(node.args)}){ret}"[:300]
    except Exception:  # pragma: no cover - unparse failure is cosmetic
        return getattr(node, "name", "")


def extract_python(text: str) -> Extraction:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError) as exc:
        ex = _extract_regex(text, "python")
        ex.parse_error = f"python syntax error: {exc}"
        return ex
    ex = Extraction(extractor="python-ast")

    def visit(body: list[ast.stmt], parent: str | None, in_class: bool) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                is_cls = isinstance(node, ast.ClassDef)
                kind = "class" if is_cls else ("method" if in_class else "function")
                qn = f"{parent}.{node.name}" if parent else node.name
                start = min([node.lineno, *[d.lineno for d in node.decorator_list]])
                doc = (ast.get_docstring(node) or "").strip().splitlines()
                ex.symbols.append(
                    SymbolDraft(node.name, qn, kind, start, node.end_lineno or node.lineno, _py_sig(node), parent,
                                (doc[0] if doc else "")[:200])
                )
                visit(node.body, qn, is_cls)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)) and parent is None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    if isinstance(t, ast.Name) and t.id.isupper():
                        ex.symbols.append(
                            SymbolDraft(t.id, t.id, "constant", node.lineno, node.end_lineno or node.lineno, t.id)
                        )
            elif isinstance(node, ast.Import):
                for a in node.names:
                    ex.imports.append(ImportDraft(a.name, node.lineno))
            elif isinstance(node, ast.ImportFrom):
                ex.imports.append(
                    ImportDraft(node.module or "", node.lineno, [a.name for a in node.names], node.level)
                )
            elif isinstance(node, (ast.If, ast.Try, ast.With, ast.For, ast.While)) and parent is None:
                for attr in ("body", "orelse", "finalbody"):
                    visit(getattr(node, attr, []) or [], parent, in_class)
                for h in getattr(node, "handlers", []) or []:
                    visit(h.body, parent, in_class)

    visit(tree.body, None, False)
    return ex


# ---------------------------------------------------------------- regex extractors

_ID = r"[A-Za-z_$][\w$]*"
_CONTROL = {"if", "for", "while", "switch", "catch", "return", "new", "else", "do", "try", "function", "using",
            "synchronized", "lock", "foreach", "elif", "with", "sizeof", "defined"}

# (kind, compiled regex with group "name"); order matters (first match wins per line)
_PATTERNS: dict[str, list[tuple[str, re.Pattern[str]]]] = {}


def _p(lang: str, kind: str, rx: str) -> None:
    _PATTERNS.setdefault(lang, []).append((kind, re.compile(rx)))


for _lang in ("javascript", "typescript", "vue", "svelte"):
    _p(_lang, "class", rf"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+(?P<name>{_ID})")
    _p(_lang, "interface", rf"^\s*(?:export\s+)?(?:declare\s+)?interface\s+(?P<name>{_ID})")
    _p(_lang, "enum", rf"^\s*(?:export\s+)?(?:declare\s+)?(?:const\s+)?enum\s+(?P<name>{_ID})")
    _p(_lang, "type", rf"^\s*(?:export\s+)?(?:declare\s+)?type\s+(?P<name>{_ID})\s*(?:<[^=]*>)?\s*=")
    _p(_lang, "function", rf"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*(?P<name>{_ID})\s*[<(]")
    _p(_lang, "function", rf"^\s*(?:export\s+)?(?:const|let|var)\s+(?P<name>{_ID})\s*(?::[^=]+)?=\s*(?:async\s*)?(?:\([^)]*\)|{_ID})\s*(?::[^=]+)?=>")
    _p(_lang, "function", rf"^\s*(?:export\s+)?(?:const|let|var)\s+(?P<name>{_ID})\s*=\s*(?:async\s+)?function\b")
    _p(_lang, "constant", rf"^\s*export\s+(?:const|let|var)\s+(?P<name>[A-Z][A-Z0-9_]+)\s*[=:]")
_JS_METHOD = re.compile(
    rf"^\s+(?:(?:public|private|protected|static|async|readonly|override|get|set|abstract)\s+)*\*?(?P<name>{_ID})\s*(?:<[^>]*>)?\s*\([^;]*\)\s*(?::\s*[^{{;=]+)?\{{"
)

_p("go", "struct", r"^type\s+(?P<name>\w+)\s+struct\b")
_p("go", "interface", r"^type\s+(?P<name>\w+)\s+interface\b")
_p("go", "type", r"^type\s+(?P<name>\w+)\s+[^\s{=]")
_p("go", "method", r"^func\s+\((?P<recv>[^)]*)\)\s*(?P<name>\w+)\s*[\[(]")
_p("go", "function", r"^func\s+(?P<name>\w+)\s*[\[(]")

_RS_VIS = r"(?:pub(?:\([^)]*\))?\s+)?"
_p("rust", "function", rf"^\s*{_RS_VIS}(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?(?:extern\s+\"[^\"]*\"\s+)?fn\s+(?P<name>\w+)")
_p("rust", "struct", rf"^\s*{_RS_VIS}struct\s+(?P<name>\w+)")
_p("rust", "enum", rf"^\s*{_RS_VIS}enum\s+(?P<name>\w+)")
_p("rust", "trait", rf"^\s*{_RS_VIS}(?:unsafe\s+)?trait\s+(?P<name>\w+)")
_p("rust", "module", rf"^\s*{_RS_VIS}mod\s+(?P<name>\w+)\s*\{{")
_p("rust", "type", rf"^\s*{_RS_VIS}type\s+(?P<name>\w+)")
_p("rust", "impl", r"^\s*impl(?:<[^>]*>)?\s+(?:[\w:<>,\s&']+?\s+for\s+)?(?P<name>[A-Za-z_]\w*)")

for _lang in ("java", "csharp", "kotlin", "scala", "swift", "dart"):
    _p(_lang, "class", r"^\s*(?:@\w+\s+)*(?:(?:public|private|protected|internal|abstract|final|static|sealed|data|open|partial|inner|case|export)\s+)*(?:class|record|object|struct)\s+(?P<name>[A-Za-z_]\w*)")
    _p(_lang, "interface", r"^\s*(?:(?:public|private|protected|internal|sealed|fun|export)\s+)*(?:interface|protocol|trait)\s+(?P<name>[A-Za-z_]\w*)")
    _p(_lang, "enum", r"^\s*(?:(?:public|private|protected|internal)\s+)*enum(?:\s+class)?\s+(?P<name>[A-Za-z_]\w*)")
_p("kotlin", "function", r"^\s*(?:(?:private|public|internal|protected|override|suspend|inline|open|operator|abstract)\s+)*fun\s+(?:<[^>]+>\s+)?(?:[\w.<>?]+\.)?(?P<name>\w+)\s*\(")
_p("scala", "function", r"^\s*(?:(?:private|protected|override|final)\s+)*def\s+(?P<name>\w+)")
_p("swift", "function", r"^\s*(?:(?:public|private|internal|fileprivate|open|static|class|override|mutating)\s+)*func\s+(?P<name>\w+)")
_p("dart", "function", r"^\s*(?:[\w<>?]+\s+)+(?P<name>[a-z_]\w*)\s*\([^;]*\)\s*(?:async\s*)?\{")
_JAVA_METHOD = re.compile(
    r"^\s+(?:@\w+(?:\([^)]*\))?\s+)*(?:(?:public|private|protected|internal|static|final|abstract|override|virtual|async|synchronized|native|default|extern|new|unsafe)\s+)*"
    r"(?:[\w<>\[\],.?]+\s+)+(?P<name>[A-Za-z_]\w*)\s*\([^;{]*\)\s*(?:throws\s+[\w.,\s]+)?\s*(?:\{|=>|$)"
)

_p("c", "struct", r"^\s*(?:typedef\s+)?struct\s+(?P<name>[A-Za-z_]\w*)\s*(?:\{|$)")
_p("c", "enum", r"^\s*(?:typedef\s+)?enum\s+(?P<name>[A-Za-z_]\w*)\s*(?:\{|$)")
_p("cpp", "class", r"^\s*(?:template\s*<[^>]*>\s*)?(?:class|struct)\s+(?P<name>[A-Za-z_]\w*)\s*(?:final\s*)?(?:[:{]|$)")
_p("cpp", "enum", r"^\s*enum(?:\s+class)?\s+(?P<name>[A-Za-z_]\w*)")
_p("cpp", "namespace", r"^\s*namespace\s+(?P<name>[A-Za-z_][\w:]*)\s*\{")
_C_FUNC = re.compile(
    r"^(?:static\s+|inline\s+|extern\s+|virtual\s+|constexpr\s+|template\s*<[^>]*>\s*)*[A-Za-z_][\w:<>\*&\s,]*?[\s\*&]+(?P<name>(?:[A-Za-z_]\w*::)*[~A-Za-z_]\w*)\s*\([^;]*\)\s*(?:const\s*)?(?:noexcept\s*)?(?:\{.*)?$"
)
for _lang in ("c", "cpp"):
    _PATTERNS.setdefault(_lang, [])

_p("ruby", "class", r"^\s*class\s+(?P<name>[A-Z]\w*(?:::\w+)*)")
_p("ruby", "module", r"^\s*module\s+(?P<name>[A-Z]\w*(?:::\w+)*)")
_p("ruby", "function", r"^\s*def\s+(?:self\.)?(?P<name>\w+[?!=]?)")

_p("php", "class", r"^\s*(?:abstract\s+|final\s+)?(?:class|interface|trait)\s+(?P<name>\w+)")
_p("php", "function", r"^\s*(?:(?:public|private|protected|static|abstract|final)\s+)*function\s+&?(?P<name>\w+)\s*\(")

_p("shell", "function", r"^\s*(?:function\s+)?(?P<name>[A-Za-z_][\w-]*)\s*\(\)\s*\{?")
_p("powershell", "function", r"^\s*function\s+(?P<name>[\w-]+)")
_p("lua", "function", r"^\s*(?:local\s+)?function\s+(?P<name>[\w.:]+)")
_p("python", "class", r"^\s*class\s+(?P<name>\w+)")  # fallback only (syntax-error files)
_p("python", "function", r"^\s*(?:async\s+)?def\s+(?P<name>\w+)")

_IMPORT_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "javascript": [
        re.compile(r"""(?:import|export)\s+(?:[^'";]*?\sfrom\s+)?['"](?P<t>[^'"]+)['"]"""),
        re.compile(r"""require\(\s*['"](?P<t>[^'"]+)['"]\s*\)"""),
        re.compile(r"""\bimport\(\s*['"](?P<t>[^'"]+)['"]\s*\)"""),
    ],
    "go": [re.compile(r'^\s*(?:import\s+)?(?:[\w.]+\s+)?"(?P<t>[\w./\-]+)"\s*$')],
    "rust": [re.compile(r"^\s*(?:pub\s+)?use\s+(?P<t>[\w:]+)"), re.compile(r"^\s*(?:pub\s+)?mod\s+(?P<t>\w+)\s*;")],
    "java": [re.compile(r"^\s*import\s+(?:static\s+)?(?P<t>[\w.]+)\s*;?")],
    "kotlin": [re.compile(r"^\s*import\s+(?P<t>[\w.]+)")],
    "csharp": [re.compile(r"^\s*using\s+(?:static\s+)?(?P<t>[\w.]+)\s*;")],
    "c": [re.compile(r'^\s*#\s*include\s+"(?P<t>[^"]+)"')],
    "ruby": [re.compile(r"""^\s*require(?:_relative)?\s+['"](?P<t>[^'"]+)['"]""")],
    "php": [re.compile(r"""^\s*(?:require|include)(?:_once)?\s*\(?\s*['"](?P<t>[^'"]+)['"]"""), re.compile(r"^\s*use\s+(?P<t>[\w\\]+)")],
    "python": [re.compile(r"^\s*from\s+(?P<dots>\.*)(?P<t>[\w.]*)\s+import\b"), re.compile(r"^\s*import\s+(?P<t>[\w.]+)")],
}
_IMPORT_PATTERNS["typescript"] = _IMPORT_PATTERNS["vue"] = _IMPORT_PATTERNS["svelte"] = _IMPORT_PATTERNS["javascript"]
_IMPORT_PATTERNS["cpp"] = _IMPORT_PATTERNS["c"]
_IMPORT_PATTERNS["scala"] = _IMPORT_PATTERNS["kotlin"]

_STRING_OR_COMMENT = re.compile(r"""//.*$|#.*$|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`""")


def _brace_end(lines: list[str], start: int, python_like_hash: bool = False) -> int | None:
    """0-based line index where the block opened on/after `start` closes, or None if no brace found nearby."""
    depth = 0
    opened = False
    for i in range(start, min(len(lines), start + 4000)):
        line = lines[i]
        line = _STRING_OR_COMMENT.sub("", line) if not python_like_hash else line
        for ch in line:
            if ch == "{":
                depth += 1
                opened = True
            elif ch == "}":
                depth -= 1
                if opened and depth <= 0:
                    return i
        if not opened and i >= start + 3:
            return None
    return None


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def _end_by_indent(lines: list[str], start: int, closing: re.Pattern[str] | None = None) -> int:
    base = _indent(lines[start])
    last = start
    for i in range(start + 1, len(lines)):
        stripped = lines[i].strip()
        if not stripped:
            continue
        if _indent(lines[i]) <= base:
            if closing and closing.match(stripped):
                return i
            return last
        last = i
    return last


_RUBY_END = re.compile(r"end\b")


def _extract_regex(text: str, language: str) -> Extraction:
    ex = Extraction(extractor=f"regex-{language}")
    lines = text.splitlines()
    pats = _PATTERNS.get(language, [])
    found: list[tuple[int, str, str, re.Match[str]]] = []
    for i, line in enumerate(lines):
        if len(line) > 400:
            continue
        for kind, rx in pats:
            m = rx.match(line)
            if m:
                found.append((i, kind, m.group("name"), m))
                break
        else:
            if language in ("c", "cpp") and _indent(line) == 0 and "(" in line and not line.rstrip().endswith(";"):
                m = _C_FUNC.match(line)
                if m and m.group("name").split("::")[-1] not in _CONTROL and not line.lstrip().startswith(("#", "//", "*", "/*")):
                    nxt = next((l for l in lines[i + 1 : i + 3] if l.strip()), "")
                    if "{" in line or nxt.lstrip().startswith("{"):
                        found.append((i, "function", m.group("name"), m))
    class_like = {"class", "interface", "struct", "trait", "impl", "module", "enum", "namespace"}
    # compute spans for container kinds first so methods can be attached
    spans: list[tuple[int, int, str, str]] = []  # start, end, kind, qualified name
    for i, kind, name, _m in found:
        if language == "ruby":
            end = _end_by_indent(lines, i, _RUBY_END)
        elif language in BRACE_LANGUAGES:
            end = _brace_end(lines, i)
            end = i if end is None else end
        elif language in ("python", "shell", "powershell", "lua"):
            end = _end_by_indent(lines, i) if language == "python" else (_brace_end(lines, i) or i)
        else:
            end = i
        spans.append((i, end, kind, name))
    stack: list[tuple[int, str]] = []  # (end_line_idx, qualified_name) of open containers
    for (i, end, kind, name), (_i2, _k2, _n2, m) in zip(spans, found, strict=True):
        while stack and i > stack[-1][0]:
            stack.pop()
        parent = stack[-1][1] if stack else None
        eff_kind = kind
        if kind == "function" and parent and language in ("python", "ruby", "php", "kotlin", "scala", "swift"):
            eff_kind = "method"
        if kind == "impl":
            eff_kind = "impl"
        qn = f"{parent}.{name}" if parent else name
        sig = lines[i].strip()[:240]
        ex.symbols.append(SymbolDraft(name, qn, eff_kind, i + 1, end + 1, sig, parent))
        if kind in class_like and end > i:
            stack.append((end, qn))
        if kind == "method" and "recv" in m.groupdict():
            ex.symbols[-1].parent = (m.group("recv").split()[-1] if m.group("recv").strip() else None)
            if ex.symbols[-1].parent:
                ex.symbols[-1].parent = ex.symbols[-1].parent.lstrip("*")
                ex.symbols[-1].qualified_name = f"{ex.symbols[-1].parent}.{name}"
    # method detection inside class bodies for brace languages
    method_rx = _JS_METHOD if language in ("javascript", "typescript", "vue", "svelte") else (
        _JAVA_METHOD if language in ("java", "csharp", "dart") else None
    )
    if method_rx is not None:
        have = {(s.start_line, s.name) for s in ex.symbols}
        for cls in [s for s in ex.symbols if s.kind in ("class", "interface")]:
            for i in range(cls.start_line, min(cls.end_line, len(lines))):
                line = lines[i]
                m = method_rx.match(line)
                if not m or m.group("name") in _CONTROL or (i + 1, m.group("name")) in have:
                    continue
                if _indent(line) <= _indent(lines[cls.start_line - 1]):
                    continue
                end = _brace_end(lines, i)
                ex.symbols.append(
                    SymbolDraft(m.group("name"), f"{cls.qualified_name}.{m.group('name')}", "method", i + 1,
                                (end if end is not None else i) + 1, line.strip()[:240], cls.qualified_name)
                )
                have.add((i + 1, m.group("name")))
    ex.symbols.sort(key=lambda s: (s.start_line, -s.end_line))
    return ex


def _extract_markdown(text: str) -> Extraction:
    ex = Extraction(extractor="markdown-headings")
    lines = text.splitlines()
    heads: list[tuple[int, int, str]] = []
    fence = False
    for i, line in enumerate(lines):
        if line.lstrip().startswith(("```", "~~~")):
            fence = not fence
            continue
        if fence:
            continue
        m = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if m:
            heads.append((i, len(m.group(1)), m.group(2).strip()))
    path: list[tuple[int, str]] = []
    for idx, (i, level, title) in enumerate(heads):
        end = len(lines) - 1
        for j, lvl, _t in heads[idx + 1 :]:
            if lvl <= level:
                end = j - 1
                break
        while path and path[-1][0] >= level:
            path.pop()
        path.append((level, title))
        qn = " > ".join(t for _l, t in path)
        ex.symbols.append(SymbolDraft(title[:120], qn[:300], "heading", i + 1, end + 1, lines[i].strip()[:200],
                                      " > ".join(t for _l, t in path[:-1]) or None))
    for m in re.finditer(r"\[[^\]]*\]\((?P<t>(?!https?:|mailto:|#)[^)\s#]+)", text):
        ex.imports.append(ImportDraft(m.group("t"), text.count("\n", 0, m.start()) + 1))
    return ex


def _extract_imports_regex(text: str, language: str) -> list[ImportDraft]:
    pats = _IMPORT_PATTERNS.get(language)
    if not pats:
        return []
    out: list[ImportDraft] = []
    seen: set[str] = set()
    for i, line in enumerate(text.splitlines(), 1):
        if len(line) > 400:
            continue
        for rx in pats:
            m = rx.search(line) if language in ("javascript", "typescript", "vue", "svelte") else rx.match(line)
            if m:
                target = m.group("t")
                dots = m.groupdict().get("dots") or ""
                key = f"{dots}{target}"
                if key not in seen:
                    seen.add(key)
                    out.append(ImportDraft(target, i, level=len(dots)))
                break
    return out


def extract(language: str | None, text: str, *, path: str = "") -> Extraction:
    """Best-available extraction for a file. Never raises: failures are reported via Extraction.parse_error."""
    if language is None:
        return Extraction()
    try:
        if language == "python":
            return extract_python(text)
        if language == "markdown":
            return _extract_markdown(text)
        if language in CODE_LANGUAGES:
            error = None
            if language in ("javascript", "typescript"):
                from .tree_symbols import extract_tree

                dialect = "tsx" if language == "typescript" and path.lower().endswith(".tsx") else language
                try:
                    tree = extract_tree(dialect, text)
                except (ImportError, OSError, ValueError, TypeError) as exc:
                    error = f"tree-sitter unavailable: {exc}; used regex"
                else:
                    if tree is not None:
                        return tree
            ex = _extract_regex(text, language)
            ex.parse_error = error
            ex.imports = _extract_imports_regex(text, language)
            return ex
    except Exception as exc:  # extractor bugs must not break indexing of the file
        return Extraction(parse_error=f"extractor failed: {exc}")
    return Extraction()

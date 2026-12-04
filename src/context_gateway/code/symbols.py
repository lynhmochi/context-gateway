"""Symbol and import extraction: Python AST, optional JS/TS tree-sitter grammars, and regex fallback."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from .jvm_members import scan_java_members
from .lexmask import HEREDOC_ONLY_LANGUAGES, MASKED_LANGUAGES, mask_source

EXT_LANGUAGE: dict[str, str] = {
    ".py": "python", ".pyi": "python",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".gs": "javascript",  # Google Apps Script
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

_GO_TPARAMS = r"(?:\[\w+[\s,][^\]\n]*\])?"
_p("go", "struct", rf"^type\s+(?P<name>\w+)\s*{_GO_TPARAMS}\s*(?:=\s*)?struct\b")
_p("go", "interface", rf"^type\s+(?P<name>\w+)\s*{_GO_TPARAMS}\s*(?:=\s*)?interface\b")
_p("go", "type", rf"^type\s+(?P<name>\w+)\b\s*{_GO_TPARAMS}\s*(?:=\s*)?[^\s{{]")
_GO_GROUP_OPEN = re.compile(r"^type\s*\(")
_GO_RECEIVER = re.compile(r"\s*(?:\w+\s+)?\*?\s*(\w+)")
_GO_GROUP_ENTRY = re.compile(rf"^[ \t]+(?P<name>\w+)\b\s*{_GO_TPARAMS}\s*(?:=\s*)?(?P<rest>\S.*)?$")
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

_ANNOT = r"(?:@[\w.`$]+(?:\([^)]*\))?\s+)*"
_CLASS_MODS = {
    "java": "public|private|protected|abstract|final|static|sealed|non-sealed|strictfp",
    "csharp": "public|private|protected|internal|abstract|sealed|static|partial|readonly|ref|unsafe|new|file|required",
    "kotlin": "public|private|protected|internal|abstract|final|sealed|data|open|inner|expect|actual|annotation|value"
              "|external|inline|fun|companion|const",
    "scala": "public|private|protected|abstract|final|sealed|case|implicit|lazy|override|open|transparent|inline|opaque",
    "swift": "public|private|internal|fileprivate|open|final|indirect|package",
    "dart": "abstract|base|final|sealed|interface|mixin|macro",
}
_CLASS_KEYWORDS = {
    "java": "class|record",
    "csharp": r"class|record(?:\s+(?:class|struct))?|struct",
    "kotlin": "class|object",
    "scala": "class|object",
    "swift": "class|struct|actor|extension",
    "dart": r"class|mixin|extension(?:\s+type)?",
}
_TYPE_NAME = r"[A-Za-z_$][\w$]*"
for _lang, _mods in _CLASS_MODS.items():
    _m = rf"(?:(?:{_mods})(?:\[[\w.]+\])?\s+)*" if _lang == "scala" else rf"(?:(?:{_mods})\s+)*"
    _name = rf"(?P<name>(?!on\b|func\b|var\b|let\b)[A-Za-z_][\w.]*)" if _lang == "swift" else rf"(?P<name>(?!on\b|func\b|var\b|let\b){_TYPE_NAME})"
    _p(_lang, "class", rf"^\s*{_ANNOT}{_m}(?:{_CLASS_KEYWORDS[_lang]})\s+{_name}")
    _p(_lang, "interface", rf"^\s*{_ANNOT}{_m}@?(?:interface|protocol|trait)\s+(?P<name>{_TYPE_NAME})")
    _p(_lang, "enum", rf"^\s*{_ANNOT}{_m}enum(?:\s+class)?\s+(?P<name>{_TYPE_NAME})")
_KT_MODS = "public|private|protected|internal|override|suspend|inline|noinline|open|operator|abstract|final|infix|tailrec|external|expect|actual|const"
_p("kotlin", "function", rf"^\s*{_ANNOT}(?:(?:{_KT_MODS})\s+)*fun\s+(?:<.*?>\s+)?(?:[\w.<>?*, ]+\.)?(?P<name>\w+)\s*\(")
_SCALA_OP = r"[!#%&*+\-/:<=>?@\\^|~\u2190-\u21ff]+"
_p("scala", "function", rf"^\s*{_ANNOT}(?:(?:private|protected|override|final|implicit|inline|transparent|infix|abstract|open|sealed)(?:\[[\w.]+\])?\s+)*def\s+(?P<name>[A-Za-z_][\w$]*?_{_SCALA_OP}|[A-Za-z_][\w$]*|{_SCALA_OP}|`[^`\n]+`)")
_p("swift", "function", rf"^\s*{_ANNOT}(?:(?:public|private|internal|fileprivate|open|package|static|class|final|override|mutating|nonmutating|required|convenience|dynamic|prefix|postfix|infix|distributed)\s+)*func\s+(?P<name>[A-Za-z_]\w*|[/=\-+!*%<>&|^~?.]+)\s*[<(]")
_DART_MODS = r"(?:(?:static|external|abstract|final|const|late|factory)\s+)*"
_DART_NOT_CALL = r"(?!(?:return|await|throw|yield|assert|else|case|new|if|for|while)\b)"
_p("dart", "function", rf"^\s*{_DART_NOT_CALL}{_DART_MODS}(?:[\w<>?,.\[\]]+\s+)+(?P<name>[a-z_]\w*)\s*(?:<[^>(]*>)?\s*\((?:[^;]*\)\s*(?:async\*?\s*|sync\*\s*)?(?:\{{|=>)|(?:[^;{{]*[,(])?\s*$)")
_JAVA_METHOD = re.compile(
    r"^\s+(?:@\w+(?:\([^)]*\))?\s+)*(?:(?:public|private|protected|internal|static|final|abstract|override|virtual|async|synchronized|native|default|extern|new|unsafe)\s+)*"
    r"(?:[\w<>\[\],.?]+\s+)+(?P<name>[A-Za-z_]\w*)\s*\([^;{]*\)\s*(?:throws\s+[\w.,\s]+)?\s*(?:\{|=>|$)"
)

_CS_STMT = r"(?:new|return|throw|await|yield|else|case|using|var|goto|lock|operator|delegate|in|is|as|out|ref|params|this|base|where)"
_CS_MODS = r"(?:public|private|protected|internal|static|abstract|override|virtual|async|sealed|extern|unsafe|partial|readonly|required|file|new)"
_CS_ATTR = r"(?:\[[^\]]*\]\s*)*"
_CS_METHOD = re.compile(
    rf"^\s+{_CS_ATTR}(?P<mods>(?:{_CS_MODS}\s+)*)"
    rf"(?:(?!{_CS_STMT}\b)\w[\w<>\[\],.?:]*\s+)+"
    r"(?:[A-Za-z_][\w<>,]*\.)*(?P<name>[A-Za-z_]\w*)\s*(?:<[^>(]*>)?\s*"
    r"\((?:[^;{]*\)\s*(?:where\b[^;{]*)?(?P<end>\{|=>|;|$)|[^;{)]*$)"
)
_CS_CTOR = re.compile(
    rf"^\s+{_CS_ATTR}(?:(?:public|private|protected|internal|static|extern|unsafe)\s+)+~?(?P<name>[A-Za-z_]\w*)\s*\("
    r"(?:[^;{]*\)\s*(?::\s*(?:(?:base|this)\s*\(.*)?)?(?:\{|=>|$)|[^;{)]*$)"
)
_p("c", "struct", r"^\s*(?:typedef\s+)?struct\s+(?P<name>[A-Za-z_]\w*)\s*(?:\{|$)")
_p("c", "enum", r"^\s*(?:typedef\s+)?enum\s+(?P<name>[A-Za-z_]\w*)\s*(?:\{|$)")
_p("cpp", "class", r"^\s*(?:template\s*<[^>]*>\s*)?(?:class|struct)\s+(?P<name>[A-Za-z_]\w*)\s*(?:final\s*)?(?:[:{]|$)")
_p("cpp", "enum", r"^\s*enum(?:\s+class)?\s+(?P<name>[A-Za-z_]\w*)")
_p("cpp", "namespace", r"^\s*namespace\s+(?P<name>[A-Za-z_][\w:]*)\s*\{")
_C_NAME = r"(?:[A-Za-z_]\w*(?:<[^<>()]*>)?::)*(?:~?[A-Za-z_]\w*|operator\s*(?:\(\)|[^\s\w(]+))"
_C_FUNC = re.compile(
    r"^\s*(?:\[\[[^\]]*\]\]\s*)*(?:(?:extern\s*\"[^\"]*\"|static|inline|extern|virtual|constexpr|consteval|explicit|friend"
    r"|template\s*<[^>]*>)\s*)*"
    rf"(?P<ret>[A-Za-z_][\w:<>\*&\s,]*?[\s\*&]+)?(?P<name>{_C_NAME})\s*\("
)
_C_SCOPE_HEAD = re.compile(
    r"^\s*(?:template\s*<.*?>\s*)?(?:(?:extern\s*\"[^\"]*\"|(?:inline\s+)?namespace\b.*)|(?:class|struct|union|enum)\b[^()]*)$", re.S
)
_C_CLASS_HEAD = re.compile(r"\b(?:class|struct|union)\s+(?:\[\[[^\]]*\]\]\s*)*(?:\w+\s+)*?(?P<n>[A-Za-z_]\w*)\s*(?:final\b)?\s*(?::[^{]*)?$")
_EVENT_C = re.compile(r"[{};]")


def _c_decl_scopes(mlines: list[str]) -> tuple[list[bool], list[str | None]] | None:
    """Per line: is its start at declaration scope (file, namespace, class/struct, extern "C"), and the innermost
    class name. None when the braces do not balance, so callers fall back to indentation."""
    text = "\n".join(mlines)
    stack: list[tuple[bool, str | None]] = []
    line_starts = [0]
    for ln in mlines:
        line_starts.append(line_starts[-1] + len(ln) + 1)
    decl = [True] * len(mlines)
    cls: list[str | None] = [None] * len(mlines)
    hstart = 0
    line_idx = 0

    def fill(upto: int) -> None:
        nonlocal line_idx
        while line_idx < len(mlines) and line_starts[line_idx] <= upto:
            decl[line_idx] = all(s for s, _n in stack)
            cls[line_idx] = next((n for s, n in reversed(stack) if n), None) if decl[line_idx] else None
            line_idx += 1

    for m in _EVENT_C.finditer(text):
        fill(m.start())
        ch = m.group()
        if ch == "{":
            header = text[hstart : m.start()]
            if _C_SCOPE_HEAD.match(header):
                named = _C_CLASS_HEAD.search(header)
                stack.append((True, named.group("n") if named else None))
            else:
                stack.append((False, None))
            hstart = m.end()
        elif ch == "}":
            if not stack:
                return None
            stack.pop()
            hstart = m.end()
        else:
            hstart = m.end()
    fill(len(text))
    return (decl, cls) if not stack else None


def _c_opens_body(mlines: list[str], i: int) -> bool:
    window = "\n".join(mlines[i : i + 24])
    m = re.search(r"[{;]", window)
    return m is not None and m.group() == "{"
for _lang in ("c", "cpp"):
    _PATTERNS.setdefault(_lang, [])

_p("ruby", "class", r"^\s*class\s+(?P<name>[A-Z]\w*(?:::\w+)*)")
_p("ruby", "module", r"^\s*module\s+(?P<name>[A-Z]\w*(?:::\w+)*)")
_RB_OP = r"\[\]=?|<=>|===?|=~|!=|!~|\*\*|<<|>>|<=|>=|[-+!~]@?|[*/%<>^&|]"
_p("ruby", "function", r"^\s*(?:(?:private|public|protected|module_function|private_class_method|public_class_method)\s+)?"
   r"def\s+(?:@{0,2}[A-Za-z_]\w*\.)?(?P<name>\w+[?!=]?|" + _RB_OP + ")")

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


def _brace_end_masked(lines: list[str], start: int) -> int | None:
    """Like `_brace_end` for comment/literal-masked lines; spans multi-line signatures, stops at a bodiless `;`."""
    depth = 0
    parens = 0
    opened = False
    for i in range(start, len(lines)):
        line = lines[i]
        if opened and "{" not in line and "}" not in line:
            continue
        for ch in line:
            if ch == "{":
                depth += 1
                opened = True
            elif ch == "}":
                depth -= 1
                if opened and depth <= 0:
                    return i
            elif not opened:
                if ch == "(":
                    parens += 1
                elif ch == ")":
                    parens -= 1
                elif ch == ";" and parens <= 0:
                    return None
        if not opened and i >= start + (60 if parens > 0 else 8):
            return None
    return None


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
    masked = language in MASKED_LANGUAGES
    mlines = mask_source(text, language).splitlines() if masked or language in HEREDOC_ONLY_LANGUAGES else lines
    if len(mlines) != len(lines):
        masked, mlines = False, lines
    pats = _PATTERNS.get(language, [])
    found: list[tuple[int, str, str, re.Match[str]]] = []
    group_open = False
    group_depth = 0
    c_decl = _c_decl_scopes(mlines) if language in ("c", "cpp") else None
    for i, line in enumerate(mlines):
        if len(lines[i]) > 400:
            continue
        if language == "go":
            if group_open:
                entry = _GO_GROUP_ENTRY.match(line) if group_depth == 0 else None
                if group_depth == 0 and line.startswith(")"):
                    group_open = False
                group_depth += line.count("{") - line.count("}")
                if entry and entry.group("rest"):
                    rest = entry.group("rest")
                    kind = "struct" if rest.startswith("struct") else "interface" if rest.startswith("interface") else "type"
                    found.append((i, kind, entry.group("name"), entry))
                continue
            if _GO_GROUP_OPEN.match(line) and line.rstrip().endswith("("):
                group_open, group_depth = True, 0
                continue
        for kind, rx in pats:
            m = rx.match(line)
            if m:
                found.append((i, kind, m.group("name"), m))
                break
        else:
            if language in ("c", "cpp") and "(" in line and not line.rstrip().endswith(";") and (
                    c_decl[0][i] if c_decl is not None else _indent(line) == 0):
                m = _C_FUNC.match(line)
                if m and m.group("name").split("::")[-1] not in _CONTROL and not line.lstrip().startswith(("#", "//", "*", "/*")):
                    short = m.group("name").split("::")
                    ctor_ok = m.group("ret") is None and (
                        short[-1].lstrip("~") == (short[-2] if len(short) > 1 else (c_decl[1][i] if c_decl else None)))
                    if (m.group("ret") is not None or ctor_ok) and _c_opens_body(mlines, i):
                        found.append((i, "function", m.group("name"), m))
    class_like = {"class", "interface", "struct", "trait", "impl", "module", "enum", "namespace"}
    # compute spans for container kinds first so methods can be attached
    spans: list[tuple[int, int, str, str]] = []  # start, end, kind, qualified name
    for i, kind, name, _m in found:
        if language == "ruby":
            end = _end_by_indent(mlines, i, _RUBY_END)
        elif language in BRACE_LANGUAGES:
            if language == "go" and kind == "type":
                end = i
            else:
                end = _brace_end_masked(mlines, i) if masked else _brace_end(lines, i)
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
            recv = _GO_RECEIVER.match(m.group("recv"))
            ex.symbols[-1].parent = recv.group(1) if recv else None
            if ex.symbols[-1].parent:
                ex.symbols[-1].qualified_name = f"{ex.symbols[-1].parent}.{name}"
    # method detection inside class bodies for brace languages
    if language == "java" and masked:
        for jm in scan_java_members(mlines):
            ex.symbols.append(SymbolDraft(jm.name, jm.qualified_name, "method", jm.start_line, jm.end_line,
                                          lines[jm.start_line - 1].strip()[:240], jm.parent))
    method_rx = _JS_METHOD if language in ("javascript", "typescript", "vue", "svelte") else (
        _JAVA_METHOD if language == "java" and not masked else None
    )
    if language == "csharp":
        have = {(s.start_line, s.name) for s in ex.symbols}
        # innermost types first, so a nested type's members are not claimed by the enclosing type
        for cls in sorted((s for s in ex.symbols if s.kind in ("class", "interface")), key=lambda s: -s.start_line):
            short = cls.name
            for i in range(cls.start_line, min(cls.end_line, len(lines))):
                line = mlines[i]
                if _indent(line) <= _indent(lines[cls.start_line - 1]):
                    continue
                m = _CS_METHOD.match(line)
                if m is not None and m.group("end") == ";" and "=>" not in line and cls.kind != "interface" and not re.search(
                        r"\b(?:abstract|extern|partial)\b", m.group("mods")):
                    m = None
                if m is None:
                    m = _CS_CTOR.match(line)
                    if m is not None and m.group("name") != short:
                        m = None
                if not m or m.group("name") in _CONTROL or (i + 1, m.group("name")) in have:
                    continue
                end = _brace_end_masked(mlines, i)
                ex.symbols.append(
                    SymbolDraft(m.group("name"), f"{cls.qualified_name}.{m.group('name')}", "method", i + 1,
                                (end if end is not None else i) + 1, lines[i].strip()[:240], cls.qualified_name)
                )
                have.add((i + 1, m.group("name")))
    elif method_rx is not None:
        have = {(s.start_line, s.name) for s in ex.symbols}
        for cls in [s for s in ex.symbols if s.kind in ("class", "interface")]:
            for i in range(cls.start_line, min(cls.end_line, len(lines))):
                line = mlines[i]
                m = method_rx.match(line)
                if not m or m.group("name") in _CONTROL or (i + 1, m.group("name")) in have:
                    continue
                if _indent(line) <= _indent(lines[cls.start_line - 1]):
                    continue
                end = _brace_end_masked(mlines, i) if masked else _brace_end(lines, i)
                ex.symbols.append(
                    SymbolDraft(m.group("name"), f"{cls.qualified_name}.{m.group('name')}", "method", i + 1,
                                (end if end is not None else i) + 1, lines[i].strip()[:240], cls.qualified_name)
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

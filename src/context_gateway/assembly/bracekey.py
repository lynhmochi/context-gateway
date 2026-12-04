"""Experimental token-stream digest for brace languages, disabled by default.

Equal digests do not prove runtime equivalence: source spelling and line positions can be observed outside a chunk.

Ignored: horizontal whitespace between tokens, indentation, trailing whitespace and runs of blank lines.
Kept exactly: identifiers, numbers (so `1e-5`/`1e-6`, `0xFF`/`0xff` differ), case, string/char/template literals and
comments, and the position of every line break (ASI and preprocessor lines depend on it). A space is also kept
where removing it could glue two tokens together (`a - -b` vs `a--b`, `x in y`). Anything the lexer is unsure about
(unterminated literals, JSX, interpolated strings, nested templates, C++ raw strings) returns None, so the caller
keeps the text instead of guessing.

Some constructs let code outside the chunk observe layout, so they are compared more strictly:
* C/C++ (macros may come from an include, so a call cannot be told from a macro): whether whitespace exists between
  two tokens inside parentheses is kept, because `#x` stringifies `STR(a+b)` and `STR(a + b)` differently, and the
  number of blank lines is kept because `__LINE__` (reached through `assert`, logging macros, ...) counts them.
* C#: the same parenthesis rule (`[CallerArgumentExpression]` captures argument text) and, when the text mentions
  `CallerLineNumber` or `#line`, blank lines are kept.
* Rust: spacing inside `name!(...)`/`[...]`/`{...}` macro invocations (`stringify!`), and blank lines when `line!()` appears.
* Any language that mentions `__LINE__`: blank lines are kept.
Reflection that reads source text (JavaScript `Function.prototype.toString`), exact C# argument spacing and
indirect line-number observers are not fully modelled. This is an unsafe opt-in, not the audited default rule.
"""

from __future__ import annotations

import hashlib
import re

from .layout import layout_key

# Swift (whitespace-sensitive operators), PHP, Ruby, shell, YAML etc. are intentionally absent.
BRACE_DEDUP_LANGUAGES = frozenset({"javascript", "typescript", "java", "go", "rust", "c", "cpp", "csharp", "kotlin"})

_PUNCT = frozenset("(){}[];,")
_OPS = frozenset("+-*/%&|^!~<>=?:@#\\")
_JS_REGEX_AFTER = frozenset({"return", "typeof", "case", "do", "else", "in", "of", "instanceof", "new", "delete",
                             "void", "throw", "yield", "await"})
_CONTROL_KEYWORDS = frozenset({"if", "while", "for", "with", "await"})
_JSX = re.compile(r"</[A-Za-z>]|/>")
_RUST_CHAR = re.compile(r"'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]+\}|.)|[^\\'\n])'")
_TRIPLE_QUOTE_LANGUAGES = frozenset({"java", "kotlin", "csharp"})
_NESTED_COMMENT_LANGUAGES = frozenset({"rust", "kotlin"})
_PREPROCESSOR_LANGUAGES = frozenset({"c", "cpp", "csharp"})
_PAREN_SPACING_LANGUAGES = frozenset({"c", "cpp", "csharp"})
_ALWAYS_KEEP_LINES = frozenset({"c", "cpp"})
_LINE_REFERENCE = re.compile(r"__LINE__|\bline\s*!|CallerLineNumber|^[ \t]*#[ \t]*line\b", re.MULTILINE)


class _Unknown(Exception):
    """The text uses a construct this lexer does not model; equivalence cannot be established."""


def _kind(ch: str) -> str:
    if ch.isalnum() or ch in "_$":
        return "w"
    if ch == ".":
        return "d"
    if ch in _PUNCT:
        return "p"
    return "o"


def _glues(toks: list[tuple[str, str]], kind: str, text: str) -> bool:
    """True when two adjacent tokens would merge or change meaning if the space between them were removed."""
    ka, atext = toks[-1]
    if ka == kind == "o" or ka == kind == "w":
        return True
    if "d" in (ka, kind):
        if ka == kind == "d" or "o" in (ka, kind):
            return True
        # `1 .toString()` and `1.toString()` differ (so does `1. x`), `a .b` and `a.b` do not
        word = atext if ka == "w" else text
        before = toks[-2][1] if ka == "d" and len(toks) > 1 else ""
        return word[:1].isdigit() or before[:1].isdigit()
    return "s" in (ka, kind) and "w" in (ka, kind)


def _read_quoted(src: str, i: int, quote: str, language: str) -> int:
    """Index just past the closing quote of a string/char literal that starts at src[i]."""
    j = i + 1
    n = len(src)
    while j < n:
        c = src[j]
        if c == "\\":
            j += 2
            continue
        if c == quote:
            if language == "kotlin" and "${" in src[i:j]:
                raise _Unknown("interpolated string")
            return j + 1
        if c == "\n" and language != "rust":
            raise _Unknown("unterminated literal")
        j += 1
    raise _Unknown("unterminated literal")


def _read_until(src: str, terminator: str, start: int) -> int:
    end = src.find(terminator, start)
    if end < 0:
        raise _Unknown("unterminated literal")
    return end + len(terminator)


def _rust_raw_hashes(src: str, i: int) -> int | None:
    """Number of `#` of a Rust raw string (`r"`, `br#"`) whose quote is at src[i], else None."""
    j = i
    while j > 0 and src[j - 1] == "#":
        j -= 1
    if j == 0 or src[j - 1] != "r":
        return None
    k = j - 2
    if k >= 0 and src[k] == "b":
        k -= 1
    if k >= 0 and (src[k].isalnum() or src[k] == "_"):
        return None
    return i - j


def _read_template(src: str, i: int) -> int:
    depth, j, n = 0, i + 1, len(src)
    while j < n:
        c = src[j]
        if c == "\\":
            j += 2
            continue
        if depth == 0 and c == "`":
            return j + 1
        if c == "`":
            raise _Unknown("nested template literal")
        if c == "$" and src[j + 1:j + 2] == "{":
            depth += 1
            j += 2
            continue
        if depth and c == "{":
            depth += 1
        elif depth and c == "}":
            depth -= 1
        j += 1
    raise _Unknown("unterminated literal")


def _read_block_comment(src: str, i: int, language: str) -> int:
    nested = language in _NESTED_COMMENT_LANGUAGES
    depth, j = 1, i + 2
    while j < len(src):
        if nested and src.startswith("/*", j):
            depth += 1
            j += 2
        elif src.startswith("*/", j):
            depth -= 1
            j += 2
            if depth == 0:
                return j
        else:
            j += 1
    raise _Unknown("unterminated comment")


def _read_regex(src: str, i: int) -> int:
    j, in_class, n = i + 1, False, len(src)
    while j < n:
        c = src[j]
        if c == "\n":
            break
        if c == "\\":
            j += 2
            continue
        if c == "[":
            in_class = True
        elif c == "]":
            in_class = False
        elif c == "/" and not in_class:
            j += 1
            while j < n and _kind(src[j]) == "w":
                j += 1
            return j
        j += 1
    raise _Unknown("unterminated regex")


def _lex(src: str, language: str, *, keep_blank_lines: bool = False) -> list[tuple[str, str]]:
    js = language in ("javascript", "typescript")
    paren_spacing = language in _PAREN_SPACING_LANGUAGES
    rust_macros = language == "rust"
    sig_stack: list[bool] = []  # parallel to depth_stack: groups whose inner spacing is observable by a macro
    sig_depth = 0
    toks: list[tuple[str, str]] = []
    depth_stack: list[str] = []
    ctrl_stack: list[bool] = []  # parallel to depth_stack: True for the parens of if/while/for/with
    ctrl_close = False  # the previous token closed such a paren, so a following slash starts a regex
    pairs = {")": "(", "]": "[", "}": "{"}
    i, n = 0, len(src)
    space = False
    line_start = True

    def emit(kind: str, text: str) -> None:
        nonlocal space
        if space and toks and toks[-1][0] != "n" and (sig_depth > 0 or _glues(toks, kind, text)):
            toks.append(("m", " "))
        toks.append((kind, text))
        space = False

    while i < n:
        c = src[i]
        if c in " \t\f":
            space = True
            i += 1
            continue
        if c == "\n":
            if toks and (keep_blank_lines or toks[-1][0] != "n"):
                toks.append(("n", ""))
            space, line_start = False, True
            i += 1
            continue
        if c.isspace() or ord(c) < 32:
            raise _Unknown("unusual whitespace or control character")
        if line_start and c == "#" and language in _PREPROCESSOR_LANGUAGES:
            end = i
            while True:
                nl = src.find("\n", end)
                end = n if nl < 0 else nl
                if end == n or not src[i:end].rstrip().endswith("\\"):
                    break
                end += 1
            toks.append(("s", "\n".join(part.strip() for part in src[i:end].split("\n"))))
            i, space, line_start = end, False, False
            continue
        line_start = False
        was_ctrl_close, ctrl_close = ctrl_close, False
        two = src[i:i + 2]
        if two == "//":
            end = src.find("\n", i)
            end = n if end < 0 else end
            emit("c", src[i:end].rstrip())
            i = end
            continue
        if two == "/*":
            end = _read_block_comment(src, i, language)
            emit("c", src[i:end])
            i = end
            continue
        if c == "/" and js:
            prev = toks[-1] if toks else ("n", "")
            if prev[0] == "m":
                prev = toks[-2]
            # Only an operand before the slash makes it a division; anything unsure is lexed as a verbatim regex
            # (stricter, never looser) or rejected if no closing slash follows on the line.
            division = ((prev[0] == "w" and prev[1] not in _JS_REGEX_AFTER) or prev[0] == "s" or prev[1] == "]"
                        or (prev[1] == ")" and not was_ctrl_close))
            if not division:
                end = _read_regex(src, i)
                emit("s", src[i:end])
                i = end
                continue
        if c == '"':
            before = src[i - 1] if i else ""
            raw_hashes = _rust_raw_hashes(src, i) if language == "rust" else None
            if src.startswith('"""', i) and raw_hashes is None:
                if language not in _TRIPLE_QUOTE_LANGUAGES:
                    raise _Unknown("triple quote")
                end = _read_until(src, '"""', i + 3)
            elif language == "csharp" and before == "$":
                raise _Unknown("interpolated string")
            elif language == "csharp" and before == "@":
                j = i + 1
                while True:
                    end = src.find('"', j)
                    if end < 0:
                        raise _Unknown("unterminated literal")
                    if src[end + 1:end + 2] == '"':
                        j = end + 2
                        continue
                    end += 1
                    break
            elif raw_hashes is not None:
                end = _read_until(src, '"' + "#" * raw_hashes, i + 1)
            elif language in ("c", "cpp") and before == "R":
                raise _Unknown("raw string")
            else:
                end = _read_quoted(src, i, '"', language)
            emit("s", src[i:end])
            i = end
            continue
        if c == "'":
            if language == "rust":
                m = _RUST_CHAR.match(src, i)
                if m is None:  # a lifetime such as 'a or 'static
                    emit("o", c)
                    i += 1
                    continue
                end = m.end()
            else:
                end = _read_quoted(src, i, "'", language)
            emit("s", src[i:end])
            i = end
            continue
        if c == "`":
            end = _read_template(src, i) if js else _read_until(src, "`", i + 1)
            emit("s", src[i:end])
            i = end
            continue
        kind = _kind(c)
        if kind == "w":
            j = i + 1
            while j < n and _kind(src[j]) == "w":
                j += 1
            emit("w", src[i:j])
            i = j
            continue
        opens_sig = False
        if c in "([{":
            real = [t for t in toks[-4:] if t[0] != "m"]
            word = real[-1] if real else None
            ctrl_stack.append(c == "(" and word is not None and word[0] == "w" and word[1] in _CONTROL_KEYWORDS)
            depth_stack.append(c)
            opens_sig = (c == "(" and paren_spacing) or (
                rust_macros and len(real) >= 2 and real[-1] == ("o", "!") and real[-2][0] == "w")
            sig_stack.append(opens_sig)
        elif c in ")]}":
            if not depth_stack or depth_stack.pop() != pairs[c]:
                raise _Unknown("unbalanced brackets")
            ctrl_close = ctrl_stack.pop() and c == ")"
            sig_depth -= sig_stack.pop()
        emit(kind, c)
        sig_depth += opens_sig
        i += 1
    if depth_stack:
        raise _Unknown("unbalanced brackets")
    return toks


def brace_token_key(text: str, language: str | None) -> str | None:
    """Experimental layout digest, or None for unsupported syntax; equality is not a semantic guarantee."""
    if language not in BRACE_DEDUP_LANGUAGES:
        return None
    src = layout_key(text)
    if not src:
        return None
    if language in ("javascript", "typescript") and _JSX.search(src):
        return None
    try:
        tokens = _lex(src, language, keep_blank_lines=language in _ALWAYS_KEEP_LINES or bool(_LINE_REFERENCE.search(src)))
    except _Unknown:
        return None
    h = hashlib.sha256(language.encode())
    for kind, value in tokens:
        h.update(f"{kind}:{len(value)}:{value}\n".encode("utf-8", "surrogatepass"))
    return h.hexdigest()

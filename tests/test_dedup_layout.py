"""Audited byte-exact defaults and the explicitly unsafe brace-layout experiment.

Spelling is observable by code outside the chunk (Function.prototype.toString, C# CallerArgumentExpression, C `#x`
stringification, __LINE__/line!/CallerLineNumber), so no token-equality rule was found that is safe without a
per-language semantic oracle. Default dedup keeps those differences; opting in accepts the documented risk."""

from __future__ import annotations

import pytest

from context_gateway.assembly.dedup import DupIndex
from context_gateway.config import Settings


def kind(a: str, b: str, language: str | None, *, experimental: bool = False) -> str | None:
    idx = DupIndex(experimental_brace_dedup=experimental)
    idx.add("a", a, language=language)
    verdict = idx.check("b", b, language=language)
    return verdict.kind if verdict else None


JS = 'function f(a, b) {\n  if (a > b) { return a + b; }\n  return "x  y";\n}\n'
GO = 'type T struct {\n\tName string `json:"name  x"`\n}\n\nfunc f(a int) int {\n\treturn a * 2\n}\n'
RUST = "fn f<'a>(x: &'a str) -> &'a str {\n    let r = r\"C:\\dir\\\";\n    x\n}\n"
C = '#define F(x) x\nint f(int a) {\n    return a / 2; /* half */\n}\n'
JAVA = 'class A {\n  String s = """\n      a  b\n      """;\n  int f() { return 1; }\n}\n'
CS = 'class A {\n  string s = @"a  b";\n  int F() { return 1; }\n}\n'
KT = 'fun f(a: Int): Int {\n    return a + 1\n}\n'
STR = "#define STR(x) #x\nconst char *s = STR(a + b);\n"
ASSERTS = "#include <assert.h>\nvoid f(void) {\n  assert(x);\n\n  assert(y);\n}\n"

# formatting-only variants: deliberately NOT dropped (see the module docstring)
SAME_LAYOUT = [
    ("javascript", JS, 'function f(a,b){\n\tif (a>b) { return a+b; }\n\treturn "x  y";\n}'),
    ("javascript", JS, '\n\nfunction f( a , b ) {\r\n        if(a > b){return a +b;}\n\n\n    return "x  y";   \n}\n\n'),
    ("javascript", "if (a) /x y/.test(b);\nconst r = /[/ ]+/g;\nconst h = (a + b) / 2 / 3;\n", "if(a)  /x y/.test(b);\nconst  r=/[/ ]+/g;\nconst h=(a+b)/2/3;\n"),
    ("typescript", "const n: Array<string> = [];\nexport {n};\n", "const   n:Array<string> = [];\n    export { n };\n"),
    ("javascript", "this.npm.config.set(a . b);\n", "this .npm . config.set(a.b);\n"),
    ("go", GO, 'type T struct {\n    Name   string `json:"name  x"`\n}\nfunc f(a int) int {\n  return a*2\n}\n'),
    ("rust", RUST, "fn f<'a>(x: &'a str) -> &'a str {\n  let r = r\"C:\\dir\\\";\n  x\n}"),
    ("c", C, '#define F(x) x\nint f(int a){\n\treturn a/2; /* half */\n}'),
    ("java", JAVA, 'class A {\n    String s = """\n      a  b\n      """;\n    int f() {return 1;}\n}\n'),
    ("csharp", CS, 'class A {\n    string s = @"a  b";\n    int F() { return 1; }\n}'),
    ("kotlin", KT, "fun f(a:Int):Int {\n  return a+1\n}"),
    # C `#x` collapses runs of blanks, but the macro may come from an include, so even this is kept
    ("c", STR, STR.replace("STR(a + b)", "STR(a  +  b)")),
    ("c", STR, STR.replace("STR(a + b)", "STR (a + b)")),
    ("c", "int f(int a) {\n  return a*2;\n}\n", "int f(int a){\n\treturn a  *  2;\n}\n"),
    ("csharp", "var n = a+b;\nF(a + b);\n", "var   n = a + b;\nF(a  +  b);\n"),
    ("rust", "let n=a+b;\nlet m = f!(a + b);\n", "let n = a + b;\nlet m = f!(a  +  b);\n"),
    ("javascript", "const a = 1;\n\nconst b = 2;\n", "const a = 1;\n\n\n\nconst b = 2;\n"),
]

OBSERVABLE_LAYOUT = [
    ("javascript", "function f(){ return f.toString(); }", "function f(){return f.toString();}"),
    ("csharp", "var s = Cap(a + b);\n", "var s = Cap(a  +  b);\n"),
    ("csharp", "var l = Line();\n\nvar m = Line();\n", "var l = Line();\nvar m = Line();\n"),
]

CONTENT_CHANGES = [
    # (language, base, variant): each differs in content, case, a literal, a number or a line break
    ("javascript", JS, JS.replace('"x  y"', '"x y"')),
    ("javascript", JS, JS.replace("a > b", "a >= b")),
    ("javascript", JS, JS.replace("a + b", "A + b")),
    ("javascript", JS, JS.replace("return a + b;", "return a + b;\n   ")),
    ("javascript", JS, JS.replace("{ return a + b; }", "{\n return a + b; }")),
    ("javascript", JS, JS.replace("return a", "return\na")),
    ("javascript", "const x = 1e-5;\n", "const x = 1e-6;\n"),
    ("javascript", "const x = 0xFF;\n", "const x = 0xff;\n"),
    ("javascript", "const x = 10;\n", "const x = 1.0;\n"),
    ("javascript", "// keep  this\nconst x = 1;\n", "// keep this\nconst x = 1;\n"),
    ("javascript", "const t = `a  b`;\n", "const t = `a b`;\n"),
    ("javascript", "const t = `a ${x  + 1} b`;\n", "const t = `a ${x + 1} b`;\n"),
    ("javascript", "const r = /a b/;\n", "const r = /a  b/;\n"),
    ("javascript", "if (a) /x y/.test(b);\n", "if (a) /x  y/.test(b);\n"),
    ("javascript", "x = y\n  /[ ]/g.test(z);\n", "x = y\n  /[  ]/g.test(z);\n"),
    ("javascript", "const e = <p> hi  there </p>;\n", "const e = <p> hi there </p>;\n"),
    ("javascript", "x = a - -b;\n", "x = a--b;\n"),
    ("javascript", "x = a + +b;\n", "x = a++b;\n"),
    ("javascript", "x = 1 .toString();\n", "x = 1.toString();\n"),
    ("javascript", "x = 1. toString();\n", "x = 1.toString();\n"),
    ("rust", "let y = t.0;\n", "let y = t. 0;\n"),
    ("javascript", "f(...a);\n", "f(. ..a);\n"),
    ("javascript", "x = typeof y;\n", "x = typeofy;\n"),
    ("javascript", 'x = "a";\n', "x = 'a';\n"),
    ("go", GO, GO.replace('name  x', 'name x')),
    ("go", GO, GO.replace("a * 2", "a * 3")),
    ("go", "x := a <-ch\n", "x := a < -ch\n"),
    ("rust", RUST, RUST.replace('C:\\dir\\"', 'C:\\dir\\\\"')),
    ("rust", RUST, RUST.replace("'a str", "'b str")),
    ("rust", "let c = 'a';\n", "let c = 'A';\n"),
    ("c", C, C.replace("#define F(x) x", "#define F (x) x")),
    ("c", C, C.replace("a / 2", "a / 3")),
    ("c", C, C.replace("/* half */", "/* half  */")),
    ("c", "int y = a / *p;\n", "int y = a /*p;\n*/ 1;\n"),
    ("c", 'char *s = R"x(a  b)x";\n', 'char *s = R"x(a b)x";\n'),
    ("java", JAVA, JAVA.replace("a  b", "a b")),
    ("java", JAVA, JAVA.replace("      a  b", "     a  b")),
    ("csharp", CS, CS.replace("a  b", "a b")),
    ("csharp", 'var s = $"a {x  + 1}";\n', 'var s = $"a {x + 1}";\n'),
    ("kotlin", 'val s = "a ${f(" x")}"\n', 'val s = "a ${f("x")}"\n'),
    ("kotlin", KT, KT.replace("a + 1", "a + 2")),
    ("kotlin", KT, KT.replace("fun f", "Fun f")),
    # reproduced with real runtimes: Node `f.toString()` returns the exact source text, C# CallerArgumentExpression
    # yields "a + b" vs "a  +  b" and CallerLineNumber counts blank lines, C `#x` keeps spelling
    *OBSERVABLE_LAYOUT,
    # C/C++: `#x` stringifies the argument text, and a macro from an include cannot be ruled out
    ("c", STR, STR.replace("STR(a + b)", "STR(a+b)")),
    ("cpp", STR, STR.replace("STR(a + b)", "STR(a+ b)")),
    ("c", STR, STR.replace("STR(a + b)", "STR((a + b))")),
    ("c", STR, STR.replace("STR(a + b)", "STR((a)+ (b))")),
    # C/C++: `__LINE__` (directly or via assert/logging macros) counts blank lines
    ("c", ASSERTS, ASSERTS.replace("\n\n", "\n\n\n")),
    ("cpp", ASSERTS, ASSERTS.replace("\n\n", "\n")),
    ("c", "int l = __LINE__;\n\nint m = 1;\n", "int l = __LINE__;\nint m = 1;\n"),
    # explicit source-location constructs make blank lines significant in other languages too
    ("csharp", "void F([CallerLineNumber] int n = 0) {}\n\nint x;\n", "void F([CallerLineNumber] int n = 0) {}\nint x;\n"),
    ("csharp", "#line 10\nint x;\n\nint y;\n", "#line 10\nint x;\nint y;\n"),
    ("rust", "let n = line!();\n\nlet m = 1;\n", "let n = line!();\nlet m = 1;\n"),
    ("javascript", "const l = __LINE__;\n\nconst m = 1;\n", "const l = __LINE__;\nconst m = 1;\n"),
    # source-text capture: `[CallerArgumentExpression]` in C#, `stringify!` in Rust
    ("csharp", "Debug.Assert(a+b > 0);\n", "Debug.Assert(a + b > 0);\n"),
    ("rust", "let s = stringify!(a+b);\n", "let s = stringify!(a + b);\n"),
    ("rust", "let s = m![a+b];\n", "let s = m![a + b];\n"),
    ("rust", "let s = m!{a+b};\n", "let s = m!{a + b};\n"),
]


@pytest.mark.parametrize("language,base,variant", SAME_LAYOUT)
@pytest.mark.parametrize("experimental", [False, True])
def test_layout_only_variants_require_experimental_opt_in(language, base, variant, experimental):
    assert base != variant
    verdict = kind(base, variant, language, experimental=experimental)
    if experimental:
        assert verdict == "normalized_duplicate"
    else:
        assert verdict in (None, "similar_but_different")


@pytest.mark.parametrize("language,base,variant", CONTENT_CHANGES)
def test_content_case_literal_and_line_break_variants_are_never_dropped(language, base, variant):
    assert base != variant
    assert kind(base, variant, language) in (None, "similar_but_different")


@pytest.mark.parametrize("language,base,variant", [c for c in CONTENT_CHANGES if c not in OBSERVABLE_LAYOUT])
def test_experimental_lexer_preserves_modelled_content_changes(language, base, variant):
    assert kind(base, variant, language, experimental=True) in (None, "similar_but_different")


@pytest.mark.parametrize("language,base,variant", OBSERVABLE_LAYOUT)
def test_experimental_rule_does_not_guarantee_observable_equivalence(language, base, variant):
    assert kind(base, variant, language) in (None, "similar_but_different")
    assert kind(base, variant, language, experimental=True) == "normalized_duplicate"


@pytest.mark.parametrize("language", [None, "yaml", "markdown", "swift", "php", "ruby", "shell", "vue"])
def test_languages_without_a_lexer_keep_indentation_and_spacing_variants(language):
    a = "if x:\n    y = 1\n"
    b = "if x:\n  y = 1\n"
    assert kind(a, b, language) in (None, "similar_but_different")
    assert kind("a b\n", "a  b\n", language) in (None, "similar_but_different")


def test_code_is_dropped_only_as_exact_bytes():
    assert Settings().assembly.experimental_brace_dedup is False
    for language in ("javascript", "python", "yaml"):
        assert kind(JS, JS, language) == "exact_duplicate"
        assert kind(JS, "\n\n" + JS.replace("\n", "\r\n").rstrip() + "\n\n", language) in (None, "similar_but_different")
    for language in (None, "markdown", "text"):  # prose: line endings and outer blank lines are not content
        assert kind("Intro\nBody text\n", "\r\nIntro\r\nBody text  \r\n\r\n", language) == "normalized_duplicate"


@pytest.mark.parametrize("experimental", [False, True])
def test_python_layout_variants_with_different_observable_line_numbers_are_kept(experimental):
    original = "import sys\ndef source_line():\n    return sys._getframe().f_lineno\n"
    variants = [original, "\n" + original, original.replace("    return", "\n    return"),
                original.replace("():", "( ):"), original.replace("\n", "\r\n")]
    lines = []
    for text in variants[:3]:
        ns: dict = {}
        exec(compile(text, "<dedup-fixture>", "exec"), ns)
        lines.append(ns["source_line"]())
    assert lines == [3, 4, 4]  # the variants behave differently, so none of them is a copy
    idx = DupIndex(experimental_brace_dedup=experimental)
    idx.add("0", original, language="python")
    for i, text in enumerate(variants[1:], 1):
        assert idx.check(str(i), text, language="python") is None or not idx.check(str(i), text, language="python").drop


PROSE_PAIRS = [  # whitespace changes the meaning (markdown rendering or plain-text layout), so none may be dropped
    ("Use `a  b` as the key.\n", "Use `a b` as the key.\n"),
    ("```\nx  =  1\n```\n", "```\nx = 1\n```\n"),
    ("first line  \nsecond line\n", "first line\nsecond line\n"),
    ("| a  | b |\n|---|---|\n", "| a | b |\n|---|---|\n"),
    ("Intro\n\n    indented code\n", "Intro\n\nindented code\n"),
    ("- one\n  - nested\n", "- one\n- nested\n"),
    ("Roses are red,\n    violets are blue\n", "Roses are red,\nviolets are blue\n"),
    ("Error:  disk  full\n", "Error: disk full\n"),
]


@pytest.mark.parametrize("a,b", PROSE_PAIRS)
@pytest.mark.parametrize("language", ["markdown", "text", None])
def test_prose_reformatting_is_kept_because_whitespace_can_carry_meaning(a, b, language):
    assert " ".join(a.split()) == " ".join(b.split())  # a whitespace-collapsing rule would have dropped it
    assert kind(a, b, language) in (None, "similar_but_different")

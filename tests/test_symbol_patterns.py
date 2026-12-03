"""Regex symbol extraction for the languages without a syntax-tree backend: comments, strings and heredocs are
masked before matching, and the common declaration forms of each language are found.

The recall and spurious-extra counts against compilers/tree-sitter on real corpora are in docs/BENCHMARKS.md; these
are the small cases that pinned each behaviour."""

from __future__ import annotations

import pytest

from context_gateway.code.lexmask import mask_source
from context_gateway.code.symbols import extract

CASES = {
    "java": (
        'public class Svc {\n  // void ghost() {}\n  String s = "void phantom() {}";\n'
        "  public <T> List<T> run(Map<String, T> m) throws IOException {\n    return null;\n  }\n  Svc() {}\n"
        '  @Override public String toString() { return ""; }\n}\ninterface Repo { void save(); }\nenum Mode { A, B }\n',
        {"Svc", "run", "toString", "Repo", "save", "Mode"},
    ),
    "go": (
        "package main\n// func ghost() {}\nvar s = `func phantom() {}`\nfunc (s *S) Run() {}\n"
        "func Gen[T any](x T) T { return x }\ntype Handler func(int)\ntype S struct{}\ntype I interface{ M() }\n",
        {"Run", "Gen", "Handler", "S", "I"},
    ),
    "kotlin": (
        "class A {\n  // fun ghost() {}\n  suspend fun load(x: Int): String = \"\"\n  fun <T> T.ext() {}\n}\nobject O\ninterface I\n",
        {"A", "load", "ext", "O", "I"},
    ),
    "scala": (
        "object M {\n  // def ghost = 1\n  def run(x: Int): Int = x\n  case class P(a: Int)\n  trait T\n}\n",
        {"M", "run", "P", "T"},
    ),
    "swift": (
        "struct S {\n  // func ghost() {}\n  func run() {}\n  static func make() -> S { S() }\n}\nprotocol P { func req() }\nenum E { case a }\n",
        {"S", "run", "make", "P", "E"},
    ),
    "csharp": (
        "namespace N {\n  public class C {\n    // void Ghost() {}\n    public async Task<int> RunAsync(int x) { return 1; }\n"
        "    public C() {}\n  }\n  public interface IFoo { void Bar(); }\n}\n",
        {"C", "RunAsync", "IFoo"},
    ),
    "ruby": (
        "class A\n  # def ghost; end\n  def run(x)\n    puts <<~EOS\n      def phantom; end\n    EOS\n  end\n  def self.make; end\nend\nmodule M; end\n",
        {"A", "run", "make", "M"},
    ),
    "dart": (
        "class A {\n  // void ghost() {}\n  Future<void> run() async {}\n}\nmixin Mx {}\nenum E { a }\n",
        {"A", "run", "Mx", "E"},
    ),
    "cpp": (
        "namespace n {\nclass A {\n public:\n  void run();\n};\n}\nint A::run2(int x) { return x; }\nstruct S { int f; };\n// void ghost() {}\n",
        {"n", "A", "A::run2", "S"},
    ),
    "c": (
        "static int run(int x) { return x; }\n/* void ghost() {} */\nstruct S { int f; };\n",
        {"run", "S"},
    ),
}


@pytest.mark.parametrize("language", sorted(CASES))
def test_declarations_are_found_and_masked_text_is_not(language):
    source, wanted = CASES[language]
    ex = extract(language, source)
    found = {s.name for s in ex.symbols}
    assert wanted <= found, f"{language}: missing {sorted(wanted - found)}"
    assert not {"ghost", "Ghost", "phantom"} & found, f"{language}: extracted a declaration from a comment or string"


def test_masking_blanks_comments_strings_and_heredoc_bodies_but_keeps_line_structure():
    masked = mask_source('x = "a // b" // c\n/* d */ y', "java")
    assert masked.splitlines()[0].startswith('x = "') and "//" not in masked and masked.split("\n")[1].strip() == "y"
    assert len(masked) == len('x = "a // b" // c\n/* d */ y')
    ruby = mask_source("puts <<~EOS\n  def x; end\nEOS\ndef y; end\n", "ruby")
    assert "def x" not in ruby and "def y; end" in ruby and ruby.count("\n") == 4

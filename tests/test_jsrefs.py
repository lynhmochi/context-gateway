from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("tree_sitter")
pytest.importorskip("tree_sitter_javascript")
pytest.importorskip("tree_sitter_typescript")

from context_gateway.code.jsrefs import analyze  # noqa: E402
from context_gateway.code.pyrefs import select  # noqa: E402
from context_gateway.services import Services  # noqa: E402

from .conftest import make_settings  # noqa: E402


def _sel(src: str, symbol: str, def_lines: set[int] | None = None, dialect: str = "javascript", **kw):
    an = analyze(src, dialect)
    assert an is not None
    kept, dropped = select(an, symbol, def_lines=def_lines or set(), known=kw.pop("known", True),
                           has_member_def=kw.pop("has_member_def", False), **kw)
    return sorted((s.line, s.type) for s in kept), dropped


def test_strings_templates_jsx_text_and_comments_are_typed_not_matched_as_code():
    src = ('function save() {}\n'
           'const a = "save it"; // save\n'
           'const b = `save ${save()}`;\n'
           'const c = <p>save</p>;\n'
           'const r = /save/;\n')
    kept, _ = _sel(src, "save", {1}, dialect="tsx")
    assert (1, "definition") in kept and (3, "call") in kept
    assert (2, "string") in kept and (2, "comment") in kept and (3, "string") in kept and (4, "string") in kept
    assert (5, "string") in kept  # a regex literal is text, not a reference


def test_parameters_and_block_scoped_locals_are_dropped_but_hoisting_rules_hold():
    src = ('function save() {}\n'
           'function a(save) { return save; }\n'
           'function b() { { let save = 1; } return save(); }\n'
           'function c() { if (x) { var save = 1; } return save; }\n'
           'for (const save of list) { save(); }\n')
    kept, dropped = _sel(src, "save", {1})
    assert kept == [(1, "definition"), (3, "call")]  # `var` hoists to c(); `let` stays in its block
    assert dropped == {"binding_or_keyword_argument": 1, "local_variable_shadow": 6}


def test_a_nested_definition_inside_the_shadowing_scope_keeps_the_occurrence():
    src = 'function outer() {\n  function save() {}\n  return save();\n}\n'
    kept, dropped = _sel(src, "save", {2})
    assert (3, "call") in kept and not dropped


def test_object_keys_are_dropped_unless_a_member_exists_but_attributes_never_are():
    src = 'function save() {}\nconst o = { save: 1 };\nobj.save();\nthis.save();\nexports.save = save;\nconst alias = lib;\nalias.save();\n'
    kept, dropped = _sel(src, "save", {1})
    assert sorted(set(kept)) == [(1, "definition"), (3, "call"), (4, "call"), (5, "reference"), (7, "call")]
    assert dropped == {"object_key_or_attribute_name": 1}  # `obj.save()` could be an alias of the module: kept
    kept, _ = _sel(src, "save", {1}, has_member_def=True)
    assert (2, "reference") in kept and (3, "call") in kept and (4, "call") in kept


def test_a_member_chain_inside_a_typeof_type_query_keeps_its_last_property():
    # found while reconciling recall: tree-sitter's child_by_field_name returned `prototype` for `createTime` here
    src = "interface I {\n  time: typeof Scheduler.prototype.createTime;\n}\n"
    kept, _ = _sel(src, "createTime", {99}, dialect="typescript")
    assert (2, "reference") in kept
    an = analyze(src, "typescript")
    assert an is not None and [o.col for o in an.names["prototype"]] == [26] and [o.col for o in an.names["createTime"]] == [36]


def test_shorthand_properties_and_destructuring_still_read_the_property():
    src = 'class K { target = 1; m() { const { target } = this; return { target }; } }\n'
    an = analyze(src, "javascript")
    assert an is not None and "target" in an.members
    kept, _ = _sel(src, "target", {1}, has_member_def=True)
    assert kept  # a member exists, so the destructured property read is not dropped as a local shadow


def test_import_aliases_commonjs_requires_and_members_assigned_on_objects():
    src = ("import { save as persist } from './store';\n"
           "const lib = require('./lib');\n"
           "lib.save(persist);\n"
           "A.prototype.go = function () {};\n")
    an = analyze(src, "javascript")
    assert an is not None
    assert "go" in an.members  # a member assignment declares the member
    kept, dropped = _sel(src, "save", set())
    assert kept == [(1, "import"), (3, "call")] and not dropped  # imported-module receivers are kept
    kept, dropped = _sel(src, "persist", {1})
    assert (1, "reference") in kept and (3, "reference") in kept


def test_typescript_types_interfaces_enums_and_parameter_properties():
    src = ('interface Saver { save(x: number): void }\n'
           'enum Mode { save }\n'
           'class Impl implements Saver { constructor(private save: number) {} save2(save: Saver) { return save; } }\n'
           'type T = Saver;\n'
           'const s: Saver = null as any;\n')
    kept, _ = _sel(src, "Saver", {1}, dialect="typescript")
    assert [ln for ln, _t in kept] == [1, 3, 3, 4, 5]
    an = analyze(src, "typescript")
    assert an is not None and {"save", "Mode"} & an.members


def test_syntax_errors_oversized_and_missing_grammar_inputs_are_not_analysed(monkeypatch):
    assert analyze("function (", "javascript") is None
    assert analyze("a\rb\n", "javascript") is None
    assert analyze("x" * 700_000, "javascript") is None
    monkeypatch.setattr("context_gateway.code.jsrefs._grammar", lambda dialect: None)
    assert analyze("let x = 1;", "javascript") is None


def _svc(tmp_path: Path):
    svc = Services(make_settings(tmp_path), tmp_path)
    root = tmp_path / "repo"
    root.mkdir()
    (root / "lib.js").write_text("export function save(a) {\n  return a;\n}\n// save\n", encoding="utf-8", newline="\n")
    (root / "app.ts").write_text(
        'import { save } from "./lib";\n'
        "export function run(save2: number, path: string) {\n"
        "  save(path);\n"
        "  obj.save();\n"
        '  return "save";\n'
        "}\n"
        "function shadow(save: number) { return save + 1; }\n",
        encoding="utf-8", newline="\n")
    svc.projects.register(str(root), project_id="p")
    svc.index("p")
    return svc, root


def test_find_references_end_to_end_for_js_and_ts(tmp_path: Path):
    svc, root = _svc(tmp_path)
    try:
        out = svc.intel.find_references(svc.scope("p"), "save", root=root)
        got = {(r["path"], r["line"]): r["type"] for r in out["references"]}
        assert got[("lib.js", 1)] == "definition" and got[("app.ts", 1)] == "import" and got[("app.ts", 3)] == "call"
        assert got[("app.ts", 5)] == "string" and got[("lib.js", 4)] == "comment"
        assert got[("app.ts", 4)] == "call" and ("app.ts", 7) not in got  # `obj.save()` could be the module through an alias
        assert out["method"].startswith("lexical + javascript/typescript syntax")
        assert "attribute_of_unrelated_object" not in out["filtered"]
        assert out["syntax_analysis"] == {"js_files_analysed": 2, "js_files_regex_fallback": 0}

        raw = svc.intel.find_references(svc.scope("p"), "save", root=root, include_unrelated=True)
        assert ("app.ts", 4) in {(r["path"], r["line"]) for r in raw["references"]} and not raw["filtered"]
    finally:
        svc.close()


def test_a_file_that_no_longer_parses_falls_back_to_the_chunk_regex_path(tmp_path: Path):
    svc, root = _svc(tmp_path)
    try:
        (root / "app.ts").write_text("function broken( {\n  save(1);\n", encoding="utf-8", newline="\n")
        svc.index("p")
        out = svc.intel.find_references(svc.scope("p"), "save", root=root)
        assert ("app.ts", 2) in {(r["path"], r["line"]) for r in out["references"]}
        assert out["syntax_analysis"] == {"js_files_analysed": 1, "js_files_regex_fallback": 1}
    finally:
        svc.close()

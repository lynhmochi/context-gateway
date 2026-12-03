from __future__ import annotations

import os
from pathlib import Path

import pytest

from context_gateway.code.pyrefs import analyze, select
from context_gateway.services import Services

from .conftest import make_settings


def _sel(src: str, symbol: str, def_lines: set[int] | None = None, **kw):
    an = analyze(src)
    assert an is not None
    kept, dropped = select(an, symbol, def_lines=def_lines or set(), known=kw.pop("known", True),
                           has_member_def=kw.pop("has_member_def", False), **kw)
    return sorted((s.line, s.type) for s in kept), dropped


def test_strings_comments_and_docstrings_are_typed_not_matched_as_code():
    src = 'def go():\n    """go docs"""\n    x = "go away"  # go\n    return go\n'
    kept, _ = _sel(src, "go", {1})
    assert (1, "definition") in kept and (4, "reference") in kept
    assert (2, "comment") in kept and (3, "string") in kept and (3, "comment") in kept


def test_fstring_expressions_are_code_and_text_parts_are_strings():
    kept, _ = _sel('def go(v):\n    return f"{go(v)} go"\n', "go", {1})
    assert (2, "call") in kept and (2, "string") in kept


def test_function_local_shadow_and_parameter_are_dropped_with_counts():
    src = "def save(x): pass\n\ndef use(save):\n    save = 1\n    return save\n\ndef other():\n    return save(1)\n"
    kept, dropped = _sel(src, "save", {1})
    assert kept == [(1, "definition"), (8, "call")]
    assert dropped == {"binding_or_keyword_argument": 1, "local_variable_shadow": 2}


def test_a_local_reusing_the_functions_own_name_inside_its_body_is_a_shadow():
    kept, dropped = _sel("def save():\n    save = 1\n    return save\n", "save", {1})
    assert kept == [(1, "definition")] and dropped["local_variable_shadow"] == 2


def test_a_function_local_import_of_the_same_name_is_the_symbol_but_a_renaming_import_is_not():
    src = "def f():\n    from lib import save\n    return save()\n\ndef g():\n    from lib import other as save\n    return save()\n"
    kept, dropped = _sel(src, "save")
    assert (3, "call") in kept and (7, "call") not in kept and dropped["local_variable_shadow"] == 1


def test_global_and_nonlocal_declarations_keep_the_module_binding():
    src = "def save(): pass\n\ndef f():\n    global save\n    save = 2\n    return save\n"
    kept, dropped = _sel(src, "save", {1})
    assert (5, "reference") in kept and (6, "reference") in kept and not dropped.get("local_variable_shadow")


def test_class_scope_does_not_enclose_methods_and_comprehension_targets_are_local():
    src = ("def run(): pass\n\nclass A:\n    run = 1\n    def m(self):\n        return run()\n"
           "\ndef g():\n    return [run for run in range(3)]\n")
    kept, dropped = _sel(src, "run", {1})
    assert (6, "call") in kept and (4, "reference") in kept  # class attr stays; method body sees the module `run`
    assert dropped == {"local_variable_shadow": 2}  # both comprehension occurrences are the loop variable


def test_keyword_argument_names_and_import_paths_are_not_references():
    src = "import os.path\nfrom pkg.path import path\n\ndef path(): pass\n\nf(path=1)\nos.path.join()\n"
    kept, dropped = _sel(src, "path", {4}, has_member_def=False)
    assert (2, "import") in kept and (4, "definition") in kept and (7, "reference") in kept  # module attribute stays
    assert dropped == {"import_module_path": 2, "binding_or_keyword_argument": 1}


def test_attributes_are_never_dropped_because_the_receiver_may_be_the_module_through_an_alias():
    # a reproduced regression: `alias = mod; alias.target()` is a real reference, and no type inference is available to
    # prove any other receiver unrelated, so every `x.name` stays whatever x is
    src = "import mod\n\ndef parse(): pass\n\nobj.parse()\nmod.parse()\nself.parse()\nalias = mod\nalias.parse()\n"
    for member in (False, True):
        kept, dropped = _sel(src, "parse", {3}, has_member_def=member)
        assert [ln for ln, _ in kept] == [3, 5, 6, 7, 9] and not dropped


def test_nothing_is_dropped_without_an_indexed_python_definition_or_when_asked_to_keep_all():
    src = "def f(save):\n    return obj.save(save=save)\n"
    kept, dropped = _sel(src, "save", set(), known=False)
    assert len(kept) == 4 and not dropped
    kept, dropped = _sel(src, "save", {99}, keep_all=True)
    assert len(kept) == 4 and not dropped


def test_unicode_columns_and_multiline_string_positions():
    src = 'x = "é"; save(1)\ns = """a\n  save"""\n'
    an = analyze(src)
    assert an is not None
    (call,) = an.names["save"]
    assert (call.line, call.col, call.role) == (1, 10, "call")
    kept, _ = select(an, "save", def_lines=set(), known=False, has_member_def=False)
    assert (3, 3, "string") in sorted((s.line, s.col, s.type) for s in kept)


def test_match_statement_and_walrus_and_except_binding_scopes():
    src = ("def save(): pass\n\ndef f(v):\n    match v:\n        case {'k': save}:\n            pass\n"
           "    if (n := save):\n        pass\n    try:\n        pass\n    except E as save:\n        pass\n")
    _, dropped = _sel(src, "save", {1})
    assert dropped.get("local_variable_shadow", 0) >= 1 and dropped.get("binding_or_keyword_argument", 0) >= 1


@pytest.mark.parametrize("src", ["def broken(:\n", "x = 1\r y = 2\n", "x = (\n"])
def test_unparsable_or_lone_cr_sources_return_none_so_callers_keep_the_regex_path(src: str):
    assert analyze(src) is None


def test_crlf_sources_analyse_like_lf():
    assert analyze("def a():\r\n    return a\r\n") is not None


# ---------------------------------------------------------------------------------------------- end to end
LIB = '''\
def save(path):
    """Persist data (save)."""
    return path


class Repo:
    def get(self):
        return 1
'''
APP = '''\
from lib import save


def run(save_path, path):
    save(path=path)
    obj.save()
    return "save"  # save


def shadow(save):
    save = save + 1
    return save
'''


def _svc(tmp_path: Path):
    svc = Services(make_settings(tmp_path), tmp_path)
    root = tmp_path / "repo"
    root.mkdir()
    (root / "lib.py").write_text(LIB, encoding="utf-8", newline="\n")
    (root / "app.py").write_text(APP, encoding="utf-8", newline="\n")
    (root / "notes.go").write_text("func save() {}\nfunc other() { save() }\n", encoding="utf-8", newline="\n")
    svc.projects.register(str(root), project_id="p")
    svc.index("p")
    return svc, root


def test_find_references_end_to_end_separates_code_from_text_and_reports_what_it_dropped(tmp_path: Path):
    svc, root = _svc(tmp_path)
    try:
        out = svc.intel.find_references(svc.scope("p"), "save", root=root)
        got = {(r["path"], r["line"]): r["type"] for r in out["references"]}
        assert got[("lib.py", 1)] == "definition" and got[("app.py", 1)] == "import" and got[("app.py", 5)] == "call"
        assert got[("app.py", 7)] == "string" and got[("lib.py", 2)] == "comment"
        assert got[("app.py", 6)] == "call"  # `obj.save()` stays: obj could be anything, including the module
        assert ("app.py", 10) not in got and ("app.py", 11) not in got
        assert got[("notes.go", 2)] == "call"  # languages without a syntax analysis keep the regex path
        assert out["method"].startswith("lexical + python syntax")
        assert "attribute_of_unrelated_object" not in out["filtered"]
        assert out["syntax_analysis"] == {"python_files_analysed": 2, "python_files_regex_fallback": 0}
        assert [r["type"] for r in out["references"]][:2] == ["definition", "definition"]  # definitions rank first

        raw = svc.intel.find_references(svc.scope("p"), "save", root=root, include_unrelated=True)
        assert ("app.py", 6) in {(r["path"], r["line"]) for r in raw["references"]} and not raw["filtered"]
    finally:
        svc.close()


def test_module_alias_receivers_are_references(tmp_path: Path):
    svc = Services(make_settings(tmp_path), tmp_path)
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.py").write_text("def target():\n    return 1\n", encoding="utf-8", newline="\n")
    (root / "b.py").write_text("import a as mod\nalias = mod\nalias.target()\n", encoding="utf-8", newline="\n")
    svc.projects.register(str(root), project_id="p")
    svc.index("p")
    try:
        out = svc.intel.find_references(svc.scope("p"), "target", root=root)
        assert ("b.py", 3, "call") in {(r["path"], r["line"], r["type"]) for r in out["references"]}
    finally:
        svc.close()


def test_a_same_size_edit_with_a_restored_mtime_is_not_served_a_stale_analysis(tmp_path: Path):
    svc, root = _svc(tmp_path)
    try:
        svc.intel.find_references(svc.scope("p"), "save", root=root)  # warms the syntax cache for the indexed bytes
        app = root / "app.py"
        before = app.stat()
        app.write_text(APP.replace("save(path=path)", "sav3(path=path)"), encoding="utf-8", newline="\n")
        os.utime(app, ns=(before.st_atime_ns, before.st_mtime_ns))
        after = app.stat()
        assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)  # looks fresh by metadata
        out = svc.intel.find_references(svc.scope("p"), "save", root=root)
        assert ("app.py", 5) not in {(r["path"], r["line"]) for r in out["references"]}
    finally:
        svc.close()


def test_find_references_reads_live_disk_content_so_edits_after_indexing_are_seen(tmp_path: Path):
    svc, root = _svc(tmp_path)
    try:
        (root / "app.py").write_text(APP + "\nsave(1)\n", encoding="utf-8", newline="\n")
        out = svc.intel.find_references(svc.scope("p"), "save", root=root)
        assert ("app.py", 14) in {(r["path"], r["line"]) for r in out["references"]}
    finally:
        svc.close()


def test_unparsable_python_file_falls_back_to_the_chunk_regex_path(tmp_path: Path):
    svc, root = _svc(tmp_path)
    try:
        (root / "app.py").write_text("def broken(:\n    save(1)\n", encoding="utf-8", newline="\n")
        svc.index("p")
        out = svc.intel.find_references(svc.scope("p"), "save", root=root)
        assert ("app.py", 2) in {(r["path"], r["line"]) for r in out["references"]}
        assert out["syntax_analysis"]["python_files_regex_fallback"] == 1
    finally:
        svc.close()


def test_without_a_root_the_legacy_lexical_method_is_used(tmp_path: Path):
    svc, _ = _svc(tmp_path)
    try:
        out = svc.intel.find_references(svc.scope("p"), "save")
        assert out["method"].startswith("lexical (") and "filtered" not in out
    finally:
        svc.close()

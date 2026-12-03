from __future__ import annotations

import os
from pathlib import Path

import pytest
from mcp import Client

from context_gateway.code.lsp import LspError, LspLocation, PylspAdapter, index_to_utf16, utf16_to_index
from context_gateway.errors import InvalidInput, NotFound, PathViolation
from context_gateway.server.app import build_server
from context_gateway.services import Services

from .conftest import make_settings

MODELS = '''\
class Alpha:
    def save(self):
        return "alpha"


class Beta:
    def save(self):
        return "beta"
'''

MAIN = '''\
from pkg.models import Alpha, Beta

a = Alpha()
b = Beta()
a.save()
b.save()
'''

IGNORED_USE = "from pkg.models import Alpha\n\nAlpha().save()\n"


def _repo(root: Path) -> Path:
    files = {
        "pkg/__init__.py": "",
        "pkg/models.py": MODELS,
        "pkg/main.py": MAIN,
        "ignored_dir/use.py": IGNORED_USE,
        "vendored/use.py": IGNORED_USE,
        ".gitignore": "ignored_dir/\n",
        "web/app.js": "function save() { return 1 }\nsave()\n",
    }
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8", newline="\n")
    return root


def _svc(tmp_path: Path, adapter=None, **sections: dict) -> tuple[Services, Path]:
    settings = make_settings(tmp_path, indexing={"exclude": ["vendored/"]}, **sections)
    svc = Services(settings, tmp_path, lsp=adapter)
    root = _repo(tmp_path / "repo")
    svc.projects.register(str(root), project_id="p")
    svc.index("p")
    return svc, root


def _hits(out: dict) -> list[tuple[str, int]]:
    return sorted((r["path"], r["line"]) for r in out["references"])


def test_pylsp_resolves_like_named_methods_and_drops_unindexed_files(tmp_path: Path):
    pytest.importorskip("pylsp")
    svc, root = _svc(tmp_path, code={"lsp": "pylsp", "lsp_timeout_s": 60})
    try:
        scope = svc.scope("p")
        lexical = svc.intel.find_references(scope, "save")
        assert ("pkg/main.py", 6) in _hits(lexical) and ("pkg/models.py", 7) in _hits(lexical)

        alpha = svc.intel.find_references(scope, "save", root=root, path="pkg/models.py", line=2)
        assert alpha["method"].startswith("lsp:pylsp"), alpha.get("lsp_fallback_reason")
        assert _hits(alpha) == [("pkg/main.py", 5), ("pkg/models.py", 2)]
        assert {r["type"] for r in alpha["references"]} == {"definition", "call"}
        assert alpha["filtered"]["not_indexed"] == 1  # Jedi found the caller in excluded vendored/; gateway dropped it
        assert alpha["position"] == {"path": "pkg/models.py", "line": 2, "column": 9}

        beta = svc.intel.find_references(scope, "save", root=root, path="pkg/main.py", line=6, column=3)
        assert _hits(beta) == [("pkg/main.py", 6), ("pkg/models.py", 7)]
        assert not list((tmp_path / "gw-data" / "lsp").rglob("*.pkl"))  # parse trees never pickled to disk
    finally:
        svc.close()


class FakeLsp:
    name = "fake"
    languages = frozenset({"python"})

    def __init__(self, locations=None, error: Exception | None = None):
        self.locations = locations or []
        self.error = error
        self.calls: list[tuple[Path, int, int]] = []
        self.epochs: list[str] = []
        self.closed = False

    def available(self) -> bool:
        return True

    def unavailable_reason(self):
        return None

    def definitions(self, root, path, line, column):
        return []

    def references(self, root, path, line, column):
        self.calls.append((path, line, column))
        if self.error:
            raise self.error
        return list(self.locations)

    def refresh(self, root, epoch):
        self.epochs.append(epoch)

    def close(self):
        self.closed = True


def test_lsp_results_are_scoped_to_indexed_files_under_the_root(tmp_path: Path):
    outside = tmp_path / "outside.py"
    outside.write_text("Alpha().save()\n", encoding="utf-8")
    root = tmp_path / "repo"
    fake = FakeLsp([
        LspLocation(str(root / "pkg" / "models.py"), 2, 9),
        LspLocation(str(root / "pkg" / "main.py"), 5, 3),
        LspLocation(str(root / "pkg" / "main.py"), 5, 3),  # duplicates collapse
        LspLocation(str(root / "ignored_dir" / "use.py"), 3, 9),
        LspLocation(str(outside), 1, 9),
        LspLocation(str(root / "pkg" / ".." / ".." / "outside.py"), 1, 9),
    ])
    svc, root = _svc(tmp_path, adapter=fake)
    try:
        out = svc.intel.find_references(svc.scope("p"), "save", root=root, path="pkg/models.py", line=2)
        assert out["method"].startswith("lsp:fake")
        assert _hits(out) == [("pkg/main.py", 5), ("pkg/models.py", 2)]
        assert out["filtered"] == {"outside_root": 2, "not_indexed": 1}
        assert fake.calls == [(root.resolve() / "pkg" / "models.py", 2, 9)]
        narrowed = svc.intel.find_references(svc.scope("p"), "save", root=root, path="pkg/models.py", line=2,
                                             path_prefix="pkg/main.py")
        assert _hits(narrowed) == [("pkg/main.py", 5)]
    finally:
        svc.close()


def test_lexical_fallback_is_labelled_with_a_reason(tmp_path: Path):
    svc, root = _svc(tmp_path)  # code.lsp defaults to "off"
    try:
        scope = svc.scope("p")
        plain = svc.intel.find_references(scope, "save")
        assert plain["method"].startswith("lexical") and "lsp_fallback_reason" not in plain
        off = svc.intel.find_references(scope, "save", root=root, path="pkg/models.py", line=2)
        assert off["method"].startswith("lexical") and "code.lsp" in off["lsp_fallback_reason"]
        assert ("pkg/main.py", 6) in _hits(off)  # lexical cannot tell Alpha.save from Beta.save
    finally:
        svc.close()
    failing = FakeLsp(error=LspError("server crashed"))
    svc, root = _svc(tmp_path / "b", adapter=failing)
    try:
        scope = svc.scope("p")
        out = svc.intel.find_references(scope, "save", root=root, path="pkg/models.py", line=2)
        assert out["method"].startswith("lexical") and "server crashed" in out["lsp_fallback_reason"]
        js = svc.intel.find_references(scope, "save", root=root, path="web/app.js", line=2)
        assert "does not handle javascript" in js["lsp_fallback_reason"] and len(failing.calls) == 1
    finally:
        svc.close()


def test_position_must_name_an_indexed_file_and_the_symbol(tmp_path: Path):
    svc, root = _svc(tmp_path, adapter=FakeLsp())
    try:
        scope = svc.scope("p")
        with pytest.raises(InvalidInput):
            svc.intel.find_references(scope, "save", root=root, path="pkg/models.py")  # line missing
        with pytest.raises(InvalidInput):
            svc.intel.find_references(scope, "save", root=root, path="pkg/models.py", line=99)
        with pytest.raises(InvalidInput):
            svc.intel.find_references(scope, "save", root=root, path="pkg/models.py", line=1)  # not on line 1
        with pytest.raises(InvalidInput):
            svc.intel.find_references(scope, "save", root=root, path="pkg/models.py", line=2, column=1)
        with pytest.raises(NotFound):
            svc.intel.find_references(scope, "save", root=root, path="ignored_dir/use.py", line=3)
        with pytest.raises(PathViolation):
            svc.intel.find_references(scope, "save", root=root, path="../outside.py", line=1)
    finally:
        svc.close()


async def test_find_references_tool_accepts_a_position(tmp_path: Path):
    root = tmp_path / "repo"
    svc, root = _svc(tmp_path, adapter=FakeLsp([LspLocation(str(root / "pkg" / "main.py"), 5, 3)]))
    try:
        async with Client(build_server(svc)) as c:
            r = await c.call_tool("code_find_references", {"project_id": "p", "symbol": "save", "path": "pkg/models.py",
                                                           "line": 2})
            assert not r.is_error, r.content
            out = r.structured_content
            assert out["method"].startswith("lsp:fake") and out["position"]["column"] == 9
            assert [(x["path"], x["line"]) for x in out["references"]] == [("pkg/main.py", 5)]
            plain = (await c.call_tool("code_find_references", {"project_id": "p", "symbol": "save"})).structured_content
            assert plain["method"].startswith("lexical")
            bad = await c.call_tool("code_find_references", {"project_id": "p", "symbol": "save", "line": 0})
            assert bad.is_error
    finally:
        svc.close()


def test_position_is_resolved_from_a_unique_indexed_definition(tmp_path: Path):
    root = tmp_path / "repo"
    fake = FakeLsp([LspLocation(str(root / "pkg" / "main.py"), 3, 5)])
    svc, root = _svc(tmp_path, adapter=fake)
    try:
        scope = svc.scope("p")
        models = root.resolve() / "pkg" / "models.py"
        out = svc.intel.find_references(scope, "Alpha", root=root)
        assert out["method"].startswith("lsp:fake") and fake.calls == [(models, 1, 7)]
        assert out["position"] == {"path": "pkg/models.py", "line": 1, "column": 7}
        assert out["position_source"] == "unique indexed definition (pkg/models.py:1)"

        fake.calls.clear()
        ambiguous = svc.intel.find_references(scope, "save", root=root)
        assert not fake.calls and ambiguous["method"].startswith("lexical")
        assert "2 indexed Python definitions" in ambiguous["lsp_fallback_reason"]
        assert "pkg/models.py:2" in ambiguous["lsp_fallback_reason"] and "pkg/models.py:7" in ambiguous["lsp_fallback_reason"]

        svc.intel.find_references(scope, "Alpha.save", root=root)
        svc.intel.find_references(scope, "Beta.save", root=root)
        svc.intel.find_references(scope, "models.Alpha", root=root)  # a module qualifier selects the top-level definition
        assert fake.calls == [(models, 2, 9), (models, 7, 9), (models, 1, 7)]

        fake.calls.clear()
        nope = svc.intel.find_references(scope, "Nope.save", root=root)
        assert not fake.calls and nope["lsp_fallback_reason"] == "no indexed Python definition of Nope.save"
        svc.intel.find_references(scope, "Alpha", root=root, include_unrelated=True)  # asked for everything: no server
        svc.intel.find_references(scope, "Alpha")  # without a root nothing can be read or resolved
        assert not fake.calls

        (root / "pkg" / "models.py").write_text("\n" * 40 + MODELS, encoding="utf-8")  # moved after indexing
        moved = svc.intel.find_references(scope, "Alpha", root=root)
        assert "moved since pkg/models.py was indexed" in moved["lsp_fallback_reason"] and not fake.calls
    finally:
        svc.close()


def test_position_less_lookup_falls_back_when_the_server_finds_nothing(tmp_path: Path):
    fake = FakeLsp([])
    svc, root = _svc(tmp_path, adapter=fake)
    try:
        scope = svc.scope("p")
        out = svc.intel.find_references(scope, "Alpha", root=root)
        assert out["method"].startswith("lexical") and "returned nothing" in out["lsp_fallback_reason"]
        assert ("pkg/main.py", 3) in _hits(out)
        narrowed = svc.intel.find_references(scope, "Alpha", root=root, path_prefix="pkg/main.py")
        assert narrowed["method"].startswith("lsp:fake") and narrowed["references"] == []  # an honest empty answer
    finally:
        svc.close()


def test_assignment_definitions_are_located_for_position_less_lookup(tmp_path: Path):
    fake = FakeLsp([LspLocation(str(tmp_path / "repo" / "pkg" / "consts.py"), 3, 1)])
    svc, root = _svc(tmp_path, adapter=fake)
    try:
        (root / "pkg" / "consts.py").write_text('"""c"""\n\nLIMIT: int = 5\n', encoding="utf-8")
        svc.index("p")
        out = svc.intel.find_references(svc.scope("p"), "LIMIT", root=root)
        assert out["position"] == {"path": "pkg/consts.py", "line": 3, "column": 1}
    finally:
        svc.close()


def test_the_index_epoch_tracks_python_files_and_close_reaches_the_adapter(tmp_path: Path):
    fake = FakeLsp([LspLocation(str(tmp_path / "repo" / "pkg" / "main.py"), 5, 3)])
    svc, root = _svc(tmp_path, adapter=fake)
    scope = svc.scope("p")
    try:
        svc.intel.find_references(scope, "save", root=root, path="pkg/models.py", line=2)
        svc.index("p")
        svc.intel.find_references(scope, "save", root=root, path="pkg/models.py", line=2)
        assert fake.epochs[0] == fake.epochs[1]  # nothing changed: a warm server stays valid
        (root / "pkg" / "extra.py").write_text("def more():\n    pass\n", encoding="utf-8")
        svc.index("p")
        svc.intel.find_references(scope, "save", root=root, path="pkg/models.py", line=2)
        assert fake.epochs[2] != fake.epochs[1]
        (root / "pkg" / "extra.py").unlink()
        svc.index("p")
        svc.intel.find_references(scope, "save", root=root, path="pkg/models.py", line=2)
        assert fake.epochs[3] != fake.epochs[2]
        assert not fake.closed
    finally:
        svc.close()
    assert fake.closed


def test_warm_pylsp_follows_edits_new_files_and_deletions_between_requests(tmp_path: Path):
    pytest.importorskip("pylsp")
    svc, root = _svc(tmp_path, code={"lsp": "pylsp", "lsp_timeout_s": 60, "lsp_idle_s": 60})
    main = root / "pkg" / "main.py"
    try:
        scope = svc.scope("p")
        first = svc.intel.find_references(scope, "Alpha", root=root)
        assert first["method"].startswith("lsp:pylsp"), first.get("lsp_fallback_reason")
        assert _hits(first) == [("pkg/main.py", 1), ("pkg/main.py", 3), ("pkg/models.py", 1)]
        assert first["position_source"] == "unique indexed definition (pkg/models.py:1)"
        assert svc.lsp.stats["spawned"] == 1

        main.write_text("\n" + MAIN, encoding="utf-8")  # shifted on disk, index not refreshed: the answer follows the disk
        shifted = svc.intel.find_references(scope, "Alpha", root=root)
        assert _hits(shifted) == [("pkg/main.py", 2), ("pkg/main.py", 4), ("pkg/models.py", 1)]
        assert svc.lsp.stats["spawned"] == 1 and svc.lsp.stats["reused"] == 1

        (root / "pkg" / "extra.py").write_text("from pkg.models import Alpha\n\nx = Alpha()\n", encoding="utf-8")
        svc.index("p")  # new indexed file -> new epoch -> the warm server is replaced
        added = svc.intel.find_references(scope, "Alpha", root=root)
        assert ("pkg/extra.py", 3) in _hits(added) and svc.lsp.stats["invalidated"] == 1

        (root / "pkg" / "extra.py").unlink()
        svc.index("p")
        gone = svc.intel.find_references(scope, "Alpha", root=root)
        assert all(p != "pkg/extra.py" for p, _ in _hits(gone))
    finally:
        svc.close()
    assert not svc.lsp._sessions


def test_a_warm_server_is_not_served_a_stale_tree_after_an_edit_that_keeps_size_and_mtime(tmp_path: Path):
    pytest.importorskip("pylsp")
    root = tmp_path / "repo"
    root.mkdir()
    a, b = root / "a.py", root / "b.py"
    a.write_text("def target():\n    return 1\n", encoding="utf-8")
    b.write_text("import a\n\n\nx = a.target()\n", encoding="utf-8")
    ad = PylspAdapter(work_dir=tmp_path / "w", timeout_s=60, idle_s=60)

    def hits() -> list[tuple[str, int]]:
        return sorted((Path(loc.path).name, loc.line) for loc in ad.references(root, a, 1, 5))

    try:
        assert hits() == [("a.py", 1), ("b.py", 4)]
        st = b.stat()
        b.write_text("import a\n\n\nx = 1 # target\n", encoding="utf-8")  # same length; the name stays in the text
        os.utime(b, ns=(st.st_atime_ns, st.st_mtime_ns))
        assert (b.stat().st_size, b.stat().st_mtime_ns) == (st.st_size, st.st_mtime_ns)
        assert hits() == [("a.py", 1)]  # what a cold server answers; parso's mtime-keyed cache would still say b.py:4
        assert ad.stats["spawned"] == 1 and ad.stats["reused"] == 1
    finally:
        ad.close()


def test_utf16_column_conversion_round_trips():
    line = "x = '\U0001F600'; save()"
    idx = line.index("save")
    units = index_to_utf16(line, idx)
    assert units == idx + 1  # the emoji takes two UTF-16 code units
    assert utf16_to_index(line, units) == idx


def test_restrict_plugins_registers_only_builtin_jedi_providers(tmp_path: Path, monkeypatch):
    pytest.importorskip("pylsp")
    from pylsp.config import config as cfg

    from context_gateway.code import pylsp_runner

    monkeypatch.setattr(cfg, "entry_points", cfg.entry_points)
    monkeypatch.setattr(cfg.PluginManager, "load_setuptools_entrypoints", cfg.PluginManager.load_setuptools_entrypoints)
    pylsp_runner.restrict_plugins()
    conf = cfg.Config(tmp_path.as_uri(), {}, 0, {})
    loaded = {name for name, plugin in conf.plugin_manager.list_name_plugin() if plugin is not None}
    assert loaded == set(pylsp_runner.ALLOWED_PLUGINS)

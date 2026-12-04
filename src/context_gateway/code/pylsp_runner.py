"""Gateway-owned launcher for python-lsp-server (used when `code.lsp = "pylsp"`).

The gateway starts this module itself as `<gateway python> -I -m context_gateway.code.pylsp_runner --work-dir DIR`
with a gateway-owned working directory; the command never comes from the repository or from tool input. Inside the
child, nothing workspace-supplied is executed or loaded:

- only pylsp's built-in Jedi reference/definition providers are registered; third-party `pylsp` entry points
  (mypy, rope, linters, formatters, ...) are never imported, so their project config files are never read;
- VIRTUAL_ENV / CONDA_PREFIX are dropped so Jedi analyses with this interpreter instead of starting an interpreter
  found in the workspace; `-I` keeps the working directory, user site-packages and PYTHON* variables off sys.path;
- Jedi only loads compiled extensions from this interpreter's own sys.path (its default), never from the project;
- the client additionally sends `configurationSources: []`, so pycodestyle/flake8 project files are not consulted;
- parse trees stay in memory (no pickled copies of project code on disk) and the server refuses to initialize if
  any other plugin was registered.

Jedi reads the project's Python source files locally to resolve references; nothing is sent over the network.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

ALLOWED_PLUGINS = {"jedi_references": "pylsp.plugins.references", "jedi_definition": "pylsp.plugins.definition"}
DROPPED_ENV = ("VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")


def restrict_plugins() -> None:
    from pylsp.config import config as cfg

    def _no_entry_points(*_args: object, **_kwargs: object) -> list[object]:
        return []

    def _builtin_only(self: object, group: str, name: str | None = None) -> int:
        for plugin_name, module in ALLOWED_PLUGINS.items():
            if self.get_plugin(plugin_name) is None:  # type: ignore[attr-defined]
                self.register(importlib.import_module(module), name=plugin_name)  # type: ignore[attr-defined]
        return len(ALLOWED_PLUGINS)

    cfg.entry_points = _no_entry_points  # type: ignore[assignment]
    cfg.PluginManager.load_setuptools_entrypoints = _builtin_only  # type: ignore[method-assign]


def memory_only_parse_cache(cache_dir: Path) -> None:
    """Keep parso parse trees in memory only: no pickles of project code are written to disk (and none are read
    from the user's global Jedi cache). Each server process is short-lived, so a disk cache would gain little."""
    import jedi
    import parso.grammar

    cache_dir.mkdir(parents=True, exist_ok=True)
    jedi.settings.cache_directory = cache_dir
    save = parso.grammar.try_to_save_module

    def _in_memory(hashed_grammar, file_io, module, lines, pickling=True, cache_path=None):  # type: ignore[no-untyped-def]
        return save(hashed_grammar, file_io, module, lines, pickling=False, cache_path=cache_path)

    parso.grammar.try_to_save_module = _in_memory  # type: ignore[assignment]


def guarded_server_class() -> type:
    """pylsp server that refuses to initialize if anything beyond the allowed Jedi providers got registered (e.g.
    a future pylsp release loading plugins through another path): fail closed, the gateway falls back to lexical."""
    from pylsp.python_lsp import PythonLSPServer

    class GatewayPylspServer(PythonLSPServer):
        def m_text_document__did_open(self, **kwargs):  # type: ignore[no-untyped-def]
            # parso reuses a parse tree while the file's mtime is not newer, so an edit that keeps size and mtime
            # would be served from a stale tree by a warm server. Every request starts from what is on disk now.
            import parso.cache

            parso.cache.parser_cache.clear()
            return super().m_text_document__did_open(**kwargs)

        def m_initialize(self, **kwargs):  # type: ignore[no-untyped-def]
            result = super().m_initialize(**kwargs)
            loaded = {name for name, plugin in self.config.plugin_manager.list_name_plugin() if plugin is not None}
            unexpected = sorted(loaded - set(ALLOWED_PLUGINS))
            if unexpected or not loaded:
                raise RuntimeError(f"refusing to serve: unexpected pylsp plugin set {sorted(loaded)}")
            return result

    return GatewayPylspServer


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="context_gateway.code.pylsp_runner")
    ap.add_argument("--work-dir", required=True)
    args = ap.parse_args(argv)
    for var in DROPPED_ENV:
        os.environ.pop(var, None)
    memory_only_parse_cache(Path(args.work_dir) / "jedi")
    restrict_plugins()
    from pylsp.python_lsp import start_io_lang_server

    start_io_lang_server(sys.stdin.buffer, sys.stdout.buffer, True, guarded_server_class())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

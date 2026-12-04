"""Cross-check the regex symbol extractors against tree-sitter grammars on real source corpora.

Tree-sitter is a grammar-based approximation of "what is declared here" (not compiler truth like the
Go/Java oracles). It is used to compare the extractor *before and after a change* and to quantify
recall/extras. Requires the optional grammar wheels (tree-sitter-rust, -kotlin, -scala, -c-sharp, -c,
-cpp, -php, -swift, -dart, -ruby, -lua, -bash) importable (e.g. `pip install --target DIR ...` plus `--site DIR`).

    python benchmarks/treesitter_symbol_eval.py --lang rust --corpus DIR [--site DIR] [--out FILE]

Run it once per source tree (old/new) via PYTHONPATH to get before/after rows.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

EXT = {
    "rust": (".rs",), "kotlin": (".kt",), "scala": (".scala",), "csharp": (".cs",), "php": (".php",),
    "swift": (".swift",), "dart": (".dart",), "c": (".c", ".h"), "cpp": (".cc", ".cpp", ".h", ".hpp", ".cxx"),
    "ruby": (".rb",), "lua": (".lua",), "shell": (".sh", ".bash"),
}
GRAMMAR = {
    "rust": ("tree_sitter_rust", "language"), "kotlin": ("tree_sitter_kotlin", "language"),
    "scala": ("tree_sitter_scala", "language"), "csharp": ("tree_sitter_c_sharp", "language"),
    "php": ("tree_sitter_php", "language_php"), "swift": ("tree_sitter_swift", "language"),
    "dart": ("tree_sitter_dart", "language"), "c": ("tree_sitter_c", "language"),
    "cpp": ("tree_sitter_cpp", "language"), "ruby": ("tree_sitter_ruby", "language"),
    "lua": ("tree_sitter_lua", "language"), "shell": ("tree_sitter_bash", "language"),
}
# node type -> (kind, how to find the name node)
SPECS: dict[str, dict[str, tuple[str, str]]] = {
    "rust": {"function_item": ("function", "name"), "function_signature_item": ("function", "name"),
             "struct_item": ("struct", "name"), "enum_item": ("enum", "name"), "trait_item": ("trait", "name"),
             "type_item": ("type", "name"), "mod_item": ("module", "name")},
    "kotlin": {"class_declaration": ("class", "name"), "object_declaration": ("class", "name"),
               "function_declaration": ("function", "name")},
    "scala": {"class_definition": ("class", "name"), "object_definition": ("class", "name"),
              "trait_definition": ("interface", "name"), "enum_definition": ("enum", "name"),
              "function_definition": ("function", "name"), "function_declaration": ("function", "name")},
    "csharp": {"class_declaration": ("class", "name"), "struct_declaration": ("class", "name"),
               "record_declaration": ("class", "name"), "interface_declaration": ("interface", "name"),
               "enum_declaration": ("enum", "name"), "method_declaration": ("method", "name"),
               "constructor_declaration": ("method", "name")},
    "php": {"class_declaration": ("class", "name"), "interface_declaration": ("class", "name"),
            "trait_declaration": ("class", "name"), "function_definition": ("function", "name"),
            "method_declaration": ("function", "name")},
    "swift": {"class_declaration": ("class", "name"), "protocol_declaration": ("interface", "name"),
              "function_declaration": ("function", "name"), "protocol_function_declaration": ("function", "name")},
    "dart": {"class_definition": ("class", "name"), "enum_declaration": ("enum", "name"),
             "extension_declaration": ("class", "name"), "function_signature": ("function", "name")},
    "c": {"function_definition": ("function", "declarator"), "struct_specifier": ("struct", "name"),
          "enum_specifier": ("enum", "name")},
    "cpp": {"function_definition": ("function", "declarator"), "class_specifier": ("class", "name"),
            "struct_specifier": ("class", "name"), "enum_specifier": ("enum", "name"),
            "namespace_definition": ("namespace", "name")},
    "ruby": {"class": ("class", "name"), "module": ("module", "name"), "method": ("function", "name"),
             "singleton_method": ("function", "name")},
    "lua": {"function_declaration": ("function", "name")},
    "shell": {"function_definition": ("function", "name")},
}


def short(name: str) -> str:
    return name.rsplit("::", 1)[-1].strip()


def declared_name(node, how: str, lang: str):
    if how == "declarator":  # C/C++ function: unwrap pointer/reference/function declarators
        d = node.child_by_field_name("declarator")
        while d is not None and d.type in ("pointer_declarator", "reference_declarator", "function_declarator",
                                           "parenthesized_declarator", "array_declarator", "attributed_declarator"):
            nxt = d.child_by_field_name("declarator")
            if nxt is None:
                break
            d = nxt
        return d
    return node.child_by_field_name(how)


def oracle_symbols(parser, text: bytes, lang: str):
    tree = parser.parse(text)
    spec = SPECS[lang]
    out, stack = [], [tree.root_node]
    has_error = tree.root_node.has_error
    while stack:
        n = stack.pop()
        stack.extend(n.children)
        hit = spec.get(n.type)
        if not hit:
            continue
        kind, how = hit
        if lang in ("c", "cpp") and kind in ("struct", "class", "enum") and n.child_by_field_name("body") is None:
            continue  # forward declarations / uses of a tag are not definitions
        nm = declared_name(n, how, lang)
        if nm is None:
            continue
        out.append({"name": short(text[nm.start_byte:nm.end_byte].decode("utf-8", "replace")),
                    "line": nm.start_point[0] + 1, "kind": kind})
    return out, has_error


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--site", help="extra sys.path entry holding the grammar wheels")
    ap.add_argument("--max-file-kb", type=int, default=600)
    ap.add_argument("--out")
    ap.add_argument("--samples", type=int, default=0)
    a = ap.parse_args()
    if a.site:
        sys.path.insert(0, a.site)
    from tree_sitter import Language, Parser

    from context_gateway.code import symbols as symbols_mod
    from context_gateway.code.symbols import extract

    mod, fn = GRAMMAR[a.lang]
    parser = Parser(Language(getattr(importlib.import_module(mod), fn)()))
    stat: dict[str, Counter] = defaultdict(Counter)
    extras: Counter = Counter()
    miss_samples: dict[str, list] = defaultdict(list)
    extra_samples: list = []
    n_files = n_err = 0
    root = Path(a.corpus)
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in EXT[a.lang] or p.stat().st_size > a.max_file_kb * 1024:
            continue
        try:
            raw = p.read_bytes()
            text = raw.decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if len(text.splitlines()) != text.count("\n") + (0 if not text or text.endswith("\n") else 1):
            continue  # exotic line separators: parser and extractor would number lines differently
        want, has_error = oracle_symbols(parser, raw, a.lang)
        if has_error:
            n_err += 1
            continue  # parse errors make the oracle unreliable for this file
        n_files += 1
        rel = str(p.relative_to(root))
        got = {(short(s.name), s.start_line) for s in extract(a.lang, text, path=rel).symbols}
        wk = {(w["name"], w["line"]) for w in want}
        for w in want:
            if (w["name"], w["line"]) in got:
                stat[w["kind"]]["hit"] += 1
            else:
                stat[w["kind"]]["miss"] += 1
                if len(miss_samples[w["kind"]]) < a.samples:
                    miss_samples[w["kind"]].append((rel, w["line"], w["name"]))
        for s in extract(a.lang, text, path=rel).symbols:
            if (short(s.name), s.start_line) not in wk:
                extras[s.kind] += 1
                if len(extra_samples) < a.samples:
                    extra_samples.append((rel, s.start_line, s.name, s.kind))
    tot_hit = sum(c["hit"] for c in stat.values())
    tot = sum(c["hit"] + c["miss"] for c in stat.values())
    res = {
        "lang": a.lang, "extractor_source": str(Path(symbols_mod.__file__).parent),
        "files": n_files, "files_skipped_parse_error": n_err, "oracle_symbols": tot,
        "recall": round(tot_hit / tot, 4) if tot else None, "extras": sum(extras.values()),
        "per_kind": {k: {"n": c["hit"] + c["miss"], "recall": round(c["hit"] / (c["hit"] + c["miss"]), 4)} for k, c in sorted(stat.items())},
        "extras_by_kind": dict(extras.most_common()),
    }
    print(json.dumps(res))
    if a.samples:
        for k, ms in miss_samples.items():
            print("MISSED", k, *ms, sep="\n  ")
        print("EXTRAS", *extra_samples, sep="\n  ")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

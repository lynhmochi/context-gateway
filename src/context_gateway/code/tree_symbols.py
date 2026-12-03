"""Optional structural extraction using the packaged JavaScript, TypeScript and TSX grammars."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from .symbols import Extraction, ImportDraft, SymbolDraft

if TYPE_CHECKING:
    from tree_sitter import Language, Node


@lru_cache(maxsize=3)
def _grammar(dialect: str) -> Language | None:
    try:
        from tree_sitter import Language

        if dialect == "javascript":
            from tree_sitter_javascript import language
        elif dialect == "tsx":
            from tree_sitter_typescript import language_tsx as language
        else:
            from tree_sitter_typescript import language_typescript as language
    except ModuleNotFoundError as exc:
        if exc.name in {"tree_sitter", "tree_sitter_javascript", "tree_sitter_typescript"}:
            return None
        raise
    return Language(language())


_KINDS = {
    "class_declaration": "class", "abstract_class_declaration": "class",
    "interface_declaration": "interface", "enum_declaration": "enum", "type_alias_declaration": "type",
    "function_declaration": "function", "generator_function_declaration": "function", "function_signature": "function",
    "method_definition": "method", "method_signature": "method", "abstract_method_signature": "method",
}
_NAMES = {"identifier", "type_identifier", "property_identifier", "private_property_identifier"}


def _module(node: Node) -> Node | None:
    if node.type in {"import_statement", "export_statement"}:
        return node.child_by_field_name("source")
    if node.type == "call_expression":
        fn = node.child_by_field_name("function")
        args = node.child_by_field_name("arguments")
        if fn is not None and fn.type in {"identifier", "import"} and fn.text in {b"require", b"import"} and args:
            return next((child for child in args.named_children if child.type != "comment"), None)
    return None


def extract_tree(dialect: str, text: str) -> Extraction | None:
    grammar = _grammar(dialect)
    if grammar is None:
        return None
    from tree_sitter import Parser

    data = text.encode("utf-8")
    root = Parser(grammar).parse(data).root_node
    ex = Extraction(extractor=f"tree-sitter-{dialect}",
                    parse_error="tree-sitter recovered from syntax errors" if root.has_error else None)
    seen_imports: set[str] = set()
    stack: list[tuple[Node, str | None]] = [(root, None)]
    while stack:
        node, parent = stack.pop()
        module = _module(node)
        if module is not None and module.type == "string" and not module.has_error:
            target = data[module.start_byte + 1:module.end_byte - 1].decode("utf-8")
            if target and target not in seen_imports:
                seen_imports.add(target)
                ex.imports.append(ImportDraft(target, node.start_point.row + 1))

        kind = _KINDS.get(node.type)
        name_node = node.child_by_field_name("name")
        header = node
        if node.type == "variable_declarator" and name_node is not None and name_node.type == "identifier":
            value = node.child_by_field_name("value")
            if value is not None and value.type in {"arrow_function", "function_expression", "generator_function"}:
                kind, header = "function", value
            elif name_node.text.isupper() and parent is None:
                kind = "constant"
        if kind and name_node is not None and name_node.type in _NAMES and not name_node.is_missing:
            name = data[name_node.start_byte:name_node.end_byte].decode("utf-8")
            qualified = f"{parent}.{name}" if parent else name
            body = header.child_by_field_name("body")
            stop = body.start_byte if body is not None else node.end_byte
            signature = data[node.start_byte:min(stop, node.start_byte + 960)].decode("utf-8", errors="ignore")
            ex.symbols.append(SymbolDraft(name, qualified, kind, node.start_point.row + 1, node.end_point.row + 1,
                                          " ".join(signature.split())[:240], parent))
            parent = qualified
        stack.extend((child, parent) for child in reversed(node.named_children))
    return ex

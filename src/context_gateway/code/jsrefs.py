"""Syntax-aware occurrences of identifiers in JavaScript/TypeScript source, using the optional tree-sitter grammars.

Same contract as `pyrefs`: it is a *name-based* analysis, not type inference. An occurrence is a real identifier node
(never text inside a string, template, JSX text or comment, which are reported separately as mentions) classified by
its syntactic role and by the lexical scope that binds it, so callers can separate a call or definition from an object
key, a parameter, a local variable that shadows the module-level symbol, an import alias, or a property of an unrelated
object. The result reuses pyrefs' `FileAnalysis`/`Occurrence`, so `pyrefs.select` filters both languages the same way.

Scoping is deliberately conservative where JavaScript is irregular: `var` and function declarations are hoisted to the
nearest function, `let`/`const`/`class` bind to the nearest block, a function declared in a nested block is bound there
only, and anything that does not resolve to a local binding is treated as module-level (kept). A file that tree-sitter
reports syntax errors for is not analysed (the caller falls back to the chunk-regex path)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .pyrefs import FileAnalysis, Occurrence, TextMention
from .tree_symbols import _grammar

if TYPE_CHECKING:
    from tree_sitter import Node

MAX_BYTES = 600_000  # the walk is pure Python; larger (usually generated) files use the regex path
_PROGRAM, _FUNCTION, _BLOCK, _CLASS = "program", "function", "block", "class"

_FN_TYPES = frozenset({
    "function_declaration", "generator_function_declaration", "function_expression", "generator_function", "arrow_function",
    "method_definition", "function_signature", "method_signature", "abstract_method_signature", "call_signature",
    "construct_signature", "function_type", "constructor_type",
})
_FN_DECL = frozenset({"function_declaration", "generator_function_declaration", "function_signature"})
_METHODS = frozenset({"method_definition", "method_signature", "abstract_method_signature"})
_CLASS_LIKE = frozenset({"class_declaration", "abstract_class_declaration", "class", "interface_declaration", "type_alias_declaration"})
_FIELDS = frozenset({"field_definition", "public_field_definition", "property_signature"})
_IDENT_TYPES = frozenset({"identifier", "type_identifier", "shorthand_property_identifier", "shorthand_property_identifier_pattern"})
_BINDABLE = frozenset({"identifier", "shorthand_property_identifier_pattern", "type_identifier"})
_PATTERNS = frozenset({"object_pattern", "array_pattern", "rest_pattern"})
_JSX_TAGS = frozenset({"jsx_opening_element", "jsx_self_closing_element", "jsx_closing_element"})
_TEXT_LEAVES = {"comment": "comment", "jsx_text": "string", "regex_pattern": "string"}
_PARAM_PROPERTY = frozenset({"accessibility_modifier", "override_modifier", "readonly"})


@dataclass
class JsAnalysis(FileAnalysis):
    members: set[str] = field(default_factory=set)  # names declared as class/interface/enum/object members in this file


class _Scope:
    __slots__ = ("kind", "parent", "span", "names")

    def __init__(self, kind: str, parent: _Scope | None, node: Node):
        self.kind = kind
        self.parent = parent
        self.span = (node.start_point.row + 1, node.end_point.row + 1)
        self.names: set[str] = set()


def dialect_for(path: str) -> str:
    low = path.lower()
    if low.endswith(".tsx"):
        return "tsx"
    if low.endswith((".ts", ".mts", ".cts")):
        return "typescript"
    return "javascript"


def available() -> bool:
    try:
        return _grammar("javascript") is not None
    except Exception:  # a broken optional install must not break reference search
        return False


def _is_require(value: Node | None) -> bool:
    if value is not None and value.type == "await_expression" and value.named_children:
        value = value.named_children[0]
    if value is None or value.type != "call_expression":
        return False
    fn = value.child_by_field_name("function")
    return fn is not None and fn.type in {"identifier", "import"} and fn.text in {b"require", b"import"}


class _Walker:
    def __init__(self, data: bytes):
        self.data = data
        self.ascii = data.isascii()
        self.lines = data.split(b"\n")
        self.prog: _Scope | None = None
        self.pending: list[tuple[str, int, int, str, _Scope, tuple[int, int] | None, str | None]] = []
        self.texts: list[TextMention] = []
        self.members: set[str] = set()
        self.imports: set[str] = set()
        self.stack: list[tuple[Node, str, str | None, _Scope, tuple[_Scope, str] | None]] = []
        self.handlers = {
            "program": self.h_default, "identifier": self.h_ident, "type_identifier": self.h_ident,
            "property_identifier": self.h_prop,
            "shorthand_property_identifier": self.h_ident, "shorthand_property_identifier_pattern": self.h_ident,
            "member_expression": self.h_member, "nested_type_identifier": self.h_nested_type,
            "import_statement": self.h_import, "export_statement": self.h_export,
            "variable_declaration": self.h_decl, "lexical_declaration": self.h_decl,
            "enum_declaration": self.h_enum, "internal_module": self.h_module, "module": self.h_module,
            "for_statement": self.h_for, "for_in_statement": self.h_for_in, "catch_clause": self.h_catch,
            "statement_block": self.h_block, "switch_body": self.h_block, "class_static_block": self.h_block,
            "pair": self.h_pair, "pair_pattern": self.h_pair, "jsx_attribute": self.h_jsx_attribute,
            "string": self.h_string, "template_string": self.h_string, "regex": self.h_string,
        }
        for t in _FN_TYPES:
            self.handlers[t] = self.h_fn
        for t in _CLASS_LIKE:
            self.handlers[t] = self.h_class
        for t in _FIELDS:
            self.handlers[t] = self.h_field
        for t in _TEXT_LEAVES:
            self.handlers[t] = self.h_text_leaf

    # ------------------------------------------------------------------ plumbing
    def col(self, node: Node) -> int:
        row, byte_col = node.start_point
        if self.ascii:
            return byte_col + 1
        return len(self.lines[row][:byte_col].decode("utf-8", "replace")) + 1

    def put(self, node: Node, role: str, scope: _Scope, *, direct: tuple[int, int] | None = None, recv: str | None = None) -> None:
        self.pending.append((node.text.decode("utf-8", "replace"), node.start_point.row + 1, self.col(node), role, scope, direct, recv))

    def text(self, kind: str, node: Node) -> None:
        self.texts.append(TextMention(kind, node.start_point.row + 1, self.col(node), node.text.decode("utf-8", "replace")))

    def push(self, node: Node, parent: Node | None, fld: str | None, scope: _Scope, mode: tuple[_Scope, str] | None = None) -> None:
        self.stack.append((node, parent.type if parent is not None else "", fld, scope, mode))

    def kids(self, node: Node, scope: _Scope) -> None:
        for i, ch in enumerate(node.children):
            if ch.is_named:
                self.push(ch, node, node.field_name_for_child(i), scope)

    def fn_scope(self, scope: _Scope) -> _Scope:
        while scope.kind not in (_PROGRAM, _FUNCTION) and scope.parent is not None:
            scope = scope.parent
        return scope

    def receiver(self, obj: Node | None) -> str | None:
        if obj is None:
            return "other"
        if obj.type in ("this", "super"):
            return "self"
        if obj.type == "identifier":
            return "@" + obj.text.decode("utf-8", "replace")  # `module` when an import binding; resolved after the walk
        if obj.type == "member_expression" and obj.text == b"module.exports":
            return "module"
        return "other"

    # ------------------------------------------------------------------ main loop
    def run(self, root: Node) -> None:
        self.prog = _Scope(_PROGRAM, None, root)
        self.stack.append((root, "", None, self.prog, None))
        while self.stack:
            node, ptype, fld, scope, mode = self.stack.pop()
            if mode is not None:
                self.binding(node, ptype, fld, scope, mode)
                continue
            self.handlers.get(node.type, self.h_default)(node, ptype, fld, scope)

    def h_default(self, node: Node, ptype: str, fld: str | None, scope: _Scope) -> None:
        self.kids(node, scope)

    def h_text_leaf(self, node: Node, ptype: str, fld: str | None, scope: _Scope) -> None:
        self.text(_TEXT_LEAVES[node.type], node)

    def h_string(self, node: Node, ptype: str, fld: str | None, scope: _Scope) -> None:
        for ch in node.children:
            if ch.type == "string_fragment" or ch.type == "regex_pattern":
                self.text("string", ch)
            elif ch.type == "template_substitution":
                self.kids(ch, scope)

    # ------------------------------------------------------------------ identifiers and members
    def h_ident(self, node: Node, ptype: str, fld: str | None, scope: _Scope) -> None:
        role = "load"
        if (fld == "function" and ptype == "call_expression") or (fld == "constructor" and ptype == "new_expression"):
            role = "call"
        elif ptype in ("assignment_expression", "augmented_assignment_expression") and fld == "left":
            role = "store"
        elif node.type == "shorthand_property_identifier_pattern":
            role = "store"
            self.put(node, "key", scope)  # `({ x } = obj)` also reads the property x of obj
        elif node.type == "shorthand_property_identifier":
            self.put(node, "key", scope)  # `{ x }` also names the property x of the new object
        elif ptype in _JSX_TAGS and fld == "name":
            role = "call" if node.text[:1].isupper() else "key"  # `<div>` names an intrinsic element, not a variable
        self.put(node, role, scope)

    def h_prop(self, node: Node, ptype: str, fld: str | None, scope: _Scope) -> None:
        self.put(node, "load", scope)  # a property name in a position no rule above recognises: always kept

    def h_member(self, node: Node, ptype: str, fld: str | None, scope: _Scope) -> None:
        obj = node.child_by_field_name("object")
        prop = node.child_by_field_name("property")
        if prop is not None and prop.type == "property_identifier":
            call = (fld == "function" and ptype == "call_expression") or (fld == "constructor" and ptype == "new_expression")
            recv = self.receiver(obj)
            if recv == "@exports" or recv == "@module":
                recv = "module"
            if ptype in ("assignment_expression", "augmented_assignment_expression") and fld == "left":
                self.members.add(prop.text.decode("utf-8", "replace"))  # `this.x = …`, `exports.x = …`, `A.prototype.x = …` declare x
            self.put(prop, "attr_call" if call else "attr", scope, recv=recv)
        elif prop is not None:
            self.push(prop, node, "property", scope)
        if obj is not None:
            self.push(obj, node, "object", scope)

    def h_nested_type(self, node: Node, ptype: str, fld: str | None, scope: _Scope) -> None:
        name = node.child_by_field_name("name")
        module = node.child_by_field_name("module")
        if name is not None:
            self.put(name, "attr", scope, recv="module")
        if module is not None:
            self.push(module, node, "module", scope)

    def h_pair(self, node: Node, ptype: str, fld: str | None, scope: _Scope) -> None:
        for i, ch in enumerate(node.children):
            if not ch.is_named:
                continue
            f = node.field_name_for_child(i)
            if f == "key" and ch.type == "property_identifier":
                if node.type == "pair":
                    value = node.child_by_field_name("value")
                    if value is not None and value.type in ("function_expression", "arrow_function", "generator_function"):
                        self.members.add(ch.text.decode("utf-8", "replace"))
                self.put(ch, "key", scope)
            else:
                self.push(ch, node, f, scope)

    def h_jsx_attribute(self, node: Node, ptype: str, fld: str | None, scope: _Scope) -> None:
        for i, ch in enumerate(node.children):
            if ch.is_named:
                if i == 0 and ch.type == "property_identifier":
                    self.put(ch, "key", scope)
                else:
                    self.push(ch, node, node.field_name_for_child(i), scope)

    # ------------------------------------------------------------------ declarations
    def declare_member(self, name: Node, scope: _Scope) -> None:
        if name.type == "property_identifier":
            self.members.add(name.text.decode("utf-8", "replace"))
            self.put(name, "def", scope)
        elif name.type != "private_property_identifier":
            self.push(name, name.parent, "name", scope)  # computed or literal names: ordinary expressions

    def h_field(self, node: Node, ptype: str, fld: str | None, scope: _Scope) -> None:
        for i, ch in enumerate(node.children):
            if not ch.is_named:
                continue
            f = node.field_name_for_child(i)
            if f in ("name", "property"):
                self.declare_member(ch, scope)
            else:
                self.push(ch, node, f, scope)

    def h_fn(self, node: Node, ptype: str, fld: str | None, scope: _Scope) -> None:
        inner = _Scope(_FUNCTION, scope, node)
        t = node.type
        for i, ch in enumerate(node.children):
            if not ch.is_named:
                continue
            f = node.field_name_for_child(i)
            if f == "name":
                if t in _FN_DECL:
                    if scope.kind in (_PROGRAM, _FUNCTION):  # a function declared in a nested block is left unbound (sloppy-mode hoisting)
                        scope.names.add(ch.text.decode("utf-8", "replace"))
                    self.put(ch, "def", scope)
                elif t in _METHODS:
                    self.declare_member(ch, scope)
                else:  # a named function expression binds its own name inside itself only
                    inner.names.add(ch.text.decode("utf-8", "replace"))
                    self.put(ch, "param", inner, direct=inner.span)
            elif f == "type_parameters":
                self.type_params(ch, inner)
            elif f == "parameters":
                self.params(ch, inner)
            elif f == "parameter":
                self.push(ch, node, f, inner, (inner, "param"))
            else:
                self.push(ch, node, f, inner)

    def type_params(self, node: Node, inner: _Scope) -> None:
        for tp in node.named_children:
            for i, ch in enumerate(tp.children):
                if not ch.is_named:
                    continue
                if tp.field_name_for_child(i) == "name" and ch.type in _BINDABLE:
                    inner.names.add(ch.text.decode("utf-8", "replace"))
                    self.put(ch, "param", inner, direct=inner.span)
                else:
                    self.push(ch, tp, tp.field_name_for_child(i), inner)

    def params(self, plist: Node, inner: _Scope) -> None:
        for p in plist.named_children:
            if p.type in ("required_parameter", "optional_parameter"):
                is_property = any(c.type in _PARAM_PROPERTY for c in p.children)
                for i, ch in enumerate(p.children):
                    if not ch.is_named:
                        continue
                    f = p.field_name_for_child(i)
                    if f == "pattern":
                        if ch.type == "identifier":
                            inner.names.add(ch.text.decode("utf-8", "replace"))
                            if is_property:  # `constructor(private x)` also declares the member `x`
                                self.members.add(ch.text.decode("utf-8", "replace"))
                            self.put(ch, "def" if is_property else "param", inner, direct=inner.span)
                        elif ch.type != "this":
                            self.push(ch, p, f, inner, (inner, "param"))
                    else:
                        self.push(ch, p, f, inner)
            elif p.type == "identifier":
                inner.names.add(p.text.decode("utf-8", "replace"))
                self.put(p, "param", inner, direct=inner.span)
            elif p.type in _PATTERNS or p.type in ("assignment_pattern", "object_assignment_pattern"):
                self.push(p, plist, None, inner, (inner, "param"))
            else:
                self.push(p, plist, None, inner)

    def h_class(self, node: Node, ptype: str, fld: str | None, scope: _Scope) -> None:
        inner = _Scope(_CLASS, scope, node)
        for i, ch in enumerate(node.children):
            if not ch.is_named:
                continue
            f = node.field_name_for_child(i)
            if f == "name":
                if node.type == "class":
                    inner.names.add(ch.text.decode("utf-8", "replace"))
                    self.put(ch, "param", inner, direct=inner.span)
                else:
                    scope.names.add(ch.text.decode("utf-8", "replace"))
                    self.put(ch, "def", scope)
            elif f == "type_parameters":
                self.type_params(ch, inner)
            else:
                self.push(ch, node, f, inner)

    def h_enum(self, node: Node, ptype: str, fld: str | None, scope: _Scope) -> None:
        for i, ch in enumerate(node.children):
            if not ch.is_named:
                continue
            f = node.field_name_for_child(i)
            if f == "name":
                scope.names.add(ch.text.decode("utf-8", "replace"))
                self.put(ch, "def", scope)
            elif f == "body":
                for member in ch.named_children:
                    if member.type == "property_identifier":
                        self.declare_member(member, scope)
                    elif member.type == "enum_assignment":
                        for j, sub in enumerate(member.children):
                            if sub.is_named:
                                if member.field_name_for_child(j) == "name":
                                    self.declare_member(sub, scope)
                                else:
                                    self.push(sub, member, member.field_name_for_child(j), scope)
                    else:
                        self.push(member, ch, None, scope)
            else:
                self.push(ch, node, f, scope)

    def h_module(self, node: Node, ptype: str, fld: str | None, scope: _Scope) -> None:
        inner = _Scope(_BLOCK, scope, node)
        for i, ch in enumerate(node.children):
            if not ch.is_named:
                continue
            f = node.field_name_for_child(i)
            if f == "name" and ch.type == "identifier":
                scope.names.add(ch.text.decode("utf-8", "replace"))
                self.put(ch, "def", scope)
            else:
                self.push(ch, node, f, inner)

    def h_decl(self, node: Node, ptype: str, fld: str | None, scope: _Scope) -> None:
        target = self.fn_scope(scope) if node.type == "variable_declaration" else scope
        for ch in node.named_children:
            if ch.type != "variable_declarator":
                self.push(ch, node, None, scope)
                continue
            role = "import" if _is_require(ch.child_by_field_name("value")) else "store"
            for i, sub in enumerate(ch.children):
                if not sub.is_named:
                    continue
                f = ch.field_name_for_child(i)
                if f == "name":
                    self.push(sub, ch, f, scope, (target, role))
                else:
                    self.push(sub, ch, f, scope)

    def h_for(self, node: Node, ptype: str, fld: str | None, scope: _Scope) -> None:
        self.kids(node, _Scope(_BLOCK, scope, node))

    def h_for_in(self, node: Node, ptype: str, fld: str | None, scope: _Scope) -> None:
        inner = _Scope(_BLOCK, scope, node)
        kind = node.child_by_field_name("kind")
        for i, ch in enumerate(node.children):
            if not ch.is_named:
                continue
            f = node.field_name_for_child(i)
            if f == "left" and kind is not None:
                target = self.fn_scope(scope) if kind.type == "var" else inner
                self.push(ch, node, f, inner, (target, "store"))
            elif f == "right":
                self.push(ch, node, f, scope)
            else:
                self.push(ch, node, f, inner)

    def h_catch(self, node: Node, ptype: str, fld: str | None, scope: _Scope) -> None:
        inner = _Scope(_BLOCK, scope, node)
        for i, ch in enumerate(node.children):
            if not ch.is_named:
                continue
            f = node.field_name_for_child(i)
            if f == "parameter":
                self.push(ch, node, f, inner, (inner, "except_name"))
            else:
                self.push(ch, node, f, inner)

    def h_block(self, node: Node, ptype: str, fld: str | None, scope: _Scope) -> None:
        if node.type == "statement_block" and ptype in _FN_TYPES and fld == "body":
            self.kids(node, scope)  # the function's own scope already holds its parameters
        else:
            self.kids(node, _Scope(_FUNCTION if node.type == "class_static_block" else _BLOCK, scope, node))

    # ------------------------------------------------------------------ imports and exports
    def h_import(self, node: Node, ptype: str, fld: str | None, scope: _Scope) -> None:
        for i, ch in enumerate(node.children):
            if not ch.is_named:
                continue
            if ch.type == "import_clause":
                self.import_clause(ch)
            elif ch.type == "import_require_clause":
                for sub in ch.named_children:
                    if sub.type == "identifier":
                        self.bind_import(sub, "import")
                    else:
                        self.push(sub, ch, None, self.prog)
            else:
                self.push(ch, node, node.field_name_for_child(i), self.prog)

    def bind_import(self, node: Node, role: str) -> None:
        name = node.text.decode("utf-8", "replace")
        self.prog.names.add(name)
        self.imports.add(name)
        self.put(node, role, self.prog)

    def import_clause(self, clause: Node) -> None:
        for ch in clause.named_children:
            if ch.type == "identifier":
                self.bind_import(ch, "import")
            elif ch.type == "namespace_import":
                for sub in ch.named_children:
                    self.bind_import(sub, "import")
            elif ch.type == "named_imports":
                for spec in ch.named_children:
                    name, alias = spec.child_by_field_name("name"), spec.child_by_field_name("alias")
                    if name is None or name.type != "identifier":
                        continue
                    self.put(name, "import", self.prog)
                    local = alias if alias is not None else name
                    text = local.text.decode("utf-8", "replace")
                    self.prog.names.add(text)
                    self.imports.add(text)
                    if alias is not None:
                        self.put(alias, "load", self.prog)

    def h_export(self, node: Node, ptype: str, fld: str | None, scope: _Scope) -> None:
        has_source = node.child_by_field_name("source") is not None
        for i, ch in enumerate(node.children):
            if not ch.is_named:
                continue
            if ch.type == "export_clause":
                for spec in ch.named_children:
                    name, alias = spec.child_by_field_name("name"), spec.child_by_field_name("alias")
                    if name is not None and name.type == "identifier":
                        self.put(name, "import" if has_source else "load", scope)
                    if alias is not None and alias.type == "identifier":
                        self.put(alias, "load", scope)
            elif ch.type == "namespace_export":
                for sub in ch.named_children:
                    if sub.type == "identifier":
                        self.put(sub, "load", scope)
            else:
                self.push(ch, node, node.field_name_for_child(i), scope)

    # ------------------------------------------------------------------ binding patterns
    def binding(self, node: Node, ptype: str, fld: str | None, scope: _Scope, mode: tuple[_Scope, str]) -> None:
        target, role = mode
        t = node.type
        if t in _BINDABLE:
            name = node.text.decode("utf-8", "replace")
            target.names.add(name)
            if role == "import" and target is self.prog:
                self.imports.add(name)
            self.put(node, role, target, direct=target.span if role in ("param", "except_name") else None)
            if t == "shorthand_property_identifier_pattern":
                self.put(node, "key", scope)  # `const { x } = obj` also reads the property x of obj
        elif t in _PATTERNS:
            for ch in node.named_children:
                self.push(ch, node, None, scope, mode)
        elif t == "pair_pattern":
            for i, ch in enumerate(node.children):
                if not ch.is_named:
                    continue
                f = node.field_name_for_child(i)
                if f == "key" and ch.type == "property_identifier":
                    self.put(ch, "key", scope)
                elif f == "value":
                    self.push(ch, node, f, scope, mode)
                else:
                    self.push(ch, node, f, scope)
        elif t in ("assignment_pattern", "object_assignment_pattern"):
            for i, ch in enumerate(node.children):
                if not ch.is_named:
                    continue
                f = node.field_name_for_child(i)
                self.push(ch, node, f, scope, mode if f == "left" else None)
        else:
            self.handlers.get(t, self.h_default)(node, ptype, fld, scope)

    # ------------------------------------------------------------------ result
    def finish(self) -> JsAnalysis:
        out = JsAnalysis(members=self.members)
        by_name: dict[str, list[Occurrence]] = defaultdict(list)
        for name, line, col, role, scope, direct, recv in self.pending:
            bound = direct
            if bound is None and role in ("load", "store", "call"):
                s: _Scope | None = scope
                while s is not None and name not in s.names:
                    s = s.parent
                if s is not None and s.kind != _PROGRAM:
                    bound = s.span
            if recv is not None and recv.startswith("@"):
                recv = "module" if recv[1:] in self.imports else "other"
            by_name[name].append(Occurrence(line, col, role, bound, recv))
        for occs in by_name.values():
            occs.sort(key=lambda o: (o.line, o.col))
        out.names = dict(by_name)
        out.texts = sorted(self.texts, key=lambda tm: (tm.line, tm.col))
        return out


def analyze(text: str, dialect: str) -> JsAnalysis | None:
    """Occurrences of every identifier and every string/comment mention, or None to use the chunk-regex path
    (grammar missing, syntax errors, a lone CR line break, or a file too large for the pure-Python walk)."""
    text = text.replace("\r\n", "\n")
    if "\r" in text:
        return None
    data = text.encode("utf-8")
    if len(data) > MAX_BYTES:
        return None
    try:
        grammar = _grammar(dialect)
        if grammar is None:
            return None
        from tree_sitter import Parser

        root = Parser(grammar).parse(data).root_node
        if root.has_error:
            return None
        walker = _Walker(data)
        walker.run(root)
        return walker.finish()
    except (ImportError, OSError, ValueError, TypeError, RecursionError, MemoryError, AttributeError):
        return None


def describe() -> dict[str, Any]:
    return {"grammars": available()}

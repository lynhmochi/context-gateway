"""FTS5 query construction. User text is never passed to MATCH raw: every token is quoted, so FTS syntax
characters (", *, -, :, NEAR, AND...) in a query cannot raise errors or change query semantics."""

from __future__ import annotations

import re

from ..util import content_words, split_identifier

_RAW_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")


def query_terms(query: str) -> list[str]:
    """Distinct content terms (lower-case, identifier parts expanded), order-preserving."""
    seen: dict[str, None] = {}
    for t in content_words(query):
        seen.setdefault(t, None)
    return list(seen)


def build_fts_query(query: str, max_terms: int = 24) -> tuple[str | None, list[str]]:
    """Return (fts5 MATCH expression or None, terms). Terms are OR-ed; prefix variants widen recall for
    identifier fragments (e.g. `auth` -> authenticate/authorization). bm25 then ranks by how many terms hit."""
    terms = query_terms(query)[:max_terms]
    if not terms:
        # a query made only of stopwords/symbols: fall back to raw alnum tokens
        terms = [t.lower() for t in _RAW_TOKEN.findall(query) if len(t) > 1][:max_terms]
    if not terms:
        return None, []
    parts: list[str] = []
    for t in terms:
        parts.append(f'"{t}"')
        if len(t) >= 4:
            parts.append(f'"{t}"*')
    return " OR ".join(parts), terms


def identifier_parts(name: str) -> list[str]:
    return split_identifier(name.replace(".", "_"))

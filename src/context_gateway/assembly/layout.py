"""Shared outer-layout normalisation for the dedup rules."""

from __future__ import annotations

import re

_LEADING_BLANK_LINES = re.compile(r"\A(?:[^\S\n]*\n)+")


def layout_key(text: str) -> str:
    """Only line-ending style and whitespace at the item's outer edges are ignored.

    Case, indentation and inner whitespace are kept: they can be part of identifiers, literals or syntax.
    """
    unified = text.replace("\r\n", "\n").replace("\r", "\n").rstrip()
    return _LEADING_BLANK_LINES.sub("", unified)

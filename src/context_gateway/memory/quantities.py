"""Normalised numeric quantities for conflict detection.

Used only to decide whether two memories state *different* numbers. Formatting variants of the same value must not
look like a disagreement (1,000 vs 1000, 5 vs 5.0, five vs 5, 5 s vs 5000 ms, 2 MB vs 2048 KB, 3.12 vs 3.12.1,
`age >= 18` vs `age > 17`), while genuinely different values must still differ (5 seconds vs 5 minutes).
Nothing here rewrites stored text; it only produces comparison keys."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

_NUMBER_WORDS = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "hundred": 100,
}  # "one" is left alone: it is usually a pronoun
_NUMBER_WORD_RE = re.compile(r"\b(" + "|".join(_NUMBER_WORDS) + r")\b")

_VERBAL_BOUNDS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(p + r"(?=\s*\d)"), op)
    for p, op in (
        (r"\b(?:no|not)\s+(?:more|greater|higher|larger)\s+than\b|\bat\s+most\b|\bup\s+to\b|\b(?:maximum|max)(?:\s+of)?\b", " <= "),
        (r"\b(?:no|not)\s+(?:less|fewer|lower|smaller)\s+than\b|\bat\s+least\b|\b(?:minimum|min)(?:\s+of)?\b", " >= "),
        (r"\b(?:more|greater|higher|larger)\s+than\b|\bover\b|\babove\b|\bexceeds?\b", " > "),
        (r"\b(?:less|fewer|lower|smaller)\s+than\b|\bunder\b|\bbelow\b", " < "),
    )
]
_CONTRACTION = re.compile(r"(?<=[a-z])['\u2019](?=[a-z])")

_MS = {
    "ms": 1, "msec": 1, "msecs": 1, "millisecond": 1, "milliseconds": 1,
    "s": 1000, "sec": 1000, "secs": 1000, "second": 1000, "seconds": 1000,
    "min": 60_000, "mins": 60_000, "minute": 60_000, "minutes": 60_000,
    "h": 3_600_000, "hr": 3_600_000, "hrs": 3_600_000, "hour": 3_600_000, "hours": 3_600_000,
    "d": 86_400_000, "day": 86_400_000, "days": 86_400_000,
    "w": 604_800_000, "wk": 604_800_000, "week": 604_800_000, "weeks": 604_800_000,
}
_BYTES: dict[str, tuple[int, int]] = {  # unit -> (decimal factor, binary factor); kb/mb are ambiguous in prose
    "b": (1, 1), "byte": (1, 1), "bytes": (1, 1),
    "kb": (10**3, 2**10), "kib": (2**10, 2**10), "mb": (10**6, 2**20), "mib": (2**20, 2**20),
    "gb": (10**9, 2**30), "gib": (2**30, 2**30), "tb": (10**12, 2**40), "tib": (2**40, 2**40),
}
_QTY = re.compile(r"(?<![\d.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)*)(?:\s*([a-z]+))?")
_BOUND_VAL = re.compile(r"(?<=\w)\s*([<>]=?)\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)")


@dataclass(frozen=True)
class Qty:
    kind: str                       # time | size | version | bound | num
    shown: str                      # as written, for explanations
    values: frozenset[Decimal] = frozenset()   # canonical value(s) for time/size
    raw: Decimal | None = None      # the plain numeric value as written
    parts: tuple[int, ...] = ()     # dotted components (version-like)
    bound: tuple[str, Decimal] | None = None
    key: str = ""                   # plain numbers: 5 == 5.0, but 3.1 != 3.10 (different versions)


def canon_text(text: str) -> str:
    """Lower-cased comparison text: contractions joined (don't -> dont), number words -> digits, verbal bounds
    ("at least 5", "no more than 5") -> operators. Only ever used to compare, never stored."""
    t = _CONTRACTION.sub("", text.lower())
    t = _NUMBER_WORD_RE.sub(lambda m: str(_NUMBER_WORDS[m.group(1)]), t)
    for pat, op in _VERBAL_BOUNDS:
        t = pat.sub(op, t)
    return t


def _dec(text: str) -> Decimal | None:
    try:
        return Decimal(text.replace(",", ""))
    except InvalidOperation:
        return None


def _bound_canon(op: str, value: Decimal) -> tuple[str, Decimal]:
    """Integer bounds are rewritten to inclusive form so `> 17` and `>= 18` compare equal."""
    if value == value.to_integral_value():
        if op == ">":
            return ">=", value + 1
        if op == "<":
            return "<=", value - 1
    return op, value


def quantities(canon: str) -> list[Qty]:
    out: list[Qty] = []
    for m in _BOUND_VAL.finditer(canon):
        v = _dec(m.group(2))
        if v is not None:
            out.append(Qty("bound", f"{m.group(1)}{m.group(2)}", raw=abs(v), bound=_bound_canon(m.group(1), v)))
    rest = _BOUND_VAL.sub(" ", canon)
    for m in _QTY.finditer(rest):
        shown, unit = m.group(1), m.group(2)
        number = _dec(shown) if shown.count(".") <= 1 else None
        if shown.count(".") >= 2:
            out.append(Qty("version", shown, parts=tuple(int(p) for p in shown.split("."))))
            continue
        if number is None:
            continue
        if unit in _MS:
            out.append(Qty("time", f"{shown} {unit}", frozenset({number * _MS[unit]}), raw=number))
        elif unit in _BYTES:
            dec, binary = _BYTES[unit]
            out.append(Qty("size", f"{shown} {unit}", frozenset({number * dec, number * binary}), raw=number))
        else:
            parts = tuple(int(p) for p in shown.split(".")) if "." in shown and "," not in shown else ()
            key = str(int(number)) if number == number.to_integral_value() and "." in shown and set(shown.split(".")[1]) == {"0"} else shown.replace(",", "")
            out.append(Qty("num", shown, raw=number, parts=parts, key=key))
    return out


def _same(x: Qty, y: Qty) -> bool:
    if x.kind == y.kind and x.kind in ("time", "size"):
        return bool(x.values & y.values)
    if x.kind == y.kind == "bound":
        # one threshold, whether or not the bound is strict (> 17 == >= 18); direction is a separate signal
        return x.bound == y.bound or x.raw == y.raw
    if x.parts and y.parts and x.kind != "bound" and y.kind != "bound":
        short, long_ = sorted((x.parts, y.parts), key=len)
        if len(short) >= 2 and long_[: len(short)] == short:  # 3.12 is the same release line as 3.12.1
            return True
    if x.kind == y.kind == "num":
        return x.key == y.key
    return x.raw is not None and y.raw is not None and x.raw == y.raw


def differing(a: list[Qty], b: list[Qty]) -> tuple[list[Qty], list[Qty]]:
    """Quantities of each side that have no equivalent on the other side."""
    return [x for x in a if not any(_same(x, y) for y in b)], [y for y in b if not any(_same(x, y) for x in a)]


def bound_operators(canon: str) -> list[str]:
    return [m.group(1) for m in _BOUND_VAL.finditer(canon)]

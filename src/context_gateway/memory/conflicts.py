"""Heuristic conflict detection between memories (decisions, constraints, architecture, ...).

This is deliberately conservative and explainable, not logical reasoning. Two memories are flagged as a *possible*
conflict only when they (a) are about the same topic (shared content terms) AND (b) show at least one concrete
opposition signal: a negation flip, different numbers, divergent "use X" choices / choice reversal, or an antonym
pair. Nothing is ever overwritten because of a flag; the flag is a record for a human or coordinator to resolve."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..assembly.dedup import jaccard
from ..util import content_words, normalize_text, stem
from .quantities import canon_text, differing, quantities


def _folded(text: str) -> str:
    """Case/whitespace-folded rule text: used only to compare bounds for a conflict flag, never to drop text."""
    return " ".join(text.lower().split())

_NEG = frozenset(
    "not no never cannot without dont doesnt isnt arent wasnt werent havent hasnt hadnt shouldnt couldnt wouldnt cant didnt neednt "
    "wont mustnt avoid ban banned forbidden prohibited disallow disallowed deprecated".split()
)
_ANTONYMS: list[tuple[str, str]] = [
    ("sync", "async"), ("synchronous", "asynchronous"), ("blocking", "nonblocking"),
    ("monolith", "microservice"), ("monolith", "microservices"), ("monolithic", "microservices"),
    ("rest", "graphql"), ("sql", "nosql"), ("enable", "disable"), ("enabled", "disabled"),
    ("allow", "forbid"), ("allowed", "forbidden"), ("allow", "disallow"), ("allowed", "disallowed"),
    ("tabs", "spaces"), ("mutable", "immutable"), ("stateful", "stateless"), ("eager", "lazy"),
    ("public", "private"), ("optional", "required"), ("increase", "decrease"), ("always", "never"),
    ("accept", "reject"), ("keep", "remove"), ("inline", "external"), ("cloud", "onprem"),
    ("single", "multiple"), ("centralized", "decentralized"), ("server", "serverless"),
]
_CHOICE = re.compile(
    r"\b(?:use|using|uses|adopt|adopting|migrate to|migrating to|switch to|switching to|choose|chose|standardi[sz]e on|"
    r"go with|going with|selected?|picked?|prefer|rely on|built on|based on|implemented in|written in)\s+"
    r"(?:the\s+|a\s+|an\s+)?([a-z0-9][\w.+#-]*)"
)
_REJECT = re.compile(
    r"\b(?:instead of|rather than|replace|replaces|replacing|deprecate|deprecating|drop|dropping|remove|removing|abandon|abandoning)\s+"
    r"(?:the\s+|a\s+|an\s+)?([a-z0-9][\w.+#-]*)"
)
_NOT_A_CHOICE = frozenset(
    "the a an it this that them one only both our existing new same default these those case as for to of in on with and or "
    "we they you i is are be being been when if only any all each both either neither".split()
)
_GENERIC_TOPIC = frozenset("use using used project system we should must will always never code".split())
_BOUND = re.compile(r"(?<=\w)\s*([<>]=?)\s*(?=[+-]?\d)")


@dataclass
class ConflictFinding:
    other_ref: str
    other_title: str
    other_kind: str
    other_level: int
    topic_similarity: float
    shared_terms: list[str]
    signals: list[dict[str, str]] = field(default_factory=list)
    reason: str = ""
    confidence: str = "high"

    def as_dict(self) -> dict[str, Any]:
        return {
            "other_memory_id": self.other_ref, "other_title": self.other_title, "other_kind": self.other_kind,
            "other_level": self.other_level, "topic_similarity": round(self.topic_similarity, 3),
            "shared_terms": self.shared_terms, "signals": self.signals, "reason": self.reason,
            "confidence": self.confidence,
        }


def _choices(text: str) -> set[str]:
    return {m.group(1).strip(".,;:") for m in _CHOICE.finditer(text.lower())} - _NOT_A_CHOICE - {""}


def _rejected(text: str) -> set[str]:
    return {m.group(1).strip(".,;:") for m in _REJECT.finditer(text.lower())} - _NOT_A_CHOICE - {""}


def _tokens(text: str) -> set[str]:
    return set(normalize_text(text).split())


def topic_terms(title: str, content: str) -> set[str]:
    return {w for w in content_words(f"{title} {title} {content}") if w not in _GENERIC_TOPIC and not w.isdigit()}


_CLAUSE_SPLIT = re.compile(r"[.;!?\n]+|,\s*(?:but|and|while|whereas|except|although)\b|\s[\u2014\u2013-]{1,2}\s")
_STRONG_ONLY = frozenset({"negation", "bound"})  # signals that stay high-confidence even when the scopes look different


@dataclass
class Comparison:
    similarity: float
    shared: list[str]
    signals: list[dict[str, str]]
    confidence: str = "high"        # "low": same topic, but the titles name different scopes (e.g. billing vs reporting)
    scope_note: str = ""


def _clauses(title: str, content: str) -> list[tuple[set[str], bool]]:
    """Content clauses (and the title when it says enough to stand as a clause), each with its negation flag."""
    out = []
    parts = _CLAUSE_SPLIT.split(content)
    if len(content_words(title)) >= 2:
        parts.append(title)
    for raw in parts:
        toks = _tokens(raw)
        terms = {stem(w) for w in content_words(raw)} - _NEG
        if terms:
            out.append((terms, bool(toks & _NEG)))
    return out


def _negation_flip(a: tuple[str, str], b: tuple[str, str]) -> bool:
    """A negation flip only counts when a negated clause on one side restates (most of) a clause on the other.
    A negated *extra* sentence about something else is an extension, not a contradiction."""
    ca, cb = _clauses(*a), _clauses(*b)
    for ta, na in ca:
        for tb, nb in cb:
            if na == nb:
                continue
            common = len(ta & tb)
            ratio = common / min(len(ta), len(tb))
            if ratio >= 0.6 and (common >= 2 or ratio == 1.0):
                return True
    return False


def _scope_divergent(a_title: str, a_content: str, b_title: str, b_content: str) -> str:
    """Titles share a head noun but each carries a qualifier the other statement never mentions
    ("Billing storage" vs "Reporting storage"): the two statements probably describe different things."""
    ta, tb = {stem(w) for w in content_words(a_title)}, {stem(w) for w in content_words(b_title)}
    if not ta or not tb or not (ta & tb):
        return ""
    full_a = {stem(w) for w in content_words(f"{a_title} {a_content}")}
    full_b = {stem(w) for w in content_words(f"{b_title} {b_content}")}
    only_a, only_b = (ta - tb) - full_b, (tb - ta) - full_a
    if only_a and only_b:
        return f"{sorted(only_a)[0]} vs {sorted(only_b)[0]}"
    return ""


def compare_detailed(a_title: str, a_content: str, b_title: str, b_content: str, *, min_topic: float = 0.3) -> Comparison:
    ta, tb = topic_terms(a_title, a_content), topic_terms(b_title, b_content)
    shared = ta & tb
    if len(shared) < 2 or not ta or not tb:
        return Comparison(0.0, [], [])
    sim = max(jaccard(frozenset(ta), frozenset(tb)), 0.75 * len(shared) / min(len(ta), len(tb)))
    if sim < min_topic:
        return Comparison(sim, sorted(shared)[:8], [])
    a_text, b_text = canon_text(f"{a_title}. {a_content}"), canon_text(f"{b_title}. {b_content}")
    wa, wb = _tokens(a_text), _tokens(b_text)
    signals: list[dict[str, str]] = []

    if bool(wa & _NEG) != bool(wb & _NEG) and _negation_flip((canon_text(a_title), canon_text(a_content)), (canon_text(b_title), canon_text(b_content))):
        who = "first" if wa & _NEG else "second"
        signals.append({"type": "negation", "detail": f"the {who} statement negates a clause the other one affirms"})

    only_a, only_b = differing(quantities(a_text), quantities(b_text))
    if only_a and only_b:
        signals.append({"type": "numbers", "detail": f"different values: {[q.shown for q in only_a[:3]]} vs {[q.shown for q in only_b[:3]]}"})

    # Compare directions only in otherwise identical rules. Two inclusive bounds can meet at equality.
    left, right = _folded(canon_text(a_content)), _folded(canon_text(b_content))
    if _BOUND.sub(" <bound> ", left) == _BOUND.sub(" <bound> ", right):
        for x, y in zip(_BOUND.findall(left), _BOUND.findall(right)):
            if x[0] != y[0] and (len(x) == 1 or len(y) == 1):
                signals.append({"type": "bound", "detail": f"opposite numeric bounds in the same rule: {x} vs {y}"})
                break

    for x, y in _ANTONYMS:
        if (x in wa and y in wb and x not in wb and y not in wa) or (y in wa and x in wb and y not in wb and x not in wa):
            signals.append({"type": "antonym", "detail": f"opposing terms '{x}' vs '{y}'"})
            break

    ca, cb = _choices(a_text), _choices(b_text)
    if ca - cb and cb - ca:
        signals.append({"type": "choice", "detail": f"different choices: {sorted(ca - cb)[:3]} vs {sorted(cb - ca)[:3]}"})
    elif (ca & _rejected(b_text)) or (cb & _rejected(a_text)):
        signals.append({"type": "reversal", "detail": "one statement adopts what the other replaces or drops"})

    out = Comparison(sim, sorted(shared)[:8], signals)
    if signals and not any(s["type"] in _STRONG_ONLY for s in signals):
        note = _scope_divergent(a_title, a_content, b_title, b_content)
        if note:
            out.confidence, out.scope_note = "low", f"the titles name different scopes ({note})"
    return out


def compare(
    a_title: str, a_content: str, b_title: str, b_content: str, *, min_topic: float = 0.3
) -> tuple[float, list[str], list[dict[str, str]]]:
    """Returns (topic_similarity, shared_terms, signals). Signals empty => no conflict."""
    c = compare_detailed(a_title, a_content, b_title, b_content, min_topic=min_topic)
    return c.similarity, c.shared, c.signals

def describe(signals: list[dict[str, str]], shared: list[str], scope_note: str = "") -> str:
    kinds = ", ".join(s["type"] for s in signals)
    first = signals[0]["detail"] if signals else ""
    text = f"same topic ({', '.join(shared[:5])}) but they disagree [{kinds}]: {first}"
    return f"{text}; low confidence: {scope_note}" if scope_note else text

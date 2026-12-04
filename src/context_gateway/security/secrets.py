"""Secret detection and redaction. Pattern-based: catches well-known token formats and key=value secrets,
NOT arbitrary high-entropy strings. Treat as a safety net, not a guarantee."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from ..errors import SecretRejected

_KEY_NAMES = r"api[_-]?key|secret(?:[_-]?key)?|access[_-]?token|auth[_-]?token|password|passwd|client[_-]?secret"

_BUILTIN: list[tuple[str, str]] = [
    ("private_key", r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY(?: BLOCK)?-----[\s\S]*?-----END (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY(?: BLOCK)?-----"),
    ("aws_access_key", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    ("github_token", r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{40,}\b"),
    ("openai_key", r"\bsk-(?:proj-|live-)?[A-Za-z0-9_-]{20,}\b"),
    ("slack_token", r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
    ("google_api_key", r"\bAIza[0-9A-Za-z_-]{35}\b"),
    ("jwt", r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    ("url_credentials", r"\b[a-z][a-z0-9+.-]*://[^\s/:@]+:[^\s/@]{3,}@[^\s/]+"),
    (
        "generic_secret",
        rf"(?i)\b(?:{_KEY_NAMES})\b['\"]?"  # optional quote: JSON/YAML style "password": "..."
        r"\s*[:=]\s*['\"]?([A-Za-z0-9/+_\-.=!@#$%^&*]{8,})['\"]?",
    ),
]
# a mapping key naming a credential (password, db_password, api-key, ...): its string value is treated as a secret
_SECRET_KEY = re.compile(rf"(?i)(?:^|[_\-. ])(?:{_KEY_NAMES})$")
REDACTED_MARK = re.compile(r"\[REDACTED:[A-Za-z0-9_]+\]")


def secret_warning(count: int, kinds: list[str], policy: Literal["redact", "reject", "allow"]) -> str:
    return f"{count} apparent secret(s) ({', '.join(kinds)}) " + (
        "were redacted before storing" if policy == "redact" else "are stored as-is (policy: allow)")


@dataclass(frozen=True)
class SecretFinding:
    kind: str
    start: int
    end: int


@dataclass
class RedactionResult:
    text: str
    findings: list[SecretFinding] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.findings)

    @property
    def kinds(self) -> list[str]:
        return sorted({f.kind for f in self.findings})


class SecretScanner:
    def __init__(self, extra_patterns: list[str] | None = None):
        self._patterns: list[tuple[str, re.Pattern[str]]] = [(k, re.compile(p)) for k, p in _BUILTIN]
        for i, p in enumerate(extra_patterns or []):
            self._patterns.append((f"custom_{i}", re.compile(p)))

    @staticmethod
    def is_secret_key(name: str) -> bool:
        return bool(_SECRET_KEY.search(name.strip()))

    def scrub(
        self, fields: dict[str, Any], *, policy: Literal["redact", "reject", "allow"], what: str,
    ) -> tuple[dict[str, Any], int, list[str]]:
        """Apply the persistence policy to strings, list items, and mapping keys/values at any depth.
        Credential-named mapping keys also protect unrecognized string values. Reject before any write."""
        kinds: list[str] = []

        def text(s: str) -> str:
            found = self.find(s)
            if not found:
                return s
            kinds.extend(f.kind for f in found)
            return self.redact(s).text

        def walk(o: Any, keyed: bool = False) -> Any:
            if isinstance(o, str):
                if keyed and o.strip() and not REDACTED_MARK.fullmatch(o.strip()):
                    kinds.append("secret_field")
                    return "[REDACTED:secret_field]"
                return text(o)
            if isinstance(o, dict):
                out: dict[Any, Any] = {}
                for k, v in o.items():
                    nk = text(k) if isinstance(k, str) else k
                    while nk in out:  # two redacted keys must not overwrite each other
                        nk = f"{nk}~"
                    out[nk] = walk(v, keyed or (isinstance(k, str) and self.is_secret_key(k)))
                return out
            if isinstance(o, (list, tuple)):
                return [walk(v, keyed) for v in o]
            return o

        clean = {k: walk(v) for k, v in fields.items()}
        found = sorted(set(kinds))
        if not kinds or policy == "allow":
            return dict(fields), len(kinds), found
        if policy == "reject":
            raise SecretRejected(
                f"{what} contains {len(kinds)} apparent secret(s) ({', '.join(found)}); nothing was stored",
                hint="remove the secret, or set security.memory_secret_policy to 'redact'",
            )
        return clean, len(kinds), found

    def find(self, text: str) -> list[SecretFinding]:
        spans: list[SecretFinding] = []
        for kind, pat in self._patterns:
            for m in pat.finditer(text):
                # for key=value rules only the value is the secret
                if m.lastindex:
                    spans.append(SecretFinding(kind, m.start(m.lastindex), m.end(m.lastindex)))
                else:
                    spans.append(SecretFinding(kind, m.start(), m.end()))
        spans.sort(key=lambda f: (f.start, -f.end))
        merged: list[SecretFinding] = []
        for f in spans:
            if merged and f.start < merged[-1].end:
                continue
            merged.append(f)
        return merged

    def redact(self, text: str) -> RedactionResult:
        findings = self.find(text)
        if not findings:
            return RedactionResult(text, [])
        out: list[str] = []
        pos = 0
        for f in findings:
            out.append(text[pos : f.start])
            out.append(f"[REDACTED:{f.kind}]" + "\n" * text.count("\n", f.start, f.end))  # keep line numbers stable
            pos = f.end
        out.append(text[pos:])
        return RedactionResult("".join(out), findings)

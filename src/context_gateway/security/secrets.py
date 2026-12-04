"""Secret detection and redaction. Pattern-based: catches well-known token formats and key=value secrets,
NOT arbitrary high-entropy strings. Treat as a safety net, not a guarantee."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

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

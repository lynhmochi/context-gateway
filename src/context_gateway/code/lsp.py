"""Language-server adapter interface. INTERFACE ONLY: no LSP client is bundled. A concrete adapter can implement
`LspAdapter` and be registered on Services to upgrade text-based reference finding to semantic navigation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LspLocation:
    path: str
    line: int
    column: int = 0
    kind: str = "reference"


class LspAdapter(Protocol):
    name: str

    def available(self) -> bool: ...

    def definitions(self, path: str, line: int, column: int) -> list[LspLocation]: ...

    def references(self, path: str, line: int, column: int) -> list[LspLocation]: ...


class NullLspAdapter:
    name = "none"

    def available(self) -> bool:
        return False

    def definitions(self, path: str, line: int, column: int) -> list[LspLocation]:
        return []

    def references(self, path: str, line: int, column: int) -> list[LspLocation]:
        return []

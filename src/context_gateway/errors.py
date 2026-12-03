"""Gateway error hierarchy. Every error carries a stable machine-readable code and an optional hint."""

from __future__ import annotations

from typing import Any


class GatewayError(Exception):
    code = "INTERNAL_ERROR"

    def __init__(self, message: str, *, hint: str | None = None, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.details = details or {}

    def __str__(self) -> str:
        text = f"[{self.code}] {self.message}"
        if self.hint:
            text += f" Hint: {self.hint}"
        return text


class InvalidInput(GatewayError):
    code = "INVALID_INPUT"


class NotFound(GatewayError):
    code = "NOT_FOUND"


class ProjectNotFound(NotFound):
    code = "PROJECT_NOT_FOUND"


class ProjectExists(GatewayError):
    code = "PROJECT_EXISTS"


class PathViolation(GatewayError):
    code = "PATH_OUTSIDE_WORKSPACE"


class ScopeViolation(GatewayError):
    code = "SCOPE_VIOLATION"


class AccessDenied(GatewayError):
    code = "ACCESS_DENIED"


class ProtectedMemory(GatewayError):
    code = "PROTECTED_MEMORY"


class VersionConflict(GatewayError):
    code = "VERSION_CONFLICT"


class ConflictDetected(GatewayError):
    code = "CONFLICT_DETECTED"


class SecretRejected(GatewayError):
    code = "SECRET_DETECTED"


class EmbeddingUnavailable(GatewayError):
    code = "EMBEDDING_UNAVAILABLE"


class IndexBusy(GatewayError):
    code = "INDEX_IN_PROGRESS"


class SourceMissing(GatewayError):
    code = "SOURCE_MISSING"


class ConfigError(GatewayError):
    code = "CONFIG_ERROR"


class StorageError(GatewayError):
    code = "STORAGE_ERROR"

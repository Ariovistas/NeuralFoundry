"""Typed failures. Codes follow the plan's failure taxonomy (S04 / SCHEDULER) and CLI exit codes (S05)."""

from __future__ import annotations

# CLI exit codes from the plan: 0 success, 2 invalid, 3 failed job, 4 blocked qualification.
EXIT_INVALID = 2
EXIT_JOB_FAILED = 3
EXIT_BLOCKED = 4


class NFError(Exception):
    code = "INPUT_INVALID"
    exit_code = EXIT_INVALID

    def __init__(self, message: str, *, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict:
        return {"error": self.code, "message": self.message, "details": self.details}


class InputInvalid(NFError):
    code = "INPUT_INVALID"


class SplitLeakage(NFError):
    code = "SPLIT_LEAKAGE"


class UnsupportedModel(NFError):
    code = "UNSUPPORTED_MODEL"


class GraphCompileError(UnsupportedModel):
    code = "GRAPH_COMPILE"


class NonFinite(NFError):
    code = "NONFINITE"
    exit_code = EXIT_JOB_FAILED


class JobFailed(NFError):
    code = "JOB_FAILED"
    exit_code = EXIT_JOB_FAILED


class ExportMismatch(NFError):
    code = "EXPORT_MISMATCH"
    exit_code = EXIT_BLOCKED


class Blocked(NFError):
    """A qualification or governance hold, e.g. the sealed holdout or an incompatible comparison."""

    code = "BLOCKED"
    exit_code = EXIT_BLOCKED


class NotFound(NFError):
    code = "NOT_FOUND"


class Corrupt(NFError):
    code = "CORRUPT"
    exit_code = EXIT_BLOCKED

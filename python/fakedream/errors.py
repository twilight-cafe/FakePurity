"""Error taxonomy shared by every layer.

The numeric ``number`` is part of the HTTP contract and must never be renumbered;
``exit_code`` is derived from it so the command line and the HTTP API agree.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class ErrorCode(Enum):
    kOk = ("kOk", 0)
    kInvalidArgument = ("kInvalidArgument", 1000)
    kNotFound = ("kNotFound", 1001)
    kConflict = ("kConflict", 1002)
    kParseError = ("kParseError", 1003)
    kIoError = ("kIoError", 1004)
    kDatabaseError = ("kDatabaseError", 1005)
    kAlgorithmUnavailable = ("kAlgorithmUnavailable", 2000)
    kTrainingFailed = ("kTrainingFailed", 2001)
    kCancelled = ("kCancelled", 2002)
    kModelLoadFailed = ("kModelLoadFailed", 2003)
    kInferenceFailed = ("kInferenceFailed", 2004)
    kNotImplemented = ("kNotImplemented", 2005)
    kPreprocessFailed = ("kPreprocessFailed", 2006)
    kScriptRejected = ("kScriptRejected", 2007)
    kDeviceUnavailable = ("kDeviceUnavailable", 2008)
    kResourceLimitExceeded = ("kResourceLimitExceeded", 3000)
    kInternal = ("kInternal", 5000)

    def __init__(self, code: str, number: int) -> None:
        self.code = code
        self.number = number

    @property
    def exit_code(self) -> int:
        if self.number == 0:
            return 0
        if self.number in (1000, 1003):
            return 2
        if self.number in (1001, 1002):
            return 3
        if self.number in (1004, 1005):
            return 4
        if self.number == 2002:
            return 6
        return 5

    @property
    def http_status(self) -> int:
        return http_status_for_error(self)


def http_status_for_error(code: ErrorCode) -> int:
    """Map an error code onto the status code every route returns."""

    if code is ErrorCode.kNotFound:
        return 404
    if code in (
        ErrorCode.kConflict,
        ErrorCode.kAlgorithmUnavailable,
        ErrorCode.kDeviceUnavailable,
    ):
        return 409
    if code is ErrorCode.kNotImplemented:
        return 501
    if code is ErrorCode.kResourceLimitExceeded:
        return 429
    if code is ErrorCode.kCancelled:
        return 499
    if code in (
        ErrorCode.kInvalidArgument,
        ErrorCode.kParseError,
        ErrorCode.kScriptRejected,
    ):
        return 400
    if code in (
        ErrorCode.kPreprocessFailed,
        ErrorCode.kTrainingFailed,
        ErrorCode.kModelLoadFailed,
        ErrorCode.kInferenceFailed,
    ):
        return 422
    return 500


@dataclass
class CommandError(Exception):
    """Raised anywhere in the stack; rendered as the standard error envelope."""

    code: ErrorCode
    message: str
    detail: str | None = None

    def __post_init__(self) -> None:
        super().__init__(self.message)

    def to_error(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code.code,
            "number": self.code.number,
            "message": self.message,
        }
        if self.detail:
            payload["detail"] = self.detail
        return payload


def invalid(message: str, detail: str | None = None) -> CommandError:
    return CommandError(ErrorCode.kInvalidArgument, message, detail)


def not_found(message: str, detail: str | None = None) -> CommandError:
    return CommandError(ErrorCode.kNotFound, message, detail)


def conflict(message: str, detail: str | None = None) -> CommandError:
    return CommandError(ErrorCode.kConflict, message, detail)


def parse_error(message: str, detail: str | None = None) -> CommandError:
    return CommandError(ErrorCode.kParseError, message, detail)


def io_error(message: str, detail: str | None = None) -> CommandError:
    return CommandError(ErrorCode.kIoError, message, detail)


def db_error(message: str, detail: str | None = None) -> CommandError:
    return CommandError(ErrorCode.kDatabaseError, message, detail)


def preprocess_failed(message: str, detail: str | None = None) -> CommandError:
    return CommandError(ErrorCode.kPreprocessFailed, message, detail)


def script_rejected(message: str, detail: str | None = None) -> CommandError:
    return CommandError(ErrorCode.kScriptRejected, message, detail)


def device_unavailable(message: str, detail: str | None = None) -> CommandError:
    return CommandError(ErrorCode.kDeviceUnavailable, message, detail)


def training_failed(message: str, detail: str | None = None) -> CommandError:
    return CommandError(ErrorCode.kTrainingFailed, message, detail)


def inference_failed(message: str, detail: str | None = None) -> CommandError:
    return CommandError(ErrorCode.kInferenceFailed, message, detail)


def model_load_failed(message: str, detail: str | None = None) -> CommandError:
    return CommandError(ErrorCode.kModelLoadFailed, message, detail)


def algorithm_unavailable(message: str, detail: str | None = None) -> CommandError:
    return CommandError(ErrorCode.kAlgorithmUnavailable, message, detail)


def not_implemented(message: str, detail: str | None = None) -> CommandError:
    return CommandError(ErrorCode.kNotImplemented, message, detail)


def resource_limit(message: str, detail: str | None = None) -> CommandError:
    return CommandError(ErrorCode.kResourceLimitExceeded, message, detail)


def internal(message: str, detail: str | None = None) -> CommandError:
    return CommandError(ErrorCode.kInternal, message, detail)


def cancelled(message: str, detail: str | None = None) -> CommandError:
    return CommandError(ErrorCode.kCancelled, message, detail)


def error_envelope(
    error: CommandError, *, command_path: bool = False
) -> dict[str, Any]:
    """Render the envelope used by non-command routes (and by commands)."""

    payload: dict[str, Any] = {"ok": False, "error": error.to_error()}
    if command_path:
        payload["exit_code"] = error.code.exit_code
    return payload

"""Command registry: the single entry point the HTTP layer calls."""

from __future__ import annotations

from typing import Optional

from .handlers import SPECS, AppContext, commands_document, dispatch, resolve
from .spec import help_text

__all__ = [
    "SPECS",
    "AppContext",
    "commands_document",
    "dispatch",
    "resolve",
    "help_for",
]


def help_for(name: Optional[str] = None) -> str:
    return help_text(SPECS, name)

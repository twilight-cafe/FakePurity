"""The command layer: one entry point, one spec per command."""

from .handlers import AppContext, commands_document, dispatch
from .spec import CommandSpec, help_text

__all__ = ["AppContext", "commands_document", "dispatch", "CommandSpec", "help_text"]

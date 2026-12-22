"""Command descriptions: one spec drives introspection, help and validation.

``GET /v1/commands`` is generated from :data:`SPECS`; ``GET /v1/help`` renders the
same data as text.  Adding a command means adding one spec and one handler.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from ..errors import invalid
from ..spec import ParamSpec, coerce_document


@dataclass
class ArgSpec:
    name: str
    type: str = "string"
    required: bool = False
    default: Any = None
    description: str = ""

    def to_json(self) -> dict[str, Any]:
        document: dict[str, Any] = {
            "name": self.name,
            "type": self.type,
            "required": self.required,
            "description": self.description,
        }
        if self.default is not None:
            document["default"] = self.default
        return document

    def as_param(self) -> ParamSpec:
        return ParamSpec(
            name=self.name,
            type=self.type,
            required=self.required,
            default=self.default,
            description=self.description,
        )


@dataclass
class CommandSpec:
    name: str
    summary: str
    description: str = ""
    aliases: tuple[str, ...] = ()
    positionals: tuple[ArgSpec, ...] = ()
    options: tuple[ParamSpec, ...] = ()
    scope_workspace: bool = False
    examples: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def synopsis(self) -> str:
        parts = [self.name]
        for argument in self.positionals:
            parts.append(f"<{argument.name}>" if argument.required else f"[{argument.name}]")
        for option in self.options:
            if option.required:
                parts.append(f"--{option.name} <{option.type}>")
            else:
                parts.append(f"[--{option.name} <{option.type}>]")
        return " ".join(parts)

    def to_json(self) -> dict[str, Any]:
        document = {
            "name": self.name,
            "summary": self.summary,
            "description": self.description,
            "synopsis": self.synopsis(),
            "aliases": list(self.aliases),
            "scope_workspace": self.scope_workspace,
            "positionals": [argument.to_json() for argument in self.positionals],
            "options": [option.to_json() for option in self.options],
        }
        if self.examples:
            document["examples"] = [
                {"args": example.get("args", {}), "note": example.get("note", "")}
                for example in self.examples
            ]
        return document

    # -- binding ---------------------------------------------------------
    def bind(self, raw: Any) -> tuple[dict[str, Any], list[str]]:
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise invalid(
                f"args for command '{self.name}' must be a JSON object",
                f"got {type(raw).__name__}",
            )
        values, warnings = coerce_document(
            self.options,
            {key: raw[key] for key in raw if key in {option.name for option in self.options}},
            context=f"command {self.name}",
            strict=False,
        )
        known = {option.name for option in self.options} | {
            argument.name for argument in self.positionals
        } | {"workspace"}
        for key in raw:
            if key not in known and key not in {option.name for option in self.options}:
                warnings.append(f"unknown argument '{key}' for command {self.name}")
        for argument in self.positionals:
            if argument.name in raw:
                values[argument.name] = argument.as_param().coerce(raw[argument.name])
            elif argument.required and argument.default is None:
                raise invalid(
                    f"command {self.name} is missing the positional argument '{argument.name}'"
                )
            else:
                values[argument.name] = argument.default
        if self.scope_workspace:
            workspace = raw.get("workspace")
            if workspace is None or workspace == "":
                raise invalid(
                    f"command {self.name} needs a workspace",
                    'add "workspace": "<name>" to args',
                )
            values["workspace"] = str(workspace)
        return values, warnings


def help_text(specs: Sequence[CommandSpec], name: Optional[str] = None) -> str:
    if name is not None:
        spec = next((item for item in specs if item.name == name or name in item.aliases), None)
        if spec is None:
            raise invalid(
                f"unknown command '{name}'",
                "run help without a command to see every command",
            )
        lines = [spec.synopsis(), "", spec.summary]
        if spec.description:
            lines.append(spec.description)
        if spec.positionals:
            lines += ["", "positional arguments:"]
            for argument in spec.positionals:
                default = "" if argument.default is None else f" (default {argument.default})"
                lines.append(f"  {argument.name:<20} {argument.description}{default}")
        if spec.options:
            lines += ["", "options:"]
            for option in spec.options:
                default = "" if option.default is None else f" (default {option.default!r})"
                choices = (
                    f" [{', '.join(option.choices)}]" if option.choices else ""
                )
                lines.append(
                    f"  --{option.name:<18} {option.type:<11} {option.description}{choices}{default}"
                )
        return "\n".join(lines)
    lines = ["FakeDream command reference", ""]
    for spec in specs:
        lines.append(f"  {spec.name:<14} {spec.summary}")
    lines.append("")
    lines.append("Run help?command=<name> for the parameters of one command.")
    return "\n".join(lines)

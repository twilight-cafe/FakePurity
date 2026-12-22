"""Layered configuration: defaults -> file -> environment -> command line.

Only the keys registered in :data:`SETTINGS` are understood; each one carries the
bounds that both the loader and ``config-set`` validate against, so a value that
can be written is always a value that can be read back.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from .errors import CommandError, ErrorCode, invalid, not_found
from .layout import replace_with_retry, temporary_path


@dataclass(frozen=True)
class Setting:
    kind: str
    default: Any
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    choices: Optional[tuple[str, ...]] = None
    description: str = ""

    def coerce(self, raw: Any, key: str) -> Any:
        if self.kind == "integer":
            if isinstance(raw, bool):
                raise invalid(f"setting '{key}' expects an integer", repr(raw))
            if isinstance(raw, int):
                value = raw
            elif isinstance(raw, float) and raw.is_integer():
                value = int(raw)
            elif isinstance(raw, str) and raw.strip().lstrip("+-").isdigit():
                try:
                    value = int(raw.strip())
                except ValueError as exc:
                    # CPython rejects int(str) beyond 4300 digits; that ValueError
                    # used to escape config-set as an internal error.
                    raise invalid(
                        f"setting '{key}' expects an integer", repr(raw)
                    ) from exc
            else:
                raise invalid(f"setting '{key}' expects an integer", repr(raw))
        elif self.kind == "boolean":
            if isinstance(raw, bool):
                value = raw
            elif isinstance(raw, int) and raw in (0, 1):
                value = bool(raw)
            elif isinstance(raw, str) and raw.strip().lower() in _TRUE_WORDS:
                value = True
            elif isinstance(raw, str) and raw.strip().lower() in _FALSE_WORDS:
                value = False
            else:
                raise invalid(f"setting '{key}' expects a boolean", repr(raw))
        elif self.kind == "number":
            if isinstance(raw, bool):
                raise invalid(f"setting '{key}' expects a number", repr(raw))
            try:
                value = float(raw)
            except (TypeError, ValueError) as exc:
                raise invalid(f"setting '{key}' expects a number", repr(raw)) from exc
        else:
            if isinstance(raw, (dict, list)):
                raise invalid(f"setting '{key}' expects a string", repr(raw))
            value = str(raw)
            if self.choices is not None and value not in self.choices:
                raise invalid(
                    f"setting '{key}' must be one of {', '.join(self.choices)}", value
                )
        if self.minimum is not None and value < self.minimum:
            raise invalid(
                f"setting '{key}' must be >= {self.minimum}", str(value)
            )
        if self.maximum is not None and value > self.maximum:
            raise invalid(
                f"setting '{key}' must be <= {self.maximum}", str(value)
            )
        return value


_TRUE_WORDS = ("1", "true", "yes", "on")
_FALSE_WORDS = ("0", "false", "no", "off")

SETTINGS: dict[str, Setting] = {
    "logging.level": Setting(
        "string",
        "info",
        choices=("trace", "debug", "info", "warning", "error", "critical", "off"),
        description="minimum level written to the console and the log file",
    ),
    "logging.console": Setting("boolean", True, description="echo log lines to stderr"),
    "logging.file": Setting(
        "boolean", True, description="append log lines to logs/fakedream.log"
    ),
    "logging.max_file_bytes": Setting(
        "integer", 10 * 1024 * 1024, 1024, 2**63 - 1, description="rotate above this size"
    ),
    "logging.max_files": Setting(
        "integer", 5, 0, 1000, description="rotated files kept next to the active log"
    ),
    "server.host": Setting(
        "string", "127.0.0.1", description="listen address; loopback only"
    ),
    "server.port": Setting("integer", 8899, 0, 65535, description="listen port; 0 = pick"),
    "server.worker_threads": Setting(
        "integer", 4, 1, 256, description="connection threads; one is reserved for events"
    ),
    "server.static_root": Setting(
        "string", "", description="directory served under / when no API route matches"
    ),
    "server.events_enabled": Setting(
        "boolean", True, description="wire the NDJSON event stream"
    ),
    "server.heartbeat_seconds": Setting(
        "integer", 15, 0, 86400, description="idle keep-alive interval on /v1/events"
    ),
    "tool.threads": Setting(
        "integer", 0, 0, 4096, description="0 = number of CPU cores"
    ),
    "tool.log_ring_size": Setting(
        "integer", 200, 0, 1000000, description="events replayed to new subscribers"
    ),
    "train.device": Setting(
        "string",
        "auto",
        choices=("auto", "cpu", "cuda"),
        description="torch device; 'auto' prefers CUDA when it is available",
    ),
    "sandbox.timeout_seconds": Setting(
        "integer", 60, 1, 86400, description="wall clock limit for one user script"
    ),
    "data_root": Setting(
        "string", "", description="where fd_data lives; empty = next to the package"
    ),
}

_ENV_PREFIX = "FAKEDREAM_"


def env_name(key: str) -> str:
    return _ENV_PREFIX + key.upper().replace(".", "_")


def default_config_path(data_root: Path) -> Path:
    return data_root / "config" / "fakedream.json"


def _flatten(document: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in document.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(_flatten(value, f"{dotted}."))
        else:
            flat[dotted] = value
    return flat


def _nest(flat: Mapping[str, Any]) -> dict[str, Any]:
    nested: dict[str, Any] = {}
    for key, value in flat.items():
        cursor = nested
        parts = key.split(".")
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = value
    return nested


@dataclass(frozen=True)
class ConfigEntry:
    key: str
    value: Any
    source: str
    description: str


class Config:
    """Resolved settings plus the provenance of every value.

    ``environment`` and ``overrides`` are the two upper layers that produced
    ``values``.  Keeping them lets ``config-set`` reload the file without
    silently dropping a value that came from the environment or the command
    line.
    """

    def __init__(
        self,
        data_root: Path,
        values: dict[str, Any],
        sources: dict[str, str],
        file_path: Optional[Path],
        config_file_read: bool,
        environment: Optional[Mapping[str, str]] = None,
        overrides: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.data_root = data_root
        self._values = values
        self._sources = sources
        self.file_path = file_path
        self.config_file_read = config_file_read
        self.environment = dict(environment or {})
        self.overrides = dict(overrides or {})

    # -- access ---------------------------------------------------------
    def __getitem__(self, key: str) -> Any:
        return self._values[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._values.get(key, default)

    def entries(self) -> list[ConfigEntry]:
        rows = [
            ConfigEntry(key, self._values[key], self._sources[key], spec.description)
            for key, spec in SETTINGS.items()
            if key != "data_root"
        ]
        rows.append(
            ConfigEntry(
                "data_root",
                str(self.data_root),
                self._sources.get("data_root", "default"),
                SETTINGS["data_root"].description,
            )
        )
        if self.config_file_read and self.file_path is not None:
            rows.append(ConfigEntry("config_file", str(self.file_path), "file", ""))
        return rows

    def lookup(self, key: str) -> ConfigEntry:
        for entry in self.entries():
            if entry.key == key:
                return entry
        raise not_found(f"unknown configuration key '{key}'", "run `config` for the list")

    def to_json(self) -> dict[str, Any]:
        return {
            "data_root": str(self.data_root),
            "config_file": str(self.file_path) if self.file_path else "",
            "settings": {key: self._values[key] for key in SETTINGS if key != "data_root"},
        }

    # -- derivation -----------------------------------------------------
    @property
    def threads(self) -> int:
        configured = int(self._values["tool.threads"])
        return configured if configured > 0 else (os.cpu_count() or 1)

    @property
    def static_root(self) -> Optional[Path]:
        raw = str(self._values["server.static_root"]).strip()
        return Path(raw) if raw else None

    @property
    def device(self) -> str:
        return str(self._values["train.device"])


def load_config(
    *,
    data_root: Path,
    config_path: Optional[Path] = None,
    env: Optional[Mapping[str, str]] = None,
    overrides: Optional[Mapping[str, Any]] = None,
) -> Config:
    """Resolve the configuration stack.

    ``overrides`` are already-coerced command line values and win over everything
    else.  A ``--config`` path that does not exist is an error; the default path
    simply stays absent.
    """

    environment = dict(os.environ if env is None else env)
    values: dict[str, Any] = {key: spec.default for key, spec in SETTINGS.items()}
    sources: dict[str, str] = {key: "default" for key in SETTINGS}

    explicit_file = config_path is not None
    file_path = config_path or default_config_path(data_root)
    read_file = False
    if explicit_file and not file_path.exists():
        raise invalid(
            f"configuration file '{file_path}' does not exist",
            "create it first, or omit --config to use the default location",
        )
    if file_path.exists():
        raw_text = file_path.read_text(encoding="utf-8")
        try:
            document = json.loads(raw_text) if raw_text.strip() else {}
        except json.JSONDecodeError as exc:
            raise CommandError(
                ErrorCode.kParseError,
                f"configuration file '{file_path}' is not valid JSON",
                str(exc),
            ) from exc
        if not isinstance(document, dict):
            raise CommandError(
                ErrorCode.kParseError,
                f"configuration file '{file_path}' must contain a JSON object",
            )
        read_file = True
        for key, raw in _flatten(document).items():
            spec = SETTINGS.get(key)
            if spec is None:
                raise invalid(
                    f"unknown configuration key '{key}'",
                    f"file: {file_path}",
                )
            values[key] = spec.coerce(raw, key)
            sources[key] = "file"

    for key, spec in SETTINGS.items():
        raw = environment.get(env_name(key))
        if raw is None:
            continue
        values[key] = spec.coerce(raw, key)
        sources[key] = "environment"

    for key, raw in (overrides or {}).items():
        if raw is None:
            continue
        spec = SETTINGS[key]
        values[key] = spec.coerce(raw, key)
        sources[key] = "command-line"

    resolved_root = data_root
    if sources.get("data_root") in ("environment", "command-line"):
        candidate = str(values["data_root"]).strip()
        if candidate:
            resolved_root = Path(candidate).expanduser().resolve()

    return Config(
        resolved_root,
        values,
        sources,
        file_path,
        read_file,
        environment,
        overrides,
    )


def write_settings(file_path: Path, assignments: Iterable[str]) -> dict[str, Any]:
    """Apply ``key=value`` assignments to a configuration file.

    The file keeps whatever else it already contains; only the named keys change.
    Returns the applied pairs together with the written path.
    """

    existing: dict[str, Any] = {}
    if file_path.exists():
        text = file_path.read_text(encoding="utf-8")
        if text.strip():
            try:
                existing = json.loads(text)
            except json.JSONDecodeError as exc:
                raise CommandError(
                    ErrorCode.kParseError,
                    f"configuration file '{file_path}' is not valid JSON",
                    str(exc),
                ) from exc
    if not isinstance(existing, dict):
        raise CommandError(
            ErrorCode.kParseError,
            f"configuration file '{file_path}' must contain a JSON object",
        )

    flat = _flatten(existing)
    applied: list[dict[str, Any]] = []
    for assignment in assignments:
        if "=" not in assignment:
            raise invalid(
                f"setting '{assignment}' is not of the form key=value",
                "example: logging.level=debug",
            )
        key, _, raw = assignment.partition("=")
        key = key.strip()
        spec = SETTINGS.get(key)
        if spec is None:
            raise not_found(
                f"unknown configuration key '{key}'", "run `config` for the list"
            )
        value = spec.coerce(raw.strip(), key)
        flat[key] = value
        applied.append({"key": key, "value": value})

    file_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_path(file_path)
    temporary.write_text(
        json.dumps(_nest(flat), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    replace_with_retry(temporary, file_path)
    return {"file": str(file_path), "applied": applied}

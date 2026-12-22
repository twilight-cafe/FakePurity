"""An optional schema contract for datasets, splits and inference input.

A schema pins three things the rest of the pipeline would otherwise discover at
encoding time: which columns must exist, which kind every declared column has,
and whether unknown extra columns are allowed.  It is deliberately small -- the
actual values are still inferred by :mod:`fakedream.data.kinds` -- so the same
document can be stored in ``split.json`` and in the hand-off ``meta`` and checked
again when a file is scored.
"""

from __future__ import annotations

from typing import Any, Optional

from ..errors import invalid, preprocess_failed
from .kinds import KINDS
from .table import Table

SCHEMA_KEYS: tuple[str, ...] = ("required", "kinds", "allow_extra")


def normalize_schema(raw: Any) -> dict[str, Any]:
    """Validate the user document and return the canonical form."""

    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise invalid("schema must be a JSON object", 'example: {"required":["date"]}')
    unknown = sorted(set(raw) - set(SCHEMA_KEYS))
    if unknown:
        raise invalid(
            "schema has unknown key(s): " + ", ".join(unknown),
            "use required, kinds and allow_extra",
        )
    required_raw = raw.get("required", [])
    if required_raw is None:
        required_raw = []
    if not isinstance(required_raw, (list, tuple)):
        raise invalid("schema.required must be a list of column names")
    required: list[str] = []
    for name in required_raw:
        if not isinstance(name, str) or not name.strip():
            raise invalid("every schema.required entry must be a non-empty name", repr(name))
        if name not in required:
            required.append(name)
    kinds_raw = raw.get("kinds", {})
    if kinds_raw is None:
        kinds_raw = {}
    if not isinstance(kinds_raw, dict):
        raise invalid("schema.kinds must be an object of column to kind")
    kinds: dict[str, str] = {}
    for name, kind in kinds_raw.items():
        if not isinstance(name, str) or not name.strip():
            raise invalid("every schema.kinds key must be a non-empty name", repr(name))
        if kind not in KINDS:
            raise invalid(
                f"schema.kinds['{name}']='{kind}' is not a kind",
                "use: " + ", ".join(KINDS),
            )
        kinds[name] = kind
    allow_extra = raw.get("allow_extra", True)
    if not isinstance(allow_extra, bool):
        raise invalid("schema.allow_extra must be a boolean", repr(allow_extra))
    if not required and not kinds:
        # An empty contract can only be a no-op: with no declared column there
        # is nothing that ``allow_extra=false`` could allow, and rejecting every
        # column is never what "empty schema" means.
        return {}
    return {"required": required, "kinds": kinds, "allow_extra": allow_extra}


def schema_for_frame(schema: dict[str, Any], dropped: Optional[str] = None) -> dict[str, Any]:
    """The same contract after a partition column has been removed."""

    if not schema or not dropped:
        return dict(schema)
    required = [name for name in schema["required"] if name != dropped]
    kinds = {name: kind for name, kind in schema["kinds"].items() if name != dropped}
    return {"required": required, "kinds": kinds, "allow_extra": schema["allow_extra"]}


def validate_table_schema(
    table: Table, schema: dict[str, Any], *, description: str
) -> None:
    """Refuse a table that breaks the required columns, kinds or extra rule."""

    if not schema:
        return
    if not schema["required"] and not schema["kinds"]:
        return
    missing = [name for name in schema["required"] if name not in table.names]
    if missing:
        raise invalid(
            f"{description} is missing required column(s): " + ", ".join(missing),
            "available columns: " + ", ".join(table.names),
        )
    declared = list(schema["kinds"])
    absent = [name for name in declared if name not in table.names]
    if absent:
        raise invalid(
            f"{description} is missing column(s) declared in schema.kinds: "
            + ", ".join(absent),
            "available columns: " + ", ".join(table.names),
        )
    mismatched = [
        f"{name} (expected {schema['kinds'][name]}, got {table.kinds.get(name, 'text')})"
        for name in declared
        if table.kinds.get(name, "text") != schema["kinds"][name]
    ]
    if mismatched:
        raise invalid(
            f"{description} has column kind mismatch(es): " + ", ".join(mismatched),
            "cast the column with a cast step, or fix the source file",
        )
    if not schema["allow_extra"]:
        allowed = set(schema["required"]) | set(schema["kinds"])
        extra = [name for name in table.names if name not in allowed]
        if extra:
            raise invalid(
                f"{description} has column(s) the schema does not allow: "
                + ", ".join(extra),
                "declare them in schema.kinds or set allow_extra=true",
            )


def require_same_schema(tables: dict[str, Table], *, description: str) -> None:
    """train/verify/test must have identical names and kinds."""

    reference = tables.get("train")
    if reference is None:  # pragma: no cover - every caller passes all three
        return
    for split in ("verify", "test"):
        table = tables[split]
        if table.names != reference.names:
            missing = [name for name in reference.names if name not in table.names]
            extra = [name for name in table.names if name not in reference.names]
            detail = []
            if missing:
                detail.append("missing: " + ", ".join(missing))
            if extra:
                detail.append("extra: " + ", ".join(extra))
            raise preprocess_failed(
                f"{description}: the '{split}' split schema differs from train",
                "; ".join(detail) or "check the column order",
            )
        mismatched = [
            f"{name} (train {reference.kinds.get(name, 'text')}, {split} "
            f"{table.kinds.get(name, 'text')})"
            for name in reference.names
            if table.kinds.get(name, "text") != reference.kinds.get(name, "text")
        ]
        if mismatched:
            raise preprocess_failed(
                f"{description}: the '{split}' split column kinds differ from train",
                ", ".join(mismatched),
            )

"""The column mapping: the single description of a dataset shared by training,
inference and every read-only view.

Roles: ``feature`` (goes into the model), ``label`` (the target), ``id`` (kept for
display, never a feature) and ``ignored`` (dropped from modelling but kept in the
hand-off so results can be joined back to the input).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

from ..errors import invalid

ROLE_FEATURE = "feature"
ROLE_LABEL = "label"
ROLE_ID = "id"
ROLE_IGNORED = "ignored"


@dataclass
class ColumnSpec:
    ordinal: int
    name: str
    role: str
    kind: str
    encoding: str = "passthrough"
    params: dict = field(default_factory=dict)
    base_name: str = ""
    window_position: int = -1

    def to_json(self) -> dict:
        return {
            "ordinal": self.ordinal,
            "name": self.name,
            "role": self.role,
            "kind": self.kind,
            "encoding": self.encoding,
            "params": self.params,
            "base_name": self.base_name,
            "window_position": self.window_position,
        }

    @classmethod
    def from_json(cls, document: dict) -> "ColumnSpec":
        return cls(
            ordinal=int(document.get("ordinal", 0)),
            name=document["name"],
            role=document["role"],
            kind=document["kind"],
            encoding=document.get("encoding", "passthrough"),
            params=dict(document.get("params") or {}),
            base_name=document.get("base_name", ""),
            window_position=int(document.get("window_position", -1)),
        )


def assign_columns(
    names: Sequence[str],
    kinds: dict[str, str],
    *,
    label: Optional[str] = None,
    ids: Iterable[str] = (),
    ignored: Iterable[str] = (),
) -> list[ColumnSpec]:
    """Build the column mapping, validating the requested roles."""

    known = list(names)
    id_set = set(ids)
    ignored_set = set(ignored)
    for role, values in (("id", id_set), ("ignored", ignored_set)):
        missing = values - set(known)
        if missing:
            raise invalid(
                f"columns marked as {role} are not in the dataset: "
                + ", ".join(sorted(missing))
            )
    if label is not None and label not in known:
        raise invalid(
            f"label column '{label}' is not in the dataset",
            "available columns: " + ", ".join(known),
        )
    if label is not None and label in id_set:
        raise invalid(f"column '{label}' cannot be both the label and an id")
    if label is not None and label in ignored_set:
        raise invalid(f"column '{label}' cannot be both the label and ignored")
    overlap = id_set & ignored_set
    if overlap:
        raise invalid(
            "columns cannot be both ids and ignored: " + ", ".join(sorted(overlap))
        )
    columns: list[ColumnSpec] = []
    for index, name in enumerate(known):
        if name == label:
            role = ROLE_LABEL
        elif name in id_set:
            role = ROLE_ID
        elif name in ignored_set:
            role = ROLE_IGNORED
        else:
            role = ROLE_FEATURE
        columns.append(
            ColumnSpec(
                ordinal=index,
                name=name,
                role=role,
                kind=kinds.get(name, "text"),
            )
        )
    return columns


def feature_names(columns: Iterable[ColumnSpec]) -> list[str]:
    return [column.name for column in columns if column.role == ROLE_FEATURE]


def label_name(columns: Iterable[ColumnSpec]) -> Optional[str]:
    for column in columns:
        if column.role == ROLE_LABEL:
            return column.name
    return None


def by_name(columns: Iterable[ColumnSpec]) -> dict[str, ColumnSpec]:
    return {column.name: column for column in columns}


def to_json(columns: Iterable[ColumnSpec]) -> list[dict]:
    return [column.to_json() for column in columns]


def from_json(documents: Iterable[dict]) -> list[ColumnSpec]:
    return [ColumnSpec.from_json(document) for document in documents]


def with_base_names(columns: Sequence[ColumnSpec], window: int) -> list[ColumnSpec]:
    """Expand a single-row mapping into a windowed one.

    Feature ``x`` becomes ``x_w0`` .. ``x_w{window-1}``; the last position is the
    current row.  The label keeps its name so metrics and predictions do not need
    to know about the window at all.
    """

    if window <= 1:
        return list(columns)
    expanded: list[ColumnSpec] = []
    ordinal = 0
    for column in columns:
        if column.role == ROLE_FEATURE:
            for position in range(window):
                expanded.append(
                    ColumnSpec(
                        ordinal=ordinal,
                        name=f"{column.name}_w{position}",
                        role=ROLE_FEATURE,
                        kind=column.kind,
                        encoding=column.encoding,
                        params=dict(column.params),
                        base_name=column.name,
                        window_position=position,
                    )
                )
                ordinal += 1
        else:
            expanded.append(
                ColumnSpec(
                    ordinal=ordinal,
                    name=column.name,
                    role=column.role,
                    kind=column.kind,
                    encoding=column.encoding,
                    params=dict(column.params),
                )
            )
            ordinal += 1
    return expanded

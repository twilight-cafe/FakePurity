"""Dataset reading, splitting, column mapping and window construction."""

from .columns import (
    ROLE_FEATURE,
    ROLE_ID,
    ROLE_IGNORED,
    ROLE_LABEL,
    ColumnSpec,
    assign_columns,
    feature_names,
    label_name,
)
from .table import Table, read_table, write_csv
from .window import apply_window, window_feature_names

__all__ = [
    "ROLE_FEATURE",
    "ROLE_ID",
    "ROLE_IGNORED",
    "ROLE_LABEL",
    "ColumnSpec",
    "assign_columns",
    "feature_names",
    "label_name",
    "Table",
    "read_table",
    "write_csv",
    "apply_window",
    "window_feature_names",
]

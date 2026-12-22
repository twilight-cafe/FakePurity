"""End-to-end merge_aux through the real host."""

from __future__ import annotations

import pandas as pd

from conftest import SPLIT_BY_PART, upload_dataset


def test_merge_aux_left_join_adds_derived_columns(client):
    name = client.workspace("aux-left")
    upload_dataset(client, name)
    aux = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=25, freq="D"),
            "sentiment": [float(index % 5) for index in range(25)],
        }
    )
    status, payload, _ = client.upload(
        name, aux.to_csv(index=False).encode("utf-8"), name="news.csv"
    )
    assert status == 201, payload
    data = client.ok(
        "preprocess",
        workspace=name,
        source="prices.csv",
        label="next_day_up",
        ids=["symbol"],
        steps=[
            {"type": "sort", "params": {"by": ["date", "symbol"]}},
            {
                "type": "merge_aux",
                "params": {
                    "source": "news.csv",
                    "on": "date",
                    "how": "left",
                    "features": [
                        {
                            "op": "moving_mean",
                            "column": "sentiment",
                            "window": 3,
                            "min_periods": 1,
                            "output": "sentiment_ma3",
                        }
                    ],
                    "columns": ["sentiment", "sentiment_ma3"],
                },
            },
            {"type": "split", "params": {"split": SPLIT_BY_PART}},
        ],
    )
    names = set(data["tables"]["train"]["names"])
    assert {"sentiment", "sentiment_ma3"} <= names
    assert data["tables"]["train"]["rows"] == 45


def test_merge_aux_asof_forward_fill_and_shift(client):
    name = client.workspace("aux-asof")
    upload_dataset(client, name)
    aux = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-03", "2024-01-09", "2024-01-15", "2024-01-21"]),
            "m1_yoy": [1.0, 2.0, 3.0, 4.0],
        }
    )
    status, payload, _ = client.upload(
        name, aux.to_csv(index=False).encode("utf-8"), name="macro.csv"
    )
    assert status == 201, payload
    data = client.ok(
        "preprocess",
        workspace=name,
        source="prices.csv",
        label="next_day_up",
        ids=["symbol"],
        steps=[
            {"type": "sort", "params": {"by": ["date", "symbol"]}},
            {
                "type": "merge_aux",
                "params": {
                    "source": "macro.csv",
                    "on": "date",
                    "how": "asof",
                    "direction": "backward",
                    "fill": "ffill",
                    "shift": 1,
                    "features": [
                        {
                            "op": "rolling_z",
                            "column": "m1_yoy",
                            "window": 3,
                            "min_periods": 2,
                            "output": "m1_yoy_z3",
                        }
                    ],
                    "columns": ["m1_yoy_z3"],
                },
            },
            {"type": "split", "params": {"split": SPLIT_BY_PART}},
        ],
    )
    assert "m1_yoy_z3" in data["tables"]["train"]["names"]
    assert data["tables"]["train"]["rows"] == 45

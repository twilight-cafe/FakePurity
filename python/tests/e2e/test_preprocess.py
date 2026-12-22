"""End-to-end tests for the single-stage preprocessing flow chain."""

from __future__ import annotations

from conftest import SPLIT_BY_PART, prepare_workspace, upload_dataset


def _workspace(client, name="demo"):
    client.workspace(name)
    upload_dataset(client, name)
    return name


def _split(spec=SPLIT_BY_PART, **params):
    return {"type": "split", "params": {"split": spec, **params}}


def _run(client, name="demo", *, source="prices.csv", label="next_day_up", steps, **extra):
    return client.ok(
        "preprocess",
        workspace=name,
        source=source,
        label=label,
        steps=steps,
        **extra,
    )


def test_catalog_is_categorised_and_contains_the_special_flows(client):
    catalog = client.ok("preprocess", workspace="demo", action="catalog")
    names = {step["name"] for step in catalog["steps"]}
    assert {"group", "scale", "encode", "date_calendar", "date_fourier"} <= names
    assert {"window", "split"} <= names
    assert catalog["version"] == 3
    assert catalog["python"]["contract"]["entry"].startswith("run(")
    assert {"select", "scale", "encode", "date_calendar", "date_fourier"} <= set(
        catalog["python"]["steps"]
    )
    assert "lua" not in catalog
    categories = {category["key"] for category in catalog["categories"]}
    assert "split" in categories
    assert "finance" in categories
    finance = next(category for category in catalog["categories"] if category["key"] == "finance")
    assert {item["key"] for item in finance["subcategories"]} >= {
        "price_action",
        "trend",
        "volatility",
        "volume",
        "sentiment",
    }
    finance_steps = [step for step in catalog["steps"] if step.get("category") == "finance"]
    assert len(finance_steps) == 30
    assert all(step.get("subcategory") for step in finance_steps)
    split = next(step for step in catalog["steps"] if step["name"] == "split")
    assert split["special"] is True
    assert split["outputs"] == ["train", "verify", "test"]
    window = next(step for step in catalog["steps"] if step["name"] == "window")
    assert [param["name"] for param in window["params"]] == ["n"]
    calendar = next(step for step in catalog["steps"] if step["name"] == "date_calendar")
    parts = next(param for param in calendar["params"] if param["name"] == "parts")
    assert parts["type"] == "string-list"
    assert "is_weekend" in parts["choices"] and "is_quarter_end" in parts["choices"]
    rank = next(step for step in catalog["steps"] if step["name"] == "rolling_rank")
    assert [param["name"] for param in rank["params"]] == [
        "columns",
        "window",
        "min_periods",
        "include_current",
        "suffix",
    ]
    assert rank["fittable"] is False
    assert catalog["window"]["flow"]["name"] == "window"
    # Every recipe is executable on its own because it contains exactly one split flow.
    assert all(
        sum(step["type"] == "split" for step in recipe["steps"]) == 1
        for recipe in catalog["recipes"]
    )


def test_finance_features_survive_the_handoff(client):
    name = _workspace(client, "finance")
    data = _run(
        client,
        "finance",
        steps=[
            {"type": "filter", "params": {"expression": "symbol == 'AAA'"}},
            {"type": "sort", "params": {"by": ["date"]}},
            {"type": "finance_return", "params": {"column": "close", "output": "fin_return_1d"}},
            {
                "type": "finance_multi_return",
                "params": {"column": "close", "lags": [1, 3], "prefix": "fin_ret"},
            },
            {"type": "finance_ma_ratio", "params": {"column": "close", "window": 5}},
            {"type": "finance_body_ratio", "params": {"open": "open", "close": "close"}},
            {"type": "finance_volume_ratio", "params": {"column": "volume", "window": 5}},
            {
                "type": "finance_trade_size_zscore",
                "params": {"turnover": "close", "volume": "volume", "window": 5},
            },
            {
                "type": "finance_volatility",
                "params": {"column": "fin_return_1d", "window": 5},
            },
            {
                "type": "finance_volume_zscore",
                "params": {"column": "volume", "window": 5},
            },
            {
                "type": "finance_drawdown",
                "params": {"column": "close", "window": 5},
            },
            {"type": "finance_streak", "params": {"column": "close"}},
            {"type": "mark_ignored", "params": {"columns": ["date"]}},
            _split(),
        ],
        ids=["symbol"],
    )
    assert data["tables"]["train"]["rows"] == 15
    names = set(data["tables"]["train"]["names"])
    assert {
        "fin_return_1d",
        "fin_ret_1d",
        "fin_ret_3d",
        "ma_ratio",
        "body_ratio",
        "trade_size_z",
        "volume_ratio",
        "volatility",
        "volume_z",
        "drawdown",
        "streak",
    } <= names
    columns = {column["name"]: column for column in data["columns"]}
    assert columns["fin_return_1d"]["kind"] == "numeric"
    assert columns["volume_ratio"]["kind"] == "numeric"
    assert columns["date"]["role"] == "ignored"


def test_run_is_single_stage_and_writes_the_handoff(client):
    name = _workspace(client)
    data = _run(
        client,
        name,
        steps=[
            {"type": "sort", "params": {"by": ["date", "symbol"]}},
            _split(),
        ],
        ids=["symbol"],
    )
    assert data["stage"] == "preprocessed"
    assert data["plan"] is False
    assert data["tables"]["train"]["rows"] == 45
    assert data["tables"]["verify"]["rows"] == 15
    assert data["tables"]["test"]["rows"] == 15
    assert "part" not in data["tables"]["train"]["names"]
    assert data["split"]["by"] == "column"
    assert data["handoff"]["tables"] == ["train", "verify", "test"]
    assert data["handoff"]["sha256"]
    # Only the hand-off remains; the old two-stage split artefacts are gone.
    status, payload, _ = client.get(f"/v1/workspaces/{name}/inventory")
    assert payload["data"]["directories"]["preprocessed"]["file_count"] == 1
    status, payload, _ = client.get(f"/v1/workspaces/{name}")
    assert payload["data"]["stage"]["name"] == "preprocessed"
    roles = {column["role"] for column in data["columns"]}
    assert {"feature", "label", "id"} <= roles


def test_the_two_stage_actions_are_gone(client):
    name = _workspace(client)
    for action in ("split", "transform"):
        status, payload = client.command(
            "preprocess",
            workspace=name,
            action=action,
            source="prices.csv",
            steps=[{"type": "sort", "params": {"by": ["date"]}}, _split()],
        )
        assert status == 400
        assert payload["error"]["code"] == "kInvalidArgument"


def test_plan_does_not_write_anything(client):
    name = _workspace(client)
    data = _run(
        client,
        name,
        steps=[{"type": "scale", "params": {"columns": ["close"]}}, _split()],
        action="plan",
    )
    assert data["plan"] is True
    assert data["handoff"] == {}
    status, payload, _ = client.get(f"/v1/workspaces/{name}/inventory")
    assert payload["data"]["directories"]["preprocessed"]["file_count"] == 0
    status, payload, _ = client.get(f"/v1/workspaces/{name}/jobs")
    assert payload["data"]["count"] == 0


def test_reprocessing_starts_from_the_uploaded_file_and_overwrites(client):
    name = _workspace(client)
    steps = [{"type": "sort", "params": {"by": ["date", "symbol"]}}, _split()]
    first = _run(client, name, steps=steps)
    assert first["tables"]["train"]["rows"] == 45

    # Replace the raw upload with ten rows.  A second run that reuses the old
    # hand-off would still report the old counts and fail here.
    replacement = (
        "date,symbol,open,close,volume,next_day_up,part\n"
        + "\n".join(
            f"2024-04-{index + 1:02d},AAA,1,2,3,up,{part}"
            for index, part in enumerate(
                ["train"] * 6 + ["verify"] * 2 + ["test"] * 2
            )
        )
        + "\n"
    )
    status, payload, _ = client.upload(
        name, replacement.encode("utf-8"), name="prices.csv", overwrite=True
    )
    assert status == 201, payload
    second = _run(client, name, steps=steps)
    assert sum(second["tables"][split]["rows"] for split in second["tables"]) == 10
    assert second["handoff"]["sha256"] != first["handoff"]["sha256"]
    status, payload, _ = client.get(f"/v1/workspaces/{name}/inventory")
    assert payload["data"]["directories"]["preprocessed"]["file_count"] == 1


def test_split_flow_can_output_two_tables(client):
    name = _workspace(client)
    data = _run(
        client,
        name,
        steps=[
            {"type": "sort", "params": {"by": ["date", "symbol"]}},
            _split({"by": "random", "train": 0.7, "verify": 0.3}),
        ],
    )
    assert set(data["tables"]) == {"train", "verify"}
    assert set(data["handoff"]["tables"]) == {"train", "verify"}
    assert data["split"]["names"] == ["train", "verify"]

    # Training only needs train and verify; the test metrics simply do not exist.
    trained = client.ok(
        "train", workspace=name, library="sklearn", algorithm="logistic_regression"
    )
    assert "test" not in trained["models"][0]["metrics"]
    # The hand-off view defaults to verify when no test table was written.
    status, payload, _ = client.get(f"/v1/workspaces/{name}/handoff")
    assert status == 200
    assert payload["data"]["table"] == "verify"


def test_split_flow_test_switch_overrides_the_document(client):
    name = _workspace(client)
    data = _run(
        client,
        name,
        steps=[
            _split(
                {"by": "random", "train": 0.6, "verify": 0.2, "test": 0.2},
                test=False,
            )
        ],
    )
    assert set(data["tables"]) == {"train", "verify"}


def test_window_flow_combines_n_rows_with_underscore_indices(client):
    name = _workspace(client)
    data = _run(
        client,
        name,
        steps=[
            {"type": "sort", "params": {"by": ["date", "symbol"]}},
            {"type": "window", "params": {"n": 3}},
            _split(),
        ],
        ids=["symbol"],
    )
    train = data["tables"]["train"]
    assert train["rows"] == 43
    assert data["tables"]["verify"]["rows"] == 15
    assert data["tables"]["test"]["rows"] == 15
    names = set(train["names"])
    assert {"close_0", "close_1", "close_2", "date_2", "symbol_2"} <= names
    assert "next_day_up" in names
    assert not any(name.startswith("close_w") for name in names)
    named = {column["name"]: column for column in data["columns"]}
    assert named["close_0"]["base_name"] == "close"
    assert named["close_2"]["window_position"] == 2
    assert named["next_day_up"]["role"] == "label"
    assert any(step["name"] == "window" for step in data["steps"])

    trained = client.ok(
        "train", workspace=name, library="sklearn", algorithm="logistic_regression"
    )
    assert trained["models"][0]["features"] > 0


def test_window_flow_must_precede_the_split_flow(client):
    name = _workspace(client)
    status, payload = client.command(
        "preprocess",
        workspace=name,
        source="prices.csv",
        label="next_day_up",
        steps=[
            _split(),
            {"type": "window", "params": {"n": 2}},
        ],
    )
    assert status == 400
    assert "before the split" in payload["error"]["message"]

    status, payload = client.command(
        "preprocess",
        workspace=name,
        source="prices.csv",
        label="next_day_up",
        steps=[{"type": "sort", "params": {"by": ["date"]}}],
    )
    assert status == 400
    assert "split flow" in payload["error"]["message"]

    status, payload = client.command(
        "preprocess",
        workspace=name,
        source="prices.csv",
        label="next_day_up",
        steps=[_split(), _split()],
    )
    assert status == 400
    assert "exactly one split" in payload["error"]["message"]


def test_window_flow_requires_the_pipeline_label(client):
    name = _workspace(client)
    status, payload = client.command(
        "preprocess",
        workspace=name,
        source="prices.csv",
        steps=[
            {"type": "sort", "params": {"by": ["date", "symbol"]}},
            {"type": "window", "params": {"n": 2}},
            _split(),
        ],
    )
    assert status == 400
    assert "pipeline label" in payload["error"]["message"]

    # Without a label and without a window flow the chain is still executable;
    # training is what later requires a label column.
    plain = client.ok(
        "preprocess",
        workspace=name,
        source="prices.csv",
        steps=[{"type": "sort", "params": {"by": ["date", "symbol"]}}, _split()],
    )
    assert plain["tables"]["train"]["rows"] > 0


def test_window_flow_accepts_the_documented_aliases(client):
    name = _workspace(client)
    data = _run(
        client,
        name,
        steps=[
            {"type": "sort", "params": {"by": ["date", "symbol"]}},
            {"type": "window", "params": {"window": 2}},
            _split(),
        ],
    )
    assert data["tables"]["train"]["rows"] > 0
    assert "close_1" in data["tables"]["train"]["names"]


def test_pandas_steps_run_and_the_catalog_reads_the_result_columns(client):
    name = _workspace(client)
    first = client.ok("preprocess", workspace=name, action="catalog")
    assert "columns" not in first
    ghost = client.ok("preprocess", workspace="ghost", action="catalog")
    assert "columns" not in ghost

    data = _run(
        client,
        name,
        steps=[
            {"type": "pandas", "op": "to_datetime", "params": {"columns": ["date"]}},
            {
                "type": "pandas",
                "op": "dt_parts",
                "params": {"columns": ["date"], "parts": ["month", "dayofweek"]},
            },
            {"type": "pandas", "op": "query", "params": {"expression": "close > 0"}},
            {
                "type": "pandas",
                "op": "assign",
                "params": {"column": "range", "expression": "close - open"},
            },
            _split(),
        ],
    )
    names = set(data["tables"]["train"]["names"])
    assert {"date_month", "date_dayofweek", "range"} <= names
    assert [step["type"] for step in data["steps"]] == ["pandas"] * 4 + ["split"]
    kinds = {column["name"]: column["kind"] for column in data["columns"]}
    assert kinds["date_month"] == "numeric"
    assert kinds["range"] == "numeric"
    assert data["steps"][2]["rows_produced"] <= data["steps"][2]["rows_before"]

    catalog = client.ok("preprocess", workspace=name, action="catalog")
    assert {"date_month", "date_dayofweek", "range"} <= {
        column["name"] for column in catalog["columns"]
    }
    pipeline = catalog["pipeline"]
    assert pipeline["version"] == "fakedream-preprocessor/2"
    assert pipeline["label"] == "next_day_up"
    assert pipeline["on_unknown"] == "error"
    assert pipeline["steps"]


def test_schema_and_split_strategies_carry_the_unknown_policy(client):
    name = _workspace(client)
    base = {
        "workspace": name,
        "source": "prices.csv",
        "label": "next_day_up",
    }
    status, payload = client.command(
        "preprocess", **base, steps=[_split()], schema={"required": ["absent"]}
    )
    assert status == 400 and "required column" in payload["error"]["message"]
    status, payload = client.command(
        "preprocess", **base, steps=[_split()], schema={"kinds": {"close": "text"}}
    )
    assert status == 400 and "kind mismatch" in payload["error"]["message"]
    status, payload = client.command(
        "preprocess",
        **base,
        steps=[_split()],
        schema={"required": ["close"], "allow_extra": False},
    )
    assert status == 400 and "does not allow" in payload["error"]["message"]

    empty = client.ok(
        "preprocess",
        **base,
        steps=[_split()],
        schema={"required": [], "kinds": {}, "allow_extra": False},
    )
    assert empty["tables"]["train"]["rows"] > 0

    stratified = client.ok(
        "preprocess",
        **base,
        steps=[
            _split(
                {
                    "by": "stratified",
                    "column": "next_day_up",
                    "train": 0.6,
                    "verify": 0.2,
                    "test": 0.2,
                    "seed": 5,
                }
            )
        ],
        schema={"required": ["close"], "kinds": {"close": "numeric"}},
        on_unknown="ignore",
        unknown_value=0,
    )
    assert stratified["split"]["by"] == "stratified"
    assert set(stratified["split"]["strata"]) == {"up", "down"}
    assert all(stratified["split"]["counts"][split] > 0 for split in ("train", "verify", "test"))

    by_time = client.ok(
        "preprocess",
        **base,
        steps=[
            _split(
                {"by": "time", "column": "date", "train": 45, "verify": 15, "test": 15}
            )
        ],
    )
    assert by_time["split"]["by"] == "time"
    assert by_time["split"]["first"] < by_time["split"]["last"]

    by_group = client.ok(
        "preprocess",
        **base,
        steps=[
            _split(
                {"by": "group", "column": "symbol", "train": 1, "verify": 1, "test": 1}
            )
        ],
    )
    assert by_group["split"]["by"] == "group"
    assert all(by_group["split"]["groups"][split] > 0 for split in ("train", "verify", "test"))


def test_extended_steps_run_through_the_worker_and_train(client):
    name = "advanced_steps"
    client.workspace(name)
    upload_dataset(client, name)
    data = _run(
        client,
        name,
        on_unknown="ignore",
        schema={"required": ["close", "volume"], "kinds": {"close": "numeric"}},
        steps=[
            {"type": "missing_indicator", "params": {}},
            {"type": "bin_numeric", "params": {"columns": ["close"], "bins": 4}},
            {
                "type": "interaction",
                "params": {"columns": ["open", "volume"], "degree": 2, "include_squares": False},
            },
            {"type": "text_encode", "params": {"columns": ["symbol"], "method": "count", "max_features": 4}},
            {"type": "select_variance", "params": {}},
            {"type": "select_correlation", "params": {}},
            {"type": "select_model", "params": {"top_k": 6}},
            {"type": "sample_weight", "params": {"method": "balanced"}},
            _split(),
        ],
    )
    names = set(data["tables"]["train"]["names"])
    assert "open_x_volume" in data["steps"][2]["outputs"]
    assert any(name.startswith("symbol_count_") for name in data["steps"][3]["outputs"])
    assert "sample_weight" in names
    assert [step["type"] for step in data["steps"]] == ["builtin"] * 8 + ["split"]
    weights = {column["name"]: column for column in data["columns"]}
    assert weights["sample_weight"]["role"] == "ignored"
    trained = client.ok(
        "train", workspace=name, library="sklearn", algorithm="logistic_regression"
    )
    assert trained["models"][0]["features"] > 0


def test_inference_enforces_the_split_schema(client):
    name = "schema_infer"
    client.workspace(name)
    upload_dataset(client, name)
    _run(
        client,
        name,
        schema={"required": ["close", "volume"], "kinds": {"close": "numeric"}},
        steps=[{"type": "sort", "params": {"by": ["date", "symbol"]}}, _split()],
    )
    trained = client.ok(
        "train", workspace=name, library="sklearn", algorithm="logistic_regression"
    )
    client.ok("commit", workspace=name, mode="hashes", model_hashes=[trained["models"][0]["hash"]])
    status, uploaded, _ = client.upload(
        name,
        b"date,symbol,open,close\n2024-03-01,AAA,1,2\n",
        target="infer/data",
        name="missing_volume.csv",
    )
    assert status == 201, uploaded
    status, payload = client.command(
        "infer", workspace=name, input_file=uploaded["data"]["path"]
    )
    assert status == 400
    assert "required column" in payload["error"]["message"]
    status, valid, _ = client.upload(
        name,
        b"date,symbol,open,close,volume\n2024-03-01,AAA,1,2,3\n",
        target="infer/data",
        name="good.csv",
    )
    assert status == 201, valid
    assert client.ok("infer", workspace=name, input_file=valid["data"]["path"])["row_count"] == 1


def test_random_split_is_reproducible_with_the_same_seed(client):
    name = _workspace(client)

    def run(seed: int) -> dict:
        return _run(
            client,
            name,
            steps=[
                {"type": "sort", "params": {"by": ["date", "symbol"]}},
                _split(
                    {"by": "random", "train": 0.6, "verify": 0.2, "test": 0.2, "seed": seed}
                ),
            ],
        )

    first = run(7)
    second = run(7)
    third = run(11)
    assert first["split"]["counts"] == second["split"]["counts"]
    assert first["columns"] == second["columns"]
    assert third["split"]["counts"] != first["split"]["counts"] or third["columns"] == first["columns"]
    assert sum(first["split"]["counts"].values()) == 75


def test_builtin_steps_chain(client):
    name = _workspace(client)
    data = _run(
        client,
        name,
        steps=[
            {"type": "filter", "params": {"expression": "close > 0"}},
            {"type": "dedupe", "params": {"subset": ["date", "symbol"], "keep": "last"}},
            {"type": "fill_missing", "params": {"columns": ["volume"], "method": "median"}},
            {"type": "clip_outliers", "params": {"columns": ["close"], "factor": 3}},
            {"type": "scale", "params": {"columns": ["close", "volume"], "method": "standard"}},
            {"type": "encode", "params": {"columns": ["symbol"], "method": "onehot"}},
            {
                "type": "select",
                "params": {
                    "columns": [
                        "date",
                        "close",
                        "volume",
                        "symbol_AAA",
                        "symbol_BBB",
                        "symbol_CCC",
                        "next_day_up",
                    ]
                },
            },
            _split({"by": "random", "train": 0.8, "verify": 0.2}),
        ],
    )
    names = data["tables"]["train"]["names"]
    assert "symbol_AAA" in names and "symbol" not in names
    assert data["steps"][0]["rows_produced"] > 0
    assert data["steps"][5]["outputs"]


def test_rolling_rank_runs_before_the_split(client):
    name = _workspace(client)
    data = _run(
        client,
        name,
        steps=[
            {"type": "sort", "params": {"by": ["date", "symbol"]}},
            {
                "type": "fill_missing",
                "params": {"columns": ["volume"], "method": "median"},
            },
            {
                "type": "rolling_rank",
                "params": {
                    "columns": ["close", "volume"],
                    "window": 3,
                    "min_periods": 2,
                    "suffix": "_rank3",
                },
            },
            _split(),
        ],
        ids=["symbol"],
    )
    assert data["tables"]["train"]["rows"] == 45
    assert data["tables"]["verify"]["rows"] == 15
    assert data["tables"]["test"]["rows"] == 15
    names = set(data["tables"]["train"]["names"])
    assert {"close_rank3", "volume_rank3"} <= names
    steps = data["steps"]
    assert steps[1]["name"] == "fill_missing"
    assert steps[2]["outputs"] == ["close_rank3", "volume_rank3"]
    assert steps[2]["name"] == "rolling_rank"

    status, payload = client.command(
        "preprocess",
        workspace=name,
        source="prices.csv",
        label="next_day_up",
        steps=[
            _split(),
            {"type": "rolling_rank", "params": {"columns": ["close"], "window": 2}},
        ],
    )
    assert status == 400
    assert "before the split" in payload["error"]["message"]


def test_date_feature_steps(client):
    name = _workspace(client)
    data = _run(
        client,
        name,
        steps=[
            {"type": "sort", "params": {"by": ["date", "symbol"]}},
            {"type": "date_calendar", "params": {"parts": ["year", "month", "dayofweek"]}},
            {"type": "date_cyclic", "params": {"periods": ["weekday", "month"]}},
            {"type": "date_fourier", "params": {"period": 30, "order": 2}},
            {"type": "date_diff", "params": {}},
            {"type": "date_holiday", "params": {}},
            {"type": "date_lag", "params": {"columns": ["close"], "lags": [1, 2]}},
            {
                "type": "date_rolling",
                "params": {"columns": ["close"], "windows": [3], "functions": ["mean", "std"]},
            },
            _split(),
        ],
    )
    names = set(data["tables"]["train"]["names"])
    assert {"date_year", "date_month", "date_dayofweek"} <= names
    assert {"date_weekday_sin", "date_weekday_cos"} <= names
    assert "date_fourier2_cos" in names
    assert "close_lag1" in names and "close_roll3_mean" in names
    assert "date_is_holiday" in names and "date_ordinal" in names


def test_calendar_parts_reject_unknown_values(client):
    name = _workspace(client)
    status, payload = client.command(
        "preprocess",
        workspace=name,
        source="prices.csv",
        label="next_day_up",
        steps=[
            {"type": "date_calendar", "params": {"parts": ["nope"]}},
            _split(),
        ],
    )
    assert status == 400
    assert "parts" in payload["error"]["message"]


def test_calendar_parts_accept_the_weekday_alias(client):
    name = _workspace(client)
    data = _run(
        client,
        name,
        steps=[
            {"type": "date_calendar", "params": {"parts": ["weekday"]}},
            _split(),
        ],
    )
    assert "date_dayofweek" in data["tables"]["train"]["names"]


def test_python_step_with_a_stored_script(client):
    name = _workspace(client)
    source = (
        "def run(ctx, df):\n"
        "    ctx.state['mean_close'] = float(df['close'].mean())\n"
        "    ctx.log(f'rows={len(df)}')\n"
        "    return df[['close']]\n"
    )
    status, payload, _ = client.upload(name, source.encode(), target="meta/scripts", name="centered.py")
    assert status == 201, payload
    data = _run(
        client,
        name,
        steps=[
            {"type": "python", "name": "centered.py"},
            _split({"by": "random", "train": 0.8, "verify": 0.2}),
        ],
    )
    assert data["tables"]["train"]["names"] == ["close"]
    assert data["scripts"][0]["script_hash"]
    assert data["scripts"][0]["type"] == "python"
    status, payload, _ = client.get("/v1/workspaces/demo/scripts")
    assert payload["data"]["scripts"][0]["name"] == "centered.py"
    status, payload, _ = client.get("/v1/workspaces/demo/jobs")
    log_path = payload["data"]["jobs"][0]["log_path"]
    assert log_path.startswith("log/")
    status, payload, _ = client.get("/v1/workspaces/demo/inventory")
    assert payload["data"]["total_files"] > 0


def test_python_inline_and_rejections(client):
    name = _workspace(client)
    inline = (
        "def run(ctx, df):\n"
        "    ctx.log(f'split={ctx.split}')\n"
        "    return df[['close']]\n"
    )
    data = _run(
        client,
        name,
        steps=[
            {"type": "python", "source": inline, "entry": "run"},
            _split({"by": "random", "train": 0.8, "verify": 0.2}),
        ],
    )
    assert any(column["name"] == "close" for column in data["columns"])

    importer = "import socket\ndef run(ctx, df):\n    return df\n"
    status, payload = client.command(
        "preprocess",
        workspace=name,
        source="prices.csv",
        label="next_day_up",
        steps=[{"type": "python", "source": importer}, _split()],
    )
    assert status == 400
    assert payload["error"]["code"] == "kScriptRejected"
    assert "imports are not allowed" in payload["error"]["detail"]

    escape = (
        "def run(ctx, df):" + chr(92) + "n"
        "    open('C:/Windows/win.ini')" + chr(92) + "n"
        "    return df" + chr(92) + "n"
    )
    status, payload = client.command(
        "preprocess",
        workspace=name,
        source="prices.csv",
        label="next_day_up",
        steps=[{"type": "python", "source": escape}, _split()],
    )
    assert status == 400
    assert payload["error"]["code"] == "kScriptRejected"

    broken = "def run(ctx, df)\n    return df\n"
    status, payload = client.command(
        "preprocess",
        workspace=name,
        source="prices.csv",
        label="next_day_up",
        steps=[{"type": "python", "source": broken}, _split()],
    )
    assert status == 400
    assert payload["error"]["code"] == "kScriptRejected"


def test_window_with_training_and_inference(client):
    data = prepare_workspace(client, window=3)
    train = data["tables"]["train"]
    assert train["rows"] == 43
    assert data["tables"]["verify"]["rows"] == 15
    assert data["tables"]["test"]["rows"] == 15
    named = {column["name"]: column for column in data["columns"]}
    assert named["close_0"]["base_name"] == "close"
    assert named["close_2"]["window_position"] == 2
    assert named["next_day_up"]["role"] == "label"

    trained = client.ok(
        "train", workspace="demo", library="sklearn", algorithm="logistic_regression"
    )
    digest = trained["models"][0]["hash"]
    client.ok("commit", workspace="demo", mode="hashes", model_hashes=[digest])
    inferred = client.ok("infer", workspace="demo", table="test")
    assert inferred["row_count"] == 15


def test_preprocess_error_paths(client):
    name = _workspace(client)
    base = {
        "workspace": name,
        "source": "prices.csv",
        "label": "next_day_up",
    }
    status, payload = client.command("preprocess", **base, steps=[])
    assert status == 400 and payload["error"]["code"] == "kInvalidArgument"

    status, payload = client.command(
        "preprocess", **base, steps=[{"type": "nope", "params": {}}, _split()]
    )
    assert status == 400 and "nope" in payload["error"]["message"]

    status, payload = client.command(
        "preprocess",
        **base,
        steps=[{"type": "scale", "params": {"columns": ["close"], "bogus": 1}}, _split()],
    )
    assert status == 400 and "bogus" in payload["error"]["message"]

    status, payload = client.command(
        "preprocess",
        workspace=name,
        source="prices.csv",
        label="missing",
        steps=[{"type": "sort", "params": {"by": ["date", "symbol"]}}, _split()],
    )
    assert status == 400 and "missing" in payload["error"]["message"]

    status, payload = client.command(
        "preprocess",
        workspace=name,
        source="absent.csv",
        label="next_day_up",
        steps=[_split()],
    )
    assert status == 404

    status, payload = client.command(
        "preprocess",
        **base,
        steps=[{"type": "sort", "params": {"by": ["date", "symbol"]}}, _split({"by": "random", "train": 1, "verify": 0})],
    )
    assert status == 422 and payload["error"]["code"] == "kPreprocessFailed"

    # numpy's RandomState only accepts 0 .. 2**32-1; a larger pipeline seed used
    # to crash inside the worker (balance) and be reported as an internal error.
    status, payload = client.command("preprocess", **base, seed=2**32, steps=[_split()])
    assert status == 400 and "4294967295" in payload["error"]["message"]

    # The unknown code is written into float feature matrices, so an integer that
    # cannot survive the conversion is rejected before the hand-off is written.
    status, payload = client.command(
        "preprocess", **base, unknown_value=10**400, steps=[_split()]
    )
    assert status == 400 and "64-bit" in payload["error"]["message"]

    status, payload = client.command(
        "preprocess",
        **base,
        steps=[
            {
                "type": "pandas",
                "op": "slice_rows",
                "params": {"n": 5, "mode": "sample", "seed": 2**32},
            },
            _split(),
        ],
    )
    assert status == 400 and "4294967295" in payload["error"]["message"]

    status, payload = client.command("preprocess", workspace="ghost", source="prices.csv", steps=[_split()])
    assert status == 404

"""End-to-end tests for the job view and the stop route."""

from __future__ import annotations

from fakedream.times import now_iso


def test_cancel_job_route(client, service):
    _client, setup, _config, _layout = service
    client.workspace("demo")

    # A workspace that has never run a job has no database at all.
    status, payload, _ = client.post("/v1/workspaces/demo/jobs/missing/cancel")
    assert status == 404

    status, payload, _ = client.post("/v1/workspaces/ghost/jobs/missing/cancel")
    assert status == 404

    workspace_service = setup["service"]
    paths = workspace_service.existing("demo")
    database = workspace_service.database(paths)
    database.ensure_schema()
    database.insert_job(
        "running", "train", "run", now_iso(), {"a": 1}, "log/running.ndjson"
    )

    # A row left behind by an earlier process cannot be stopped from this one.
    status, payload, _ = client.post("/v1/workspaces/demo/jobs/running/cancel")
    assert status == 409
    assert "earlier process" in payload["error"]["detail"]

    workspace_service.jobs.register("demo", "running")
    status, payload, _ = client.post("/v1/workspaces/demo/jobs/running/cancel")
    assert status == 200
    data = payload["data"]
    assert data["stop_requested"] is True
    assert data["job"]["job_id"] == "running"
    assert data["job"]["status"] == "running"
    assert data["job"]["stop_requested"] is True
    assert data["job"]["params"] == {"a": 1}
    assert data["text"] == "stop requested for running"
    assert workspace_service.jobs.requested("demo", "running") is True

    status, payload, _ = client.get("/v1/workspaces/demo/jobs")
    row = next(item for item in payload["data"]["jobs"] if item["job_id"] == "running")
    assert row["stop_requested"] is True

    # Once the job is terminal, the route refuses to stop it again.
    database.cancel_job("running", now_iso())
    workspace_service.jobs.release("demo", "running")
    status, payload, _ = client.post("/v1/workspaces/demo/jobs/running/cancel")
    assert status == 409
    assert "already cancelled" in payload["error"]["message"]

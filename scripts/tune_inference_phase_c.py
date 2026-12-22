"""Tune inference on the phase-C final workspace without retraining."""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from autotune_defaults import Api  # noqa: E402

WORKSPACE = "autotune-c-final"


def metrics(api: Api, workspace: str, result_hash: str) -> dict:
    status, payload = api.call(f"/v1/workspaces/{workspace}/inferences/{result_hash}")
    if status != 200 or not payload.get("ok"):
        raise RuntimeError(payload)
    summary = payload["data"].get("summary") or {}
    return summary.get("metrics") or {}


def run(api: Api, hashes: list[str], strategy: str, weights, teacher: bool) -> dict:
    args = {
        "workspace": WORKSPACE,
        "table": "verify",
        "model_hashes": hashes,
        "voting_strategy": strategy,
        "teacher_forcing": teacher,
    }
    if weights is not None:
        args["weights"] = weights
    status, payload = api.command("infer", args)
    if status != 200 or not payload.get("ok"):
        raise RuntimeError(payload)
    data = payload["data"]
    metric = metrics(api, WORKSPACE, data["result_hash"])
    return {
        "strategy": strategy,
        "weights": weights,
        "teacher_forcing": teacher,
        "model_hashes": hashes,
        "accuracy": float(metric.get("accuracy") or 0),
        "balanced_accuracy": float(metric.get("balanced_accuracy") or 0),
        "f1_macro": float(metric.get("f1_macro") or 0),
        "result_hash": data["result_hash"],
    }


def main() -> int:
    api = Api("http://127.0.0.1:8899")
    status, payload = api.call(f"/v1/workspaces/{WORKSPACE}/models?committed=1")
    if status != 200 or not payload.get("ok"):
        raise SystemExit(payload)
    models = payload["data"]["models"]
    hashes = [model["hash"] for model in models]
    if not hashes:
        raise SystemExit("no committed models")
    print("committed", len(hashes))
    candidates = []
    for model in models:
        candidates.append(run(api, [model["hash"]], "single", None, True))
    candidates.append(run(api, hashes, "majority", None, True))
    equal = [1.0] * len(hashes)
    weights = [max(0.1, float((model.get("metrics") or {}).get("verify", {}).get("balanced_accuracy") or 0.1)) for model in models]
    candidates.append(run(api, hashes, "weighted_average", equal, True))
    candidates.append(run(api, hashes, "weighted_average", weights, True))
    candidates.append(run(api, hashes, "majority", None, False))
    candidates.append(run(api, hashes, "weighted_average", weights, False))
    candidates.sort(key=lambda item: item["balanced_accuracy"], reverse=True)
    best = candidates[0]
    # Test only the verification-selected candidate.
    args = {
        "workspace": WORKSPACE,
        "table": "test",
        "model_hashes": best["model_hashes"],
        "voting_strategy": best["strategy"],
        "teacher_forcing": best["teacher_forcing"],
    }
    if best["weights"] is not None:
        args["weights"] = best["weights"]
    status, payload = api.command("infer", args)
    if status != 200 or not payload.get("ok"):
        raise RuntimeError(payload)
    test_data = payload["data"]
    test_metric = metrics(api, WORKSPACE, test_data["result_hash"])
    output = {
        "workspace": WORKSPACE,
        "models": [
            {
                "hash": model["hash"],
                "library": model["library"],
                "algorithm": model["algorithm"],
                "params": model["params"],
                "verify": (model.get("metrics") or {}).get("verify", {}),
                "test": (model.get("metrics") or {}).get("test", {}),
            }
            for model in models
        ],
        "candidates": candidates,
        "chosen": best,
        "test": {
            **best,
            "accuracy": float(test_metric.get("accuracy") or 0),
            "balanced_accuracy": float(test_metric.get("balanced_accuracy") or 0),
            "f1_macro": float(test_metric.get("f1_macro") or 0),
            "result_hash": test_data["result_hash"],
        },
    }
    target = Path(r"C:\Users\28373\Desktop\FakePurity\autotune-phase-c-inference.json")
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

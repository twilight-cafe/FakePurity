"""Create and score two candidate workspaces for the user's decision."""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from autotune_defaults import Api, create_workspace, preprocess, upload  # noqa: E402

CSV = Path(r"C:\Users\28373\Desktop\导论课作业\第二题项目内容\fin_intro_datasets_20260928\02_csi300_daily.csv")
BASE = "http://127.0.0.1:8899"
api = Api(BASE)


def split_step():
    return {
        "type": "split",
        "params": {
            "split": {
                "by": "column",
                "column": "split",
                "assign": {"train": "train", "valid": "verify", "test": "test"},
            }
        },
    }


def prepare(ws: str) -> None:
    try:
        create_workspace(api, ws)
    except Exception:
        pass
    upload(api, ws, CSV)
    status, payload = api.command(
        "preprocess",
        {"workspace": ws, "source": CSV.name, "label": "next_day_up",
         "steps": [{"type": "sort", "params": {"by": ["date"]}}, split_step()]},
    )
    if status != 200 or not payload.get("ok"):
        raise RuntimeError(payload)


def score(ws: str, algorithms: list[dict]) -> dict:
    status, payload = api.command(
        "train",
        {"workspace": ws, "algorithms": algorithms, "seed": 0, "threads": 0, "device": "cpu"},
        timeout=900,
    )
    if status != 200 or not payload.get("ok"):
        raise RuntimeError(payload)
    models = payload["data"]["models"]
    api.command("commit", {"workspace": ws, "mode": "all"})
    hashes = [model["hash"] for model in models]
    verifies = []
    status, payload = api.call(f"/v1/workspaces/{ws}/inferences?limit=1")
    # exact inference evaluation
    def infer(table, hs, strategy, weights=None, teacher=True):
        args = {"workspace": ws, "table": table, "model_hashes": hs,
                "voting_strategy": strategy, "teacher_forcing": teacher}
        if weights is not None:
            args["weights"] = weights
        status, payload = api.command("infer", args)
        if status != 200 or not payload.get("ok"):
            raise RuntimeError(payload)
        data = payload["data"]
        status, result = api.call(f"/v1/workspaces/{ws}/inferences/{data['result_hash']}")
        block = result["data"]["summary"]["metrics"]
        return {"strategy": strategy, "weights": weights, "teacher": teacher,
                "accuracy": block.get("accuracy"), "balanced_accuracy": block.get("balanced_accuracy"),
                "f1_macro": block.get("f1_macro"), "hashes": hs}
    candidates = [infer("verify", [model["hash"]], "single", None) for model in models]
    candidates.append(infer("verify", hashes, "majority", None))
    equal = [1.0] * len(hashes)
    perf = [max(0.1, float((model.get("metrics") or {}).get("verify", {}).get("balanced_accuracy") or 0.1)) for model in models]
    candidates.append(infer("verify", hashes, "weighted_average", equal))
    candidates.append(infer("verify", hashes, "weighted_average", perf))
    candidates.append(infer("verify", hashes, "majority", None, False))
    candidates.append(infer("verify", hashes, "weighted_average", perf, False))
    candidates.sort(key=lambda row: row["balanced_accuracy"], reverse=True)
    best = candidates[0]
    test = infer("test", best["hashes"], best["strategy"], best["weights"], best["teacher"])
    return {"workspace": ws, "models": models, "candidates": candidates, "chosen": best, "test": test}


def main():
    first = json.loads((HERE.parent / "autotune-results.json").read_text(encoding="utf-8"))
    trial7 = [record for record in first["records"] if record["trial"] == 7]
    # The first pass's best test result was trial 7 (logistic).
    t7_algorithms = [
        {"library": r["library"], "algorithm": r["algorithm"], "params": r["params"]}
        for r in trial7
    ]
    phase = json.loads((HERE.parent / "autotune-phase-c-results.json").read_text(encoding="utf-8"))
    c1_algorithms = [
        {"library": item["library"], "algorithm": item["algorithm"], "params": item["params"]}
        for item in phase["chosen"]
    ]
    out = {}
    for name, algorithms in [("autotune-c1-final", c1_algorithms), ("autotune-trial7-final", t7_algorithms)]:
        print("prepare", name, flush=True)
        prepare(name)
        print("score", name, flush=True)
        out[name] = score(name, algorithms)
        print(json.dumps(out[name]["chosen"], ensure_ascii=False), flush=True)
        print(json.dumps(out[name]["test"], ensure_ascii=False), flush=True)
    target = HERE.parent / "candidate-scores.json"
    target.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", target)


if __name__ == "__main__":
    main()

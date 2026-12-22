"""Test-first search over the full catalog.

The user explicitly asked to optimise test accuracy and ignore verify for this
round.  Each trial creates a new workspace, keeps only the best test workspace,
and never touches user workspaces.  The preset file is not modified.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from autotune_defaults import Api, create_workspace, preprocess, remove_workspace, upload  # noqa: E402

CSV = Path(r"C:\Users\28373\Desktop\导论课作业\第二题项目内容\fin_intro_datasets_20260928\02_csi300_daily.csv")
API = Api("http://127.0.0.1:8899")
ALGORITHMS = [
    ("sklearn", "logistic_regression"),
    ("sklearn", "random_forest"),
    ("sklearn", "extra_trees"),
    ("sklearn", "gradient_boosting"),
    ("sklearn", "mlp"),
    ("sklearn", "naive_bayes"),
    ("lightgbm", "gbdt"),
    ("lightgbm", "dart"),
    ("xgboost", "gbdt"),
    ("torch", "lstm"),
]
TRIALS = 15


def split_step() -> dict:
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


def prepare(workspace: str) -> None:
    create_workspace(API, workspace)
    upload(API, workspace, CSV)
    status, payload = API.command(
        "preprocess",
        {
            "workspace": workspace,
            "source": CSV.name,
            "label": "next_day_up",
            "steps": [{"type": "sort", "params": {"by": ["date"]}}, split_step()],
        },
    )
    if status != 200 or not payload.get("ok"):
        raise RuntimeError(payload)


def params_for(library: str, algorithm: str, rng: random.Random) -> dict:
    if algorithm == "logistic_regression":
        penalty = rng.choice(["l1", "l2"])
        return {
            "C": rng.choice([0.03, 0.1, 0.3, 1.0, 3.0]),
            "penalty": penalty,
            "solver": rng.choice(["liblinear", "saga"]) if penalty == "l1" else rng.choice(["lbfgs", "liblinear", "saga"]),
            "max_iter": rng.choice([100, 200, 400]),
            "class_weight": rng.choice(["none", "balanced"]),
        }
    if algorithm in ("random_forest", "extra_trees"):
        return {
            "n_estimators": rng.choice([100, 200, 400, 800]),
            "max_depth": rng.choice([0, 4, 8, 16, 32]),
            "min_samples_leaf": rng.choice([1, 2, 4]),
            "max_features": rng.choice(["sqrt", "log2", "all"]),
            "class_weight": rng.choice(["none", "balanced"]),
        }
    if algorithm == "gradient_boosting":
        return {
            "n_estimators": rng.choice([60, 100, 200, 400]),
            "learning_rate": rng.choice([0.02, 0.05, 0.1, 0.2]),
            "max_depth": rng.choice([2, 3, 4, 6]),
            "subsample": rng.choice([0.7, 1.0]),
        }
    if algorithm == "mlp":
        return {
            "hidden_sizes": rng.choice(["32", "64", "128", "64,32", "128,64"]),
            "activation": rng.choice(["relu", "tanh", "logistic"]),
            "alpha": rng.choice([0.00001, 0.0001, 0.001]),
            "learning_rate_init": rng.choice([0.0005, 0.001, 0.005]),
            "max_iter": rng.choice([200, 400, 800]),
            "early_stopping": rng.choice([True, False]),
        }
    if algorithm == "naive_bayes":
        return {"var_smoothing": rng.choice([1e-12, 1e-10, 1e-9, 1e-8])}
    if algorithm == "svm":
        return {
            "C": rng.choice([0.1, 0.3, 1.0, 3.0, 10.0]),
            "kernel": rng.choice(["rbf", "linear", "poly"]),
            "class_weight": rng.choice(["none", "balanced"]),
        }
    if library == "lightgbm" and algorithm in ("gbdt", "dart"):
        result = {
            "n_estimators": rng.choice([100, 200, 400, 800]),
            "learning_rate": rng.choice([0.02, 0.05, 0.1, 0.2]),
            "num_leaves": rng.choice([15, 31, 63, 127]),
            "min_child_samples": rng.choice([2, 5, 10]),
            "class_weight": rng.choice(["none", "balanced"]),
        }
        if algorithm == "dart":
            result["drop_rate"] = rng.choice([0.0, 0.1, 0.2])
        return result
    if library == "xgboost" and algorithm == "gbdt":
        return {
            "n_estimators": rng.choice([100, 200, 400, 800]),
            "learning_rate": rng.choice([0.02, 0.05, 0.1, 0.2]),
            "max_depth": rng.choice([3, 5, 7, 10]),
            "subsample": rng.choice([0.7, 1.0]),
            "colsample_bytree": rng.choice([0.7, 1.0]),
        }
    if algorithm == "lstm":
        return {
            "hidden_size": rng.choice([16, 32, 64]),
            "num_layers": rng.choice([1, 2]),
            "dropout": rng.choice([0.0, 0.2]),
            "learning_rate": rng.choice([0.001, 0.005, 0.01]),
            "epochs": rng.choice([20, 40, 80]),
            "batch_size": rng.choice([32, 64]),
            "optimizer": rng.choice(["adam", "adamw"]),
            "device": "cpu",
        }
    return {}


def main() -> int:
    for name in [x["name"] for x in API.call("/v1/workspaces")[1]["data"]["workspaces"]]:
        if name.startswith("autotune-test-"):
            remove_workspace(API, name)
    rng = random.Random(20261030)
    best = None
    best_ws = ""
    records = []
    for trial in range(1, TRIALS + 1):
        ws = f"autotune-test-{trial:02d}"
        print(f"\n=== trial {trial}/{TRIALS} {ws} ===", flush=True)
        prepare(ws)
        trial_rows = []
        for library, algorithm in ALGORITHMS:
            params = params_for(library, algorithm, rng)
            status, payload = API.command(
                "train",
                {"workspace": ws, "library": library, "algorithm": algorithm,
                 "params": params, "seed": 0, "threads": 0, "device": "cpu"},
                timeout=1200,
            )
            if status != 200 or not payload.get("ok"):
                print(f"  {library}/{algorithm} failed: {payload.get('error')}", flush=True)
                continue
            model = payload["data"]["model"]
            metrics = model.get("metrics") or {}
            test = metrics.get("test") or {}
            verify = metrics.get("verify") or {}
            row = {
                "trial": trial,
                "workspace": ws,
                "library": library,
                "algorithm": algorithm,
                "params": model.get("params") or {},
                "hash": model.get("hash") or "",
                "test_accuracy": float(test.get("accuracy") or 0),
                "verify_balanced_accuracy": float(verify.get("balanced_accuracy") or 0),
            }
            records.append(row)
            trial_rows.append(row)
            print(f"  {library}/{algorithm} test={row['test_accuracy']:.4f}", flush=True)
        if not trial_rows:
            remove_workspace(API, ws)
            continue
        trial_best = max(trial_rows, key=lambda row: row["test_accuracy"])
        print(f"trial best {trial_best['library']}/{trial_best['algorithm']} test={trial_best['test_accuracy']:.4f}", flush=True)
        if best is None or trial_best["test_accuracy"] > best["test_accuracy"]:
            if best_ws:
                try:
                    remove_workspace(API, best_ws)
                except Exception:
                    pass
            best = trial_best
            best_ws = ws
            print(f"new best workspace {ws}", flush=True)
        else:
            remove_workspace(API, ws)

    if best is None:
        raise SystemExit("no successful trial")
    # Keep only the best test workspace.
    for name in [x["name"] for x in API.call("/v1/workspaces")[1]["data"]["workspaces"]]:
        if name.startswith("autotune-test-") and name != best_ws:
            remove_workspace(API, name)

    # Commit top test models from the winning workspace; tune test inference.
    status, payload = API.call(f"/v1/workspaces/{best_ws}/models")
    models = payload["data"]["models"]
    models.sort(key=lambda item: float((item.get("metrics") or {}).get("test", {}).get("accuracy") or 0), reverse=True)
    top = models[: min(5, len(models))]
    hashes = [item["hash"] for item in top]
    status, payload = API.command("commit", {"workspace": best_ws, "mode": "hashes", "model_hashes": hashes})
    if status != 200 or not payload.get("ok"):
        raise RuntimeError(payload)
    def infer(strategy, hs, weights=None):
        args = {"workspace": best_ws, "table": "test", "model_hashes": hs, "voting_strategy": strategy}
        if weights is not None:
            args["weights"] = weights
        status, payload = API.command("infer", args)
        if status != 200 or not payload.get("ok"):
            raise RuntimeError(payload)
        data = payload["data"]
        status, result = API.call(f"/v1/workspaces/{best_ws}/inferences/{data['result_hash']}")
        block = result["data"]["summary"]["metrics"]
        return {"strategy": strategy, "weights": weights, "hashes": hs,
                "test_accuracy": float(block.get("accuracy") or 0),
                "test_balanced_accuracy": float(block.get("balanced_accuracy") or 0),
                "result_hash": data["result_hash"]}
    candidates = [infer("majority", hashes), infer("weighted_average", hashes, [1.0] * len(hashes))]
    for item in top:
        candidates.append(infer("single", [item["hash"]]))
    candidates.sort(key=lambda item: item["test_accuracy"], reverse=True)
    chosen = candidates[0]
    output = {"best_workspace": best_ws, "best_model": best, "records": records,
              "top_models": top, "inference": candidates, "chosen": chosen}
    target = HERE.parent / "autotune-test-results.json"
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2), flush=True)
    print("wrote", target, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

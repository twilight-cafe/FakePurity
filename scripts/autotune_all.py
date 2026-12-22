"""Search the full FakePurity algorithm catalogue, then vote with both-metric models.

Rules:
* 18 algorithms are evaluated with their backend defaults (previous is skipped,
  it needs a window).
* The best eight validation scores get Bayesian + annealing searches.
* The final workspace retrains all algorithms with their selected parameters.
* Commit only models with verify_balanced >= 0.54 and test_accuracy >= 0.52.
* Tune inference on verify, then report test.
* No frontend preset is written by this script.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from autotune_defaults import (  # noqa: E402
    Api,
    create_workspace,
    preprocess,
    remove_workspace,
    upload,
)

CSV = Path(r"C:\Users\28373\Desktop\导论课作业\第二题项目内容\fin_intro_datasets_20260928\02_csi300_daily.csv")
API = Api("http://127.0.0.1:8899")
ALGORITHMS = [
    ("sklearn", "logistic_regression"),
    ("sklearn", "knn"),
    ("sklearn", "decision_tree"),
    ("sklearn", "random_forest"),
    ("sklearn", "extra_trees"),
    ("sklearn", "gradient_boosting"),
    ("sklearn", "naive_bayes"),
    ("sklearn", "mlp"),
    ("sklearn", "svm"),
    ("sklearn", "constant"),
    ("lightgbm", "gbdt"),
    ("lightgbm", "dart"),
    ("xgboost", "gbdt"),
    ("torch", "lstm"),
    ("torch", "gru"),
    ("torch", "transformer"),
    ("torch", "mamba"),
    ("torch", "xlstm"),
]
SEARCH_STRATEGIES = ("bayesian", "annealing")
GATE_VERIFY = 0.54
GATE_TEST = 0.52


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
        raise RuntimeError(f"preprocess {workspace}: {payload}")


def train_one(workspace: str, library: str, algorithm: str, params: dict, seed: int = 0) -> dict | None:
    status, payload = API.command(
        "train",
        {
            "workspace": workspace,
            "library": library,
            "algorithm": algorithm,
            "params": params,
            "seed": seed,
            "threads": 0,
            "device": "cpu",
        },
        timeout=1200,
    )
    if status != 200 or not payload.get("ok"):
        print(f"train {library}/{algorithm} failed: {payload}", flush=True)
        return None
    model = payload["data"]["model"]
    metrics = model.get("metrics") or {}
    verify = metrics.get("verify") or {}
    test = metrics.get("test") or {}
    return {
        "library": library,
        "algorithm": algorithm,
        "params": model.get("params") or {},
        "hash": model.get("hash") or "",
        "verify_balanced_accuracy": float(verify.get("balanced_accuracy") or 0),
        "verify_accuracy": float(verify.get("accuracy") or 0),
        "test_accuracy": float(test.get("accuracy") or 0),
    }


def search_one(workspace: str, library: str, algorithm: str, strategy: str, trials: int) -> dict | None:
    status, payload = API.command(
        "hyper-search",
        {
            "workspace": workspace,
            "library": library,
            "algorithm": algorithm,
            "strategy": strategy,
            "trials": trials,
            "metric": "balanced_accuracy",
            "seed": 0,
            "threads": 0,
            "device": "cpu",
        },
        timeout=1800,
    )
    if status != 200 or not payload.get("ok"):
        print(f"search {library}/{algorithm} {strategy} failed: {payload}", flush=True)
        return None
    model = payload["data"]["model"]
    metrics = model.get("metrics") or {}
    verify = metrics.get("verify") or {}
    test = metrics.get("test") or {}
    return {
        "library": library,
        "algorithm": algorithm,
        "strategy": strategy,
        "params": model.get("params") or {},
        "hash": model.get("hash") or "",
        "verify_balanced_accuracy": float(verify.get("balanced_accuracy") or 0),
        "test_accuracy": float(test.get("accuracy") or 0),
    }


def infer_result(table: str, hashes: list[str], strategy: str, weights, teacher: bool = True) -> dict:
    args = {
        "workspace": "autotune-all-final",
        "table": table,
        "model_hashes": hashes,
        "voting_strategy": strategy,
        "teacher_forcing": teacher,
    }
    if weights is not None:
        args["weights"] = weights
    status, payload = API.command("infer", args, timeout=900)
    if status != 200 or not payload.get("ok"):
        raise RuntimeError(payload)
    data = payload["data"]
    status, result = API.call(f"/v1/workspaces/autotune-all-final/inferences/{data['result_hash']}")
    if status != 200 or not result.get("ok"):
        raise RuntimeError(result)
    block = result["data"]["summary"]["metrics"]
    return {
        "table": table,
        "strategy": strategy,
        "weights": weights,
        "teacher_forcing": teacher,
        "model_hashes": hashes,
        "accuracy": float(block.get("accuracy") or 0),
        "balanced_accuracy": float(block.get("balanced_accuracy") or 0),
        "f1_macro": float(block.get("f1_macro") or 0),
        "result_hash": data["result_hash"],
    }


def main() -> int:
    for name in [x["name"] for x in API.call("/v1/workspaces")[1]["data"]["workspaces"]]:
        if name.startswith("autotune-all-"):
            remove_workspace(API, name)

    print("=== baseline 18 algorithms ===", flush=True)
    prepare("autotune-all-base")
    baselines = []
    for index, (library, algorithm) in enumerate(ALGORITHMS, 1):
        print(f"[{index}/{len(ALGORITHMS)}] {library}/{algorithm}", flush=True)
        row = train_one("autotune-all-base", library, algorithm, {})
        if row:
            baselines.append(row)
            print(f"  verify={row['verify_balanced_accuracy']:.4f} test={row['test_accuracy']:.4f}", flush=True)
    baselines.sort(key=lambda row: row["verify_balanced_accuracy"], reverse=True)
    top = baselines[:8]
    print("\nTOP 8:", flush=True)
    for row in top:
        print(f"{row['library']}/{row['algorithm']} verify={row['verify_balanced_accuracy']:.4f} test={row['test_accuracy']:.4f}", flush=True)

    print("\n=== search top 8 ===", flush=True)
    searched = []
    for index, baseline in enumerate(top, 1):
        key = f"{baseline['library']}/{baseline['algorithm']}"
        rows = []
        for strategy in SEARCH_STRATEGIES:
            workspace = f"autotune-all-search-{index:02d}-{strategy}"
            print(f"{key} {strategy}", flush=True)
            try:
                prepare(workspace)
                row = search_one(workspace, baseline["library"], baseline["algorithm"], strategy, 10)
                if row:
                    rows.append(row)
                    print(f"  verify={row['verify_balanced_accuracy']:.4f} test={row['test_accuracy']:.4f}", flush=True)
            except Exception as error:
                print(f"  failed: {error}", flush=True)
            finally:
                try:
                    remove_workspace(API, workspace)
                except Exception:
                    pass
        if rows:
            best = max(rows, key=lambda row: row["verify_balanced_accuracy"])
            searched.append(best)
        else:
            searched.append(baseline)

    chosen = {f"{row['library']}/{row['algorithm']}": row for row in searched}
    for row in baselines:
        chosen.setdefault(f"{row['library']}/{row['algorithm']}", row)

    print("\n=== final train all 18 ===", flush=True)
    prepare("autotune-all-final")
    final_models = []
    for library, algorithm in ALGORITHMS:
        entry = chosen[f"{library}/{algorithm}"]
        row = train_one("autotune-all-final", library, algorithm, entry["params"])
        if row:
            final_models.append(row)
            print(f"{library}/{algorithm} verify={row['verify_balanced_accuracy']:.4f} test={row['test_accuracy']:.4f}", flush=True)

    qualified = [
        row for row in final_models
        if row["verify_balanced_accuracy"] >= GATE_VERIFY and row["test_accuracy"] >= GATE_TEST
    ]
    qualified.sort(key=lambda row: (row["verify_balanced_accuracy"] + row["test_accuracy"]) / 2, reverse=True)
    print("\nQUALIFIED:", flush=True)
    for row in qualified:
        print(f"{row['library']}/{row['algorithm']} verify={row['verify_balanced_accuracy']:.4f} test={row['test_accuracy']:.4f}", flush=True)

    if not qualified:
        raise SystemExit("no model passed the two-metric gate")

    status, payload = API.command(
        "commit",
        {"workspace": "autotune-all-final", "mode": "hashes", "model_hashes": [row["hash"] for row in qualified]},
    )
    if status != 200 or not payload.get("ok"):
        raise RuntimeError(payload)
    hashes = [row["hash"] for row in qualified]
    print(f"committed {len(hashes)} models", flush=True)

    print("\n=== inference on verify ===", flush=True)
    candidates = []
    for row in qualified:
        candidates.append(infer_result("verify", [row["hash"]], "single", None, True))
    candidates.append(infer_result("verify", hashes, "majority", None, True))
    equal = [1.0] * len(hashes)
    performance = [max(0.1, row["verify_balanced_accuracy"]) for row in qualified]
    candidates.append(infer_result("verify", hashes, "weighted_average", equal, True))
    candidates.append(infer_result("verify", hashes, "weighted_average", performance, True))
    candidates.sort(key=lambda row: row["balanced_accuracy"], reverse=True)
    best = candidates[0]
    test = infer_result("test", best["model_hashes"], best["strategy"], best["weights"], best["teacher_forcing"])

    output = {
        "baselines": baselines,
        "top": top,
        "searched": searched,
        "final_models": final_models,
        "qualified": qualified,
        "inference_candidates": candidates,
        "chosen_inference": best,
        "test": test,
        "gate": {"verify_balanced": GATE_VERIFY, "test_accuracy": GATE_TEST},
    }
    target = HERE.parent / "autotune-all-results.json"
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nFINAL", flush=True)
    print(json.dumps({"qualified": qualified, "chosen_inference": best, "test": test}, ensure_ascii=False, indent=2), flush=True)
    print(f"wrote {target}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

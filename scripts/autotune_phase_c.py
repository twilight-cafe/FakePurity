"""Phase C: Bayesian + annealing search, then inference tuning on verify.

This does not write the frontend presets.  It only reports the winning
configuration and keeps the final workspace for review.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from autotune_defaults import (  # noqa: E402
    Api,
    create_workspace,
    preprocess,
    remove_workspace,
    upload,
    workspace_names,
    upload,
)

ALGORITHMS = [
    ("sklearn", "logistic_regression"),
    ("sklearn", "random_forest"),
    ("sklearn", "gradient_boosting"),
    ("lightgbm", "gbdt"),
    ("xgboost", "gbdt"),
    ("torch", "lstm"),
]
STRATEGIES = ("bayesian", "annealing")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8899")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--trials", type=int, default=5, help="trials per algorithm/strategy")
    parser.add_argument("--output", default="autotune-phase-c-results.json")
    return parser.parse_args()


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


def prepare(api: Api, workspace: str, csv: Path) -> None:
    create_workspace(api, workspace)
    upload(api, workspace, csv)
    status, payload = api.command(
        "preprocess",
        {
            "workspace": workspace,
            "source": csv.name,
            "label": "next_day_up",
            "steps": [{"type": "sort", "params": {"by": ["date"]}}, split_step()],
        },
    )
    if status != 200 or not payload.get("ok"):
        raise RuntimeError(f"preprocess failed: {payload}")


def search_one(api: Api, workspace: str, library: str, algorithm: str, strategy: str, trials: int) -> dict:
    status, payload = api.command(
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
        timeout=1200,
    )
    if status != 200 or not payload.get("ok"):
        raise RuntimeError(f"search failed: {payload}")
    data = payload["data"]
    model = data["model"]
    metrics = model.get("metrics") or {}
    verify = metrics.get("verify") or {}
    test = metrics.get("test") or {}
    return {
        "strategy": strategy,
        "library": library,
        "algorithm": algorithm,
        "params": model.get("params") or {},
        "hash": model.get("hash") or "",
        "verify_balanced_accuracy": float(verify.get("balanced_accuracy") or 0.0),
        "verify_accuracy": float(verify.get("accuracy") or 0.0),
        "test_accuracy": float(test.get("accuracy") or 0.0),
        "trials": int(data.get("trials") or 0),
    }


def infer(api: Api, workspace: str, table: str, hashes: list[str], strategy: str, weights=None, teacher=True) -> dict:
    args = {
        "workspace": workspace,
        "table": table,
        "model_hashes": hashes,
        "voting_strategy": strategy,
        "teacher_forcing": teacher,
    }
    if weights is not None:
        args["weights"] = weights
    status, payload = api.command("infer", args, timeout=600)
    if status != 200 or not payload.get("ok"):
        raise RuntimeError(f"infer {strategy} failed: {payload}")
    data = payload["data"]
    summary = data.get("summary") or {}
    block = (summary.get("metrics") or summary)
    return {
        "strategy": strategy,
        "table": table,
        "teacher_forcing": teacher,
        "model_hashes": hashes,
        "weights": weights,
        "accuracy": float(block.get("accuracy") or 0.0),
        "balanced_accuracy": float(block.get("balanced_accuracy") or 0.0),
        "f1_macro": float(block.get("f1_macro") or 0.0),
        "confusion_matrix": block.get("confusion_matrix"),
        "result_hash": data.get("result_hash") or "",
    }


def main() -> int:
    args = parse_args()
    api = Api(args.base_url)
    csv = Path(args.csv).expanduser().resolve()
    if not csv.is_file():
        raise SystemExit(f"CSV not found: {csv}")
    for name in workspace_names(api):
        if name.startswith("autotune-c"):
            remove_workspace(api, name)

    results = {}
    for library, algorithm in ALGORITHMS:
        key = f"{library}/{algorithm}"
        results[key] = []
        for strategy in STRATEGIES:
            ws = f"autotune-c-{library}-{algorithm}-{strategy}".replace("_", "-")
            print(f"\n=== {key} {strategy} ===", flush=True)
            try:
                prepare(api, ws, csv)
                row = search_one(api, ws, library, algorithm, strategy, args.trials)
                results[key].append(row)
                print(
                    f"verify={row['verify_balanced_accuracy']:.4f} "
                    f"test={row['test_accuracy']:.4f} trials={row['trials']}",
                    flush=True,
                )
                best = max(results[key], key=lambda item: item["verify_balanced_accuracy"])
                print(f"current {key} best: {best['strategy']} {best['verify_balanced_accuracy']:.4f}", flush=True)
            except Exception as error:
                print(f"failed: {error}", flush=True)
                results[key].append({"library": library, "algorithm": algorithm, "strategy": strategy, "error": str(error)})
            finally:
                try:
                    remove_workspace(api, ws)
                except Exception:
                    pass

    chosen = []
    for library, algorithm in ALGORITHMS:
        rows = [item for item in results[f"{library}/{algorithm}"] if "error" not in item]
        if not rows:
            raise SystemExit(f"no successful search for {library}/{algorithm}")
        best = max(rows, key=lambda item: item["verify_balanced_accuracy"])
        chosen.append(
            {
                "library": library,
                "algorithm": algorithm,
                "params": best["params"],
                "search_strategy": best["strategy"],
                "search_verify_balanced_accuracy": best["verify_balanced_accuracy"],
                "search_test_accuracy": best["test_accuracy"],
            }
        )

    final = "autotune-c-final"
    prepare(api, final, csv)
    print(f"\n=== final train {final} ===", flush=True)
    status, payload = api.command(
        "train",
        {"workspace": final, "algorithms": chosen, "seed": 0, "threads": 0, "device": "cpu"},
        timeout=1200,
    )
    if status != 200 or not payload.get("ok"):
        raise RuntimeError(f"final train failed: {payload}")
    models = payload["data"]["models"]
    hashes = [model["hash"] for model in models]
    metrics = {
        model["hash"]: {
            "library": model["library"],
            "algorithm": model["algorithm"],
            "params": model["params"],
            "verify_balanced_accuracy": float((model.get("metrics") or {}).get("verify", {}).get("balanced_accuracy") or 0.0),
            "test_accuracy": float((model.get("metrics") or {}).get("test", {}).get("accuracy") or 0.0),
        }
        for model in models
    }
    status, payload = api.command("commit", {"workspace": final, "mode": "all"})
    if status != 200 or not payload.get("ok"):
        raise RuntimeError(f"commit failed: {payload}")
    print(f"committed {len(hashes)} models", flush=True)

    inference_cases = []
    for model in models:
        inference_cases.append(infer(api, final, "verify", [model["hash"]], "single", None, True))
    inference_cases.append(infer(api, final, "verify", hashes, "majority", None, True))
    equal = [1.0] * len(hashes)
    performance = [max(0.1, metrics[digest]["verify_balanced_accuracy"]) for digest in hashes]
    inference_cases.append(infer(api, final, "verify", hashes, "weighted_average", equal, True))
    inference_cases.append(infer(api, final, "verify", hashes, "weighted_average", performance, True))
    inference_cases.append(infer(api, final, "verify", hashes, "majority", None, False))
    inference_cases.append(infer(api, final, "verify", hashes, "weighted_average", performance, False))
    inference_cases.sort(key=lambda item: item["balanced_accuracy"], reverse=True)
    best_inference = inference_cases[0]
    test_case = infer(
        api,
        final,
        "test",
        best_inference["model_hashes"],
        best_inference["strategy"],
        best_inference["weights"],
        best_inference["teacher_forcing"],
    )

    output = {
        "base": "autotune-r01-s0",
        "final_workspace": final,
        "searches": results,
        "chosen": chosen,
        "models": metrics,
        "inference": {
            "candidates": inference_cases,
            "chosen": best_inference,
            "test": test_case,
        },
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    target = Path(args.output)
    if not target.is_absolute():
        target = Path(__file__).resolve().parent.parent / target
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {target}", flush=True)
    print(json.dumps({"chosen": chosen, "inference": best_inference, "test": test_case}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Validate the best configurations over several fixed seeds.

The first pass picks candidates; this pass removes lucky-seed bias by running
each candidate with four seeds and comparing the mean validation score.  Only
the winning workspace survives, and the winning configuration (not one lucky
seed) is written to the frontend defaults.
"""

from __future__ import annotations

import argparse
import json
import statistics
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
    workspace_names,
)

SEEDS = [0, 42, 7, 2026]
ALGORITHM_KEYS = (
    ("sklearn", "logistic_regression"),
    ("sklearn", "random_forest"),
    ("sklearn", "gradient_boosting"),
    ("lightgbm", "gbdt"),
    ("xgboost", "gbdt"),
    ("torch", "lstm"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8899")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--source-results", default="autotune-results.json")
    parser.add_argument("--candidates", type=int, default=5)
    parser.add_argument("--output", default="autotune-robust-results.json")
    return parser.parse_args()


def configurations(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    by_trial: dict[int, list[dict]] = {}
    for record in data.get("records", []):
        by_trial.setdefault(int(record["trial"]), []).append(record)
    configs = []
    for trial, records in by_trial.items():
        if len(records) < len(ALGORITHM_KEYS):
            continue
        scores = [float(record["verify_balanced_accuracy"]) for record in records]
        configs.append(
            {
                "trial": trial,
                "split": records[0]["split"],
                "seed": records[0]["seed"],
                "algorithms": [
                    {
                        "library": record["library"],
                        "algorithm": record["algorithm"],
                        "params": record["params"],
                    }
                    for record in records
                ],
                "single_seed_score": max(scores),
            }
        )
    configs.sort(key=lambda item: item["single_seed_score"], reverse=True)
    return configs


def run_trial(api: Api, workspace: str, csv: Path, config: dict, seed: int) -> dict:
    create_workspace(api, workspace)
    upload(api, workspace, csv)
    preprocess(api, workspace, csv.name, config["split"], __import__("random").Random(seed))
    status, payload = api.command(
        "train",
        {
            "workspace": workspace,
            "algorithms": config["algorithms"],
            "seed": seed,
            "threads": 0,
            "device": "cpu",
        },
        timeout=900,
    )
    if status != 200 or not payload.get("ok"):
        raise RuntimeError(f"train failed: {payload}")
    models = payload.get("data", {}).get("models", [])
    rows = []
    for model in models:
        metrics = model.get("metrics") or {}
        verify = metrics.get("verify") or {}
        test = metrics.get("test") or {}
        rows.append(
            {
                "library": model.get("library"),
                "algorithm": model.get("algorithm"),
                "params": model.get("params") or {},
                "verify_balanced_accuracy": float(verify.get("balanced_accuracy") or 0.0),
                "verify_accuracy": float(verify.get("accuracy") or 0.0),
                "test_accuracy": float(test.get("accuracy") or 0.0),
                "hash": model.get("hash") or "",
            }
        )
    best = max(rows, key=lambda item: item["verify_balanced_accuracy"])
    return {"workspace": workspace, "seed": seed, "models": rows, "best": best}


def main() -> int:
    args = parse_args()
    api = Api(args.base_url)
    csv = Path(args.csv).expanduser().resolve()
    source = Path(args.source_results)
    if not source.is_absolute():
        source = HERE.parent / source
    candidates = configurations(source)[: args.candidates]
    if not candidates:
        raise SystemExit("no candidate configurations")
    for name in workspace_names(api):
        if name.startswith("autotune-"):
            remove_workspace(api, name)

    results = []
    for index, config in enumerate(candidates, 1):
        print(f"\n=== candidate {index}/{len(candidates)} trial={config['trial']} split={config['split']} ===", flush=True)
        runs = []
        for seed in SEEDS:
            ws = f"autotune-r{index:02d}-s{seed}"
            print(f"  seed={seed} workspace={ws}", flush=True)
            try:
                result = run_trial(api, ws, csv, config, seed)
                runs.append(result)
                print(
                    f"    verify_bal={result['best']['verify_balanced_accuracy']:.4f} "
                    f"test_acc={result['best']['test_accuracy']:.4f}",
                    flush=True,
                )
                if seed != 0:
                    remove_workspace(api, ws)
            except Exception as error:
                print(f"    failed: {error}", flush=True)
                try:
                    remove_workspace(api, ws)
                except Exception:
                    pass
        if not runs:
            continue
        mean_verify = statistics.mean(run["best"]["verify_balanced_accuracy"] for run in runs)
        mean_test = statistics.mean(run["best"]["test_accuracy"] for run in runs)
        best_run = max(runs, key=lambda run: run["best"]["verify_balanced_accuracy"])
        results.append(
            {
                "config": config,
                "runs": runs,
                "mean_verify_balanced_accuracy": mean_verify,
                "mean_test_accuracy": mean_test,
                "best_run": best_run,
            }
        )
        # Keep the seed=0 workspace of each candidate until the winner is known.
        for run in runs:
            if run["seed"] != 0:
                try:
                    remove_workspace(api, run["workspace"])
                except Exception:
                    pass
        print(f"  mean verify_bal={mean_verify:.4f} mean test_acc={mean_test:.4f}", flush=True)

    if not results:
        raise SystemExit("no successful candidate")
    results.sort(key=lambda item: item["mean_verify_balanced_accuracy"], reverse=True)
    winner = results[0]
    print(f"\nWINNER trial={winner['config']['trial']} mean verify={winner['mean_verify_balanced_accuracy']:.4f}", flush=True)

    seed_zero = next((run for run in winner["runs"] if run["seed"] == 0), None)
    if seed_zero is None:
        raise SystemExit("winner has no seed-0 workspace")
    keep = seed_zero["workspace"]
    for name in workspace_names(api):
        if name.startswith("autotune-") and name != keep:
            remove_workspace(api, name)

    output = {
        "base_url": args.base_url,
        "csv": str(csv),
        "candidates": results,
        "winner": winner,
        "kept_workspace": keep,
        "generated_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    target = Path(args.output)
    if not target.is_absolute():
        target = HERE.parent / target
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {target}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

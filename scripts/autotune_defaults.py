"""Search the six default algorithms on the user's CSV, one workspace per trial.

The script talks to the running FakePurity host through its HTTP API.  It never
touches a workspace whose name does not start with ``autotune-``; after each
trial only the current best and the trial being tested survive.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

try:
    import urllib.parse
except ImportError:  # pragma: no cover
    urllib.parse = None

ALGORITHMS = [
    ("sklearn", "logistic_regression"),
    ("sklearn", "random_forest"),
    ("sklearn", "gradient_boosting"),
    ("lightgbm", "gbdt"),
    ("xgboost", "gbdt"),
    ("torch", "lstm"),
]
SPLIT_COLUMN = "split"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8899")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261030)
    parser.add_argument("--output", default="autotune-results.json")
    parser.add_argument("--keep", choices=("best", "best-and-current"), default="best")
    return parser.parse_args()


class Api:
    def __init__(self, base: str) -> None:
        self.base = base.rstrip("/")

    def call(self, path: str, method: str = "GET", body: Any = None, raw: bytes | None = None, timeout: int = 300):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        headers = {"Content-Type": "application/octet-stream"} if raw is not None else {"Content-Type": "application/json"}
        request = urllib.request.Request(self.base + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as error:
            try:
                return error.code, json.load(error)
            except Exception:
                return error.code, {"ok": False, "error": {"message": str(error)}}

    def command(self, name: str, args: dict[str, Any], timeout: int = 300):
        return self.call("/v1/command", "POST", {"command": name, "args": args}, timeout=timeout)


def workspace_names(api: Api) -> list[str]:
    status, payload = api.call("/v1/workspaces")
    if status != 200 or not payload.get("ok"):
        raise RuntimeError(payload)
    return [str(item.get("name")) for item in payload.get("data", {}).get("workspaces", [])]


def remove_workspace(api: Api, name: str) -> None:
    status, payload = api.command("workspace", {"action": "remove", "name": name, "force": True})
    if status != 200 or not payload.get("ok"):
        raise RuntimeError(f"cannot remove {name}: {payload}")


def create_workspace(api: Api, name: str) -> None:
    status, payload = api.call("/v1/workspaces", "POST", {"name": name})
    if status not in (200, 201) or not payload.get("ok"):
        raise RuntimeError(f"cannot create {name}: {payload}")


def upload(api: Api, workspace: str, path: Path) -> None:
    raw = path.read_bytes()
    query = urllib.parse.urlencode({"target": "data", "name": path.name, "overwrite": "1"})
    status, payload = api.call(
        f"/v1/workspaces/{workspace}/files?{query}", "POST", raw=raw, timeout=300
    )
    if status not in (200, 201) or not payload.get("ok"):
        raise RuntimeError(f"cannot upload {path.name}: {payload}")


def split_step(mode: str, rng: random.Random) -> dict[str, Any]:
    if mode == "column":
        return {
            "type": "split",
            "params": {
                "split": {
                    "by": "column",
                    "column": SPLIT_COLUMN,
                    "assign": {"train": "train", "valid": "verify", "test": "test"},
                }
            },
        }
    if mode == "time":
        return {
            "type": "split",
            "params": {
                "split": {
                    "by": "time",
                    "column": "date",
                    "train": 0.7,
                    "verify": 0.15,
                    "test": 0.15,
                }
            },
        }
    return {
        "type": "split",
        "params": {
            "split": {
                "by": "random",
                "train": 0.7,
                "verify": 0.15,
                "test": 0.15,
                "seed": rng.randrange(0, 10_000),
            }
        },
    }


def preprocess(api: Api, workspace: str, filename: str, mode: str, rng: random.Random) -> None:
    steps = [{"type": "sort", "params": {"by": ["date"]}}]
    steps.append(split_step(mode, rng))
    args: dict[str, Any] = {
        "workspace": workspace,
        "source": filename,
        "label": "next_day_up",
        "steps": steps,
    }
    if mode != "column":
        args["ignored"] = [SPLIT_COLUMN]
    status, payload = api.command("preprocess", args, timeout=300)
    if status != 200 or not payload.get("ok"):
        raise RuntimeError(f"preprocess failed: {payload}")


def choose_params(rng: random.Random) -> dict[str, dict[str, Any]]:
    def pick(values):
        return rng.choice(values)

    logistic_penalty = pick(["l2", "l1"])
    logistic_solver = pick(["liblinear", "saga"]) if logistic_penalty == "l1" else pick(["lbfgs", "liblinear", "saga"])
    return {
        "logistic_regression": {
            "C": pick([0.1, 0.3, 1.0, 3.0]),
            "penalty": logistic_penalty,
            "solver": logistic_solver,
            "max_iter": 300,
            "class_weight": pick(["none", "balanced"]),
        },
        "random_forest": {
            "n_estimators": pick([100, 200, 350]),
            "max_depth": pick([0, 8, 16, 24]),
            "min_samples_split": pick([2, 4]),
            "min_samples_leaf": pick([1, 2]),
            "max_features": pick(["sqrt", "log2"]),
            "class_weight": pick(["none", "balanced"]),
        },
        "gradient_boosting": {
            "n_estimators": pick([80, 120, 200]),
            "learning_rate": pick([0.05, 0.08, 0.1]),
            "max_depth": pick([2, 3, 4]),
            "subsample": 1.0,
        },
        "gbdt_lightgbm": {
            "n_estimators": pick([150, 250, 400]),
            "learning_rate": pick([0.05, 0.08, 0.1]),
            "num_leaves": pick([15, 31, 63]),
            "max_depth": pick([0, 6, 12]),
            "min_child_samples": pick([5, 10, 20]),
            "subsample": pick([0.8, 1.0]),
            "colsample_bytree": pick([0.8, 1.0]),
            "class_weight": pick(["none", "balanced"]),
        },
        "gbdt_xgboost": {
            "n_estimators": pick([150, 250, 400]),
            "learning_rate": pick([0.05, 0.08, 0.1]),
            "max_depth": pick([4, 6, 8]),
            "min_child_weight": pick([1, 3]),
            "subsample": pick([0.8, 1.0]),
            "colsample_bytree": pick([0.8, 1.0]),
            "reg_lambda": pick([0.5, 1.0, 2.0]),
        },
        "lstm": {
            "hidden_size": pick([32, 48, 64]),
            "num_layers": pick([1, 2]),
            "dropout": pick([0.0, 0.15]),
            "learning_rate": pick([0.005, 0.01]),
            "epochs": pick([24, 40]),
            "batch_size": pick([32, 64]),
            "weight_decay": pick([0.0, 0.0001]),
            "optimizer": pick(["adam", "adamw"]),
            "patience": 6,
            "device": "cpu",
            "bidirectional": False,
        },
    }


def build_algorithms(params: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"library": "sklearn", "algorithm": "logistic_regression", "params": params["logistic_regression"]},
        {"library": "sklearn", "algorithm": "random_forest", "params": params["random_forest"]},
        {"library": "sklearn", "algorithm": "gradient_boosting", "params": params["gradient_boosting"]},
        {"library": "lightgbm", "algorithm": "gbdt", "params": params["gbdt_lightgbm"]},
        {"library": "xgboost", "algorithm": "gbdt", "params": params["gbdt_xgboost"]},
        {"library": "torch", "algorithm": "lstm", "params": params["lstm"]},
    ]


def trial_modes(total: int) -> list[str]:
    # Column split is the natural one for this CSV; time and random still get
    # enough trials to prove whether they help.
    modes = ["column"] * max(1, round(total * 0.4))
    modes += ["time"] * max(1, round(total * 0.3))
    modes += ["random"] * max(1, total - len(modes))
    return modes[:total]


def run(args: argparse.Namespace) -> dict[str, Any]:
    api = Api(args.base_url)
    csv_path = Path(args.csv).expanduser().resolve()
    if not csv_path.is_file():
        raise SystemExit(f"CSV not found: {csv_path}")
    for name in workspace_names(api):
        if name.startswith("autotune-"):
            print(f"cleanup old {name}", flush=True)
            remove_workspace(api, name)

    rng = random.Random(args.seed)
    modes = trial_modes(args.trials)
    best: dict[str, Any] | None = None
    best_workspace = ""
    per_algorithm: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []

    for index in range(1, args.trials + 1):
        ws = f"autotune-{index:03d}"
        mode = modes[index - 1]
        params = choose_params(rng)
        algorithms = build_algorithms(params)
        seed = rng.randrange(0, 10_000)
        print(f"\n=== trial {index}/{args.trials} {ws} split={mode} seed={seed} ===", flush=True)
        create_workspace(api, ws)
        try:
            upload(api, ws, csv_path)
            preprocess(api, ws, csv_path.name, mode, rng)
            status, payload = api.command(
                "train",
                {"workspace": ws, "algorithms": algorithms, "seed": seed, "threads": 0, "device": "cpu"},
                timeout=900,
            )
            if status != 200 or not payload.get("ok"):
                raise RuntimeError(f"train failed: {payload}")
            models = payload.get("data", {}).get("models", [])
            trial_best = None
            for model in models:
                metrics = model.get("metrics") or {}
                verify = metrics.get("verify") or {}
                test = metrics.get("test") or {}
                score = float(verify.get("balanced_accuracy") or 0.0)
                algorithm = str(model.get("algorithm") or "")
                library = str(model.get("library") or "")
                record = {
                    "trial": index,
                    "workspace": ws,
                    "split": mode,
                    "seed": seed,
                    "library": library,
                    "algorithm": algorithm,
                    "params": model.get("params") or {},
                    "verify_balanced_accuracy": score,
                    "verify_accuracy": float(verify.get("accuracy") or 0.0),
                    "test_accuracy": float(test.get("accuracy") or 0.0),
                    "hash": model.get("hash") or "",
                }
                records.append(record)
                key = f"{library}/{algorithm}"
                if key not in per_algorithm or score > per_algorithm[key]["verify_balanced_accuracy"]:
                    per_algorithm[key] = record
                if trial_best is None or score > trial_best["verify_balanced_accuracy"]:
                    trial_best = record
            if trial_best is None:
                raise RuntimeError("no model returned")
            trial_best = dict(trial_best)
            print(
                f"best: {trial_best['library']}/{trial_best['algorithm']} "
                f"verify_bal={trial_best['verify_balanced_accuracy']:.4f} "
                f"test_acc={trial_best['test_accuracy']:.4f}",
                flush=True,
            )
            if best is None or trial_best["verify_balanced_accuracy"] > best["verify_balanced_accuracy"]:
                if best_workspace and best_workspace != ws:
                    print(f"remove old best {best_workspace}", flush=True)
                    remove_workspace(api, best_workspace)
                best = trial_best
                best_workspace = ws
                print(f"new best workspace: {ws}", flush=True)
            elif args.keep == "best-and-current":
                pass
            else:
                print(f"remove trial {ws}", flush=True)
                remove_workspace(api, ws)
        except Exception as error:
            print(f"trial {index} failed: {error}", flush=True)
            if ws != best_workspace:
                try:
                    remove_workspace(api, ws)
                except Exception as cleanup_error:
                    print(f"cleanup {ws} failed: {cleanup_error}", flush=True)

    if best is None:
        raise SystemExit("no successful trial")
    # Keep only the best workspace at the end.
    for name in workspace_names(api):
        if name.startswith("autotune-") and name != best_workspace:
            print(f"final cleanup {name}", flush=True)
            remove_workspace(api, name)
    result = {
        "base_url": args.base_url,
        "csv": str(csv_path),
        "trials": args.trials,
        "best_workspace": best_workspace,
        "best": best,
        "per_algorithm": per_algorithm,
        "records": records,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    output = Path(args.output)
    if not output.is_absolute():
        output = Path(__file__).resolve().parent.parent / output
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {output}", flush=True)
    return result


def main() -> int:
    args = parse_args()
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

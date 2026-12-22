---
title: Hyper-parameter search
description: How the Python workbench derives a search space, the seven strategies, their options, scoring and the trial record.
---

`hyper-search` fits the same algorithm many times with different parameters and
keeps the winner. It is scored on the **validation** split, never on test.

## Request

| Option | Type | Default | Meaning |
|---|---|---|---|
| `action` | string | `run` | `run` or `catalog` |
| `library` / `algorithm` | string | — | any pair from the training catalogue |
| `strategy` | string | `random` | see below |
| `space` | json | — | per-parameter overrides |
| `trials` | integer | 20 | budget of model fits (1…10000) |
| `metric` | string | `balanced_accuracy` | validation metric |
| `options` | json | — | strategy parameters |
| `time_limit_seconds` | integer | 0 | stop between trials, `0` = no limit |
| `seed` / `threads` / `device` | — | — | as in `train` |

`action=catalog` returns the strategies, the algorithm combinations and the
default metric without fitting anything.

## Space derivation

Without overrides, each declared parameter becomes one dimension:

| Parameter shape | Dimension |
|---|---|
| `boolean` | two choices |
| declared `choices` | enumeration |
| integer | `max(min, default/4) … min(max, default*4)` |
| number | `max(min, default/10) … min(max, default*10)` |
| free string (no choices, no numeric bounds) | not searched |

The declared bounds are safety limits (`n_neighbors` up to 1000, `epochs` up to
5000), not a sensible search range; sampling them wholesale would either fail to
fit or run for hours. That is why the default range is centred on the default
value. The console's search-space editor uses the same rule when a parameter is
switched on, so `tol` is not offered as 0…1 or `max_iter` as 1…100000.

Overrides:

```json
{"space": {
  "n_neighbors": {"min": 1, "max": 15, "step": 2},
  "weights": {"choices": ["uniform", "distance"]},
  "learning_rate": {"min": 0.01, "max": 0.3, "log": true}}}
```

- `min`/`max` are required for a numeric override; `step` snaps to a grid, `log`
  samples logarithmically.
- `choices` replaces the dimension with an enumeration.
- Naming a parameter the algorithm does not declare is `kInvalidArgument`, and
  the `detail` lists the searchable names.
- A parameter with no derivable range can still be searched by giving it an
  explicit override.

## Strategies

| Strategy | Mechanism |
|---|---|
| `random` | independent uniform samples — the honest baseline |
| `grid` | Cartesian product, shuffled by seed and truncated to the trial budget |
| `bayesian` | Tree-structured Parzen Estimator: the best quarter of scored trials models one density, the rest another, and the next point maximises their likelihood ratio |
| `annealing` | single-chain simulated annealing, Gaussian neighbourhood inside the unit cube |
| `annealing-multi` | **coupled** simulated annealing: several chains share one acceptance temperature derived from the population's energy spread, so hot chains pull cold ones out of local minima |
| `perpetual-csa` | CSA plus a **perpetual orbit** radius: each chain's proposal radius expands while it stagnates and shrinks when it improves, cycling inside `[radius_min, radius_max]` |
| `quantum-annealing` | a **transverse-field proposal**: each dimension collapses, with probability `p = ½(1 − T/√(T²+Γ²))`, to a mirror jump about the best point seen so far, and otherwise takes the thermal Gaussian step. The field `Γ` decays on its own schedule |

`bayesian` is TPE in the same unit cube. It starts with uniform probes, then splits
completed trials at the best 25 %: those vectors form the *good* density `l(x)`,
the remainder the *bad* density `g(x)`, both Gaussian KDEs with a per-dimension
bandwidth. The next point is the best of a random candidate pool plus local
perturbations around good trials, scored by `l(x)/g(x)`. Until four trials have a
score it keeps sampling uniformly; it has no strategy-specific options.

`perpetual-csa` follows *Perpetual Coupled Simulated Annealing for Continuous
Optimization* (arXiv:1803.01059). The paper has no maintained reference
implementation, so the behaviour is implemented from the described algorithm and
pinned by tests.

`quantum-annealing` is a classical algorithm: the transverse field only shapes the
proposal, so there is no quantum simulation and no speed-up claim. With `gamma = 0`
the field collapses to zero, no extra random number is drawn, and the trajectory is
identical to `annealing` — a property the test suite pins trial by trial.

## Strategy options

| Key | Default | Used by |
|---|---|---|
| `t0` | 0.3 | annealing, CSA — initial temperature |
| `tmin` | 1e-4 | all annealing variants — floor |
| `cooling` | 0.97 | annealing, CSA — multiplicative cooling in `(0, 1]` |
| `chains` | 4 | multi-chain — number of chains (`≥ 1`) |
| `reheat` | 5 | annealing — sweeps without improvement before reheating |
| `coupling` | 0.5 | CSA — strength of the population-derived temperature |
| `radius_min` | 0.05 | `perpetual-csa` |
| `radius_max` | 1.0 | `perpetual-csa` |
| `gamma` | 0.6 | `quantum-annealing` — initial transverse field |
| `gamma_min` | 1e-6 | `quantum-annealing` — field floor; forced to 0 when `gamma` is 0 |
| `tunneling` | 0.85 | `quantum-annealing` — per-sweep field decay in `(0, 1]` |

Options are validated at the entry point: `cooling` outside `(0, 1]`, `chains < 1`
or a non-numeric value is a 400, not a 500 halfway through the budget.

## Budget, failures and retention

- `trials` counts **model fits**. A fit that raises consumes a trial and records
  the error in `history[]`; it does not abort the search.
- `time_limit_seconds` is checked between trials; the best result so far is kept.
- The score is `metric` on `verify`. `log_loss` is minimised, every other metric
  is maximised.
- Only the winner is persisted, with `is_best=true` for its algorithm. It is a
  normal model file, available to `commit`; `infer` accepts it after it is
  committed.
- Every trial is written to the workspace database with parameters, score,
  duration and produced model hash.

## Response

```json
{"stage":"searched","strategy":"perpetual-csa","metric":"balanced_accuracy",
 "trials":12,"space":{"dimensions":[{"name":"learning_rate","kind":"float",
                                    "min":0.01,"max":0.3,"log":true}]},
 "best":{"trial":7,"score":0.83,"params":{"learning_rate":0.04}},
 "model":{"hash":"…","library":"lightgbm","algorithm":"gbdt",
          "params":{"learning_rate":0.04},"metrics":{"…":"…"},"is_best":true},
 "history":[{"trial":0,"score":0.71,"params":{"…":"…"},"error":null}],
 "text":"…"}
```

The full trace is also readable later:

```text
GET /v1/workspaces/demo/search?job_id=20261020T101530-hyper-search-ab12
```

## Reproducibility

Given the same seed, strategy, space and trial budget, the sequence of sampled
parameters is identical. The models themselves follow the training
reproducibility rules (same data + parameters + seed → same hash on the same
build), so a search can be replayed to the trial rather than only to the winner.

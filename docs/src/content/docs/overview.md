---
title: Overview
description: The packages of the FakeDream repository, how they fit together, and which page documents each of them.
---

FakeDream is a single-machine machine-learning workbench. The Python host does the
work — import a dataset, preprocess it with Python, train and search, commit a model,
run inference — and exposes all of it over a loopback HTTP API. Two TypeScript
clients talk to that API: a reusable SDK and a small web console.

```text
web console / scripts
        │
        ├── simple-web/   React console (HTTP)
        └── sdk/          fakedream-sdk: the only client entry point
                    │ HTTP (127.0.0.1)
                    ▼
              python/  the host: preprocess → train → search → commit → infer
                    │
              contract/  commands, errors, capabilities, model envelope, Python
```

## Packages

| Path | What it is | Language | Starts at |
|---|---|---|---|
| `python/` | The `fakedream` host: preprocessing, training, hyper-parameter search, commit and inference, served over HTTP | Python 3.11+ | [Overview](/python/) |
| `sdk/` | `fakedream-sdk`, the typed TypeScript client every application imports | TypeScript | [Overview](/sdk/) |
| `simple-web/` | The web console: a thin React UI over the SDK | TypeScript / React | [Web console](/clients/simple-web/) |
| `contract/` | The single copy of everything the host and its clients must agree on: commands, errors, capabilities, the model envelope, the Python prelude and fixtures | JSON / Python / Python | This page |
| `docs/` | This site: Astro Starlight, its own npm project | Markdown / MDX | — |

Each package keeps its own tests and its own gate script. There is no shared
build: Python is installed from `python/requirements.txt`, and each TypeScript
package has its own `npm run verify`.

## One implementation, one contract

`contract/` is the specification, and `python/` is the implementation. The two are
compared, not duplicated:

| Document | Written by | Checked against |
|---|---|---|
| `commands.json` | hand-maintained | the live `GET /v1/commands` and the command fixtures |
| `errors.json` | hand-maintained | the `ErrorCode` enum in `python/fakedream/errors.py` |
| `capabilities.schema.json` | hand-maintained | the document returned by `GET /v1/capabilities` |
| `model-envelope.schema.json` | hand-maintained | every model the host writes |
| `fd-tab.schema.json`, `python/` | hand-maintained | the preprocessing boundary and the built-in steps |

`contract/tests/test_conformance.py` starts the real host on an ephemeral port
and replays `contract/fixtures/` against it; `test_contract.py` pins the error
numbers to the enum. A change that edits only one side fails a test rather than
drifting silently.

## Repository-level files

| Path | Role |
|---|---|
| `scripts/test_quality.py` | Repository-wide test/source ratio, assertion and duplication gate |
| `scripts/hygiene.py` | Ignore rules, clean tree, size and generated-file checks |
| `scripts/privacy_scan.py` | No absolute personal paths or contact details in tracked files |
| `scripts/mutation_probe.py` | Single-point mutation probe for a package's suite |
| `third_party/vendor/wheels/` | The one committed wheel (`pandas`), so an offline machine can install the Python host |
| `.venv/` | The single Python environment, not tracked |
| `docs/` | This site |

## Deliberate layout decisions

- `python/` is a standalone distribution. Nothing else imports it, and it does not
  import anything else from the repository.
- `sdk/` is the only client entry point. `simple-web/` imports the SDK, never
  `fetch` directly, so the wire format is described in exactly one place.
- `contract/` carries no executable logic beyond the Python subset linter and the
  schema validator; it is data plus the tests that compare it to the host.
- Every gate lives in the package it measures. The root scripts only aggregate:
  they never lower a package's threshold.

## How this documentation is organised

| Section | Contents |
|---|---|
| **Start here** | Repository map, the Python-only architecture, the Python runtime, the build commands, the gates and a troubleshooting index |
| **Python workbench** | Install, CLI, commands, preprocessing sandbox, training backends, search and inference |
| **Clients** | The TypeScript SDK — client options, every resource method, the command channel, events, error types — and the web console |

Reference pages name the exact file or endpoint they document, so a change in the
code can be traced back to the page that has to change with it.

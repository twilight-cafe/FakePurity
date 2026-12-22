# Quality gates

Every package owns its thresholds. `scripts/verify.ps1` only calls the package
scripts in order; the repository-wide gate is `scripts/test_quality.py`.

| Package | Line coverage | Test / source ratio | Gate scripts |
|---|---|---|---|
| `libs/mamba` | 100% (3,906 lines) | 1.08x | `scripts/coverage.py`, `scripts/test_stats.py` |
| `libs/xlstm` | 100% (2,053 lines) | 1.40x | `scripts/coverage.py`, `scripts/test_ratio.py` |
| `backend/` | 100% (13,976 lines) | 0.98x | `scripts/coverage.py`, `scripts/test_ratio.py` |
| `python/` | 100% (6,448 statements) | 1.16x | `run_coverage.py`, `scripts/check_test_ratio.py` |
| `browser/` | 100% statements, lines, functions | 2.14x | `npm run verify` |
| `sdk/` | 100% statements, lines, functions | 2.18x | `npm run verify` |

The numbers are from the 2.0.0 release run.  The scripts print the authoritative
values; this table explains what they mean.

## Accepted ratio exception

The 2.0x test/source floor is met by `browser/` and `sdk/`.  `backend/` and
`python/` carry a large handwritten suite already (17,126 and 12,732 effective
lines) but sit below the floor.  Reaching 2.0x there would need about 27,000 more
effective test lines, and the repository forbids generated corpora and padded
lines, so the shortfall is recorded rather than closed artificially.

`scripts/test_quality.py --enforce --ignore-ratio` is therefore what
`verify.ps1` runs: the ratio line is excluded, and every other check — assertion
density, duplicate bodies, 8-gram similarity, zero-assertion cases, support
share — is still enforced.  `--enforce` without `--ignore-ratio` reproduces the
full gate for anyone who wants to see it.

## Package ratios in detail

The per-package scripts keep their own ratchet: `scripts/test_stats.py` for
mamba, `scripts/test_ratio.py` for xlstm and backend,
`scripts/check_test_ratio.py` for Python, and
`browser/scripts/check-test-ratio.mjs` / `sdk/scripts/check-test-ratio.mjs` for
the TypeScript packages.

## Cold start and package size

Measured on 2026-10-25 on the release machine (Windows, Node 24.19, Python 3.13):

| Artifact | Size | Cold start |
|---|---:|---:|
| `backend/fakedream-core.wasm` (wasm32 release) | 8,774,222 B (8.37 MiB) | — |
| `backend/fakedream-core.js` (glue) | 104,854 B | — |
| `sdk/dist` | 331,015 B | 2.6 ms to import |
| `sdk` ESM entry, gzip | 10.15 kB | — |
| `browser/dist` | 407,780 B | 15.1 ms to import |
| `python` package import | — | 4.3 ms |

The wasm figure is the linked core; it is what a browser downloads before the
first request.  The two TypeScript figures are the published `dist/` trees, not
the minified bundle size alone.  The Python figure is `import fakedream` in a
warm interpreter pool; a fresh interpreter adds its own startup cost.

## What the gates do not prove

Line coverage says a line ran, not that its result was checked.  The suites
compensate with oracle-based tests rather than snapshot tests:

- **Gradients** are checked against finite differences and against independent
  double-precision reference implementations.
- **Parity** is checked row by row between the Python host and the wasm host on
  the same inputs.
- **GPU kernels** are compared with an independent CPU implementation at 1e-4,
  and the CPU path is the reference, not a GPU-to-GPU comparison.
- **Invariants** are stated and tested directly: causality, determinism for a
  fixed seed, "step equals full-sequence forward", clipping bounds the norm.
- **Failure paths** are exercised: corrupt checkpoints, truncated files,
  non-finite losses, out-of-range ids, a missing GPU adapter, a lost device.

A new guard test is expected to fail when the thing it guards is broken; if
breaking the implementation leaves the test green, the test is not finished.

## Run everything

```powershell
./scripts/verify.ps1                 # build + ctest + coverage + ratios + hygiene
./scripts/verify.ps1 -SkipBuild      # reuse existing build trees
./scripts/verify.ps1 -SkipPython     # skip the slow workbench suite
./scripts/verify.ps1 -SkipSdk        # skip the SDK and the browser host
./scripts/verify.ps1 -SkipCoverage   # tests and ratios only
```

Order matters: a package's tests must pass before its coverage is measured, and
repository hygiene runs last so it sees whatever the gates left behind.

## Run one package

```powershell
# mamba / xlstm
cd libs/mamba
python scripts/coverage.py --build-dir <abs>/build/windows-clangcl-coverage/libs/mamba
python scripts/test_stats.py

# backend
python backend/scripts/coverage.py --build-dir <abs>/build/windows-clangcl-coverage --llvm-bin "C:/Program Files/LLVM/bin"
python backend/scripts/test_ratio.py

# Python workbench
cd python
../.venv/Scripts/python.exe scripts/run_coverage.py --jobs 8
../.venv/Scripts/python.exe scripts/check_test_ratio.py

# browser host / SDK
cd browser && npm run verify
cd sdk && npm run verify
```

## How the ratio is counted

- Blank lines and comment-only lines do not count on either side.
- Only hand-written test code counts.  `tests/generated/`, `tests/matrix/` and
  `tests/support/fixtures/generated/` are not part of the tree.
- `scripts/test_quality.py` also checks assertions per case, duplicate bodies and
  8-gram similarity, so the ratio cannot be met by padding.
- Parametrised rows count once each; a table with a thousand rows is a thousand
  cases with the same assertion density.

## Repository hygiene

`verify.ps1` finishes with the two-direction check:

```bash
git ls-files -ci --exclude-standard    # must print nothing
git status --short                     # only intended changes
```

`libs/xlstm/scripts/check_privacy.py` rejects absolute user paths, mail addresses
and phone-like digit runs in tracked files.

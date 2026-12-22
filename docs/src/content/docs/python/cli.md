---
title: CLI and configuration
description: python -m fakedream — flags, the configuration stack, settings, exit codes, locking and logging.
---

The Python package has no sub-commands. It starts the HTTP server and stays in
the foreground; every capability is a route or a command.

```bash
cd python
../.venv/Scripts/python.exe -m fakedream --port 8899 --data-root ../fd_data
```

`pyproject.toml` also installs a console script, so an installed copy can be
started as `fakedream`.

## Flags

```text
usage: fakedream [options]

  -H, --host <address>      listen address (127.0.0.1, ::1 or localhost)
  -p, --port <number>       listen port; 0 lets the system choose (default 8899)
  -t, --threads <number>    connection threads (default 4; one is reserved for events)
      --static-root <path>  directory served under / when no API route matches
  -a, --access-log          log every request
      --print               print the effective settings as JSON and exit
      --data-root <path>    where fd_data lives (default: next to the package)
      --config <path>       configuration file (must already exist)
      --log-level <level>   trace|debug|info|warning|error|critical|off
      --no-log-file         do not write logs/fakedream.log
      --serve-for <ms>      stop after this many milliseconds
  -h, --help                show this help and exit
  -v, --version             show the version and exit
```

`--config` must point at an existing file; the *default* path may be absent, in
which case only defaults and the environment apply. `--port 0` plus the startup
banner is the reliable way to get a free port in a test.

Passing a sub-command is rejected with the alternative spelled out:

```text
error: unexpected argument 'serve'; this build has no commands - start the server and use the HTTP API
```

## Configuration stack

```text
defaults → configuration file → FAKEDREAM_* environment → command line
```

The default file is `<data-root>/config/fakedream.json`. Unknown keys in the file
are rejected, not ignored; values are coerced and range-checked by the settings
table. Environment names are mechanical: `server.port` → `FAKEDREAM_SERVER_PORT`.

| Key | Default | Meaning |
|---|---|---|
| `logging.level` | `info` | `trace`…`off` |
| `logging.console` | `true` | echo to stderr |
| `logging.file` | `true` | append to `logs/fakedream.log` |
| `logging.max_file_bytes` | 10 MiB | rotate above this size |
| `logging.max_files` | 5 | rotated files kept |
| `server.host` | `127.0.0.1` | listen address, loopback only |
| `server.port` | `8899` | listen port, `0` picks one |
| `server.worker_threads` | `4` | connection threads; one reserved for events |
| `server.static_root` | empty | directory served under `/` |
| `server.events_enabled` | `true` | wire the NDJSON event stream |
| `server.heartbeat_seconds` | `15` | idle keep-alive on `/v1/events` |
| `tool.threads` | `0` | compute threads, `0` = CPU cores |
| `tool.log_ring_size` | `200` | events replayed to a new subscriber |
| `train.device` | `auto` | torch device: `auto`, `cpu`, `cuda` |
| `sandbox.timeout_seconds` | `60` | wall clock for one user script |
| `data_root` | empty | data root; the flag and the environment win |

`config` reports `source` per entry (`default`, `file`, `environment`,
`command-line`), which is the quickest way to answer "why is this value what it
is".

## Startup banner

```json
{"event":"ready","host":"127.0.0.1","port":8899,"data_root":"…/fd_data","pid":1234,"version":"1.0.0"}
```

One line on stdout, flushed before the server accepts connections, so a test can
read it and start sending requests immediately.

## `--print`

Prints the effective configuration as JSON and exits 0 without binding a port:

```json
{
  "host": "127.0.0.1", "port": 8899, "threads": 4,
  "data_root": "…/fd_data", "static_root": "",
  "config_file": "…/fd_data/config/fakedream.json",
  "version": "1.0.0", "build": "Release",
  "settings": { "logging.level": "info", "…": "…" }
}
```

## Locking

`fd_data/fakedream.lock` is acquired before any workspace is touched
(`msvcrt.locking` on Windows, `fcntl.flock` elsewhere). A second process exits
immediately:

```text
error: another fakedream already owns D:/…/fd_data
```

Exit code 3. Two servers on different data roots are fine.

## Logging

- Process log: stderr (if `logging.console`) and `logs/fakedream.log`, rotated by
  size with `logging.max_files` old files kept.
- Per-job log: `log/<job-id>.ndjson`, one JSON event per line, independent of
  `--log-level` and of `--no-log-file`.
- `-a` adds one access-log line per request.

## Exit codes

| Code | When |
|---:|---|
| 0 | clean shutdown, `--help`, `--version`, `--print` |
| 2 | usage error: unknown flag, invalid value, non-loopback host, empty listen address |
| 3 | conflict: the data root is locked, or a workspace name already exists during startup |
| 4 | I/O failure while creating the data root or the log |
| 5 | internal failure |
| 6 | cancelled |

The codes come from the same `ErrorCode` enum the HTTP API uses
(`number == 0 → 0`, `1000/1003 → 2`, `1001/1002 → 3`, `1004/1005 → 4`,
`2xxx → 5`, cancellation `→ 6`), so a shell script and an HTTP client map
failures the same way.

## Linux notes

Paths use `pathlib`; the process lock swaps `msvcrt` for `fcntl`; the script
sandbox uses `sys.executable`; there are no shell calls. The commands are the
same as on Windows. The development machine had no Linux toolchain, so the Linux
path is covered by platform-branch unit tests rather than a real run.

## Next

- [Commands](/python/commands/) — the eleven commands.
- [Preprocessing and scripts](/python/preprocessing/) — the pipeline and the
  sandbox.
- [Architecture](/architecture/) — how the host, the contract and the clients fit together.

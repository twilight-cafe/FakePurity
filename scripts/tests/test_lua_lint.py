"""Tests for scripts/lua_lint.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

from lua_lint import main  # noqa: E402

CLEAN = """function run(ctx, df)
  return df
end
"""

BANNED = """function run(ctx, df)
  print("debug")
  return df
"""


def write(tmp_path: Path, name: str, body: str) -> Path:
    target = tmp_path / name
    target.write_text(body, encoding="utf-8")
    return target


def test_a_clean_script_exits_zero(tmp_path: Path) -> None:
    script = write(tmp_path, "clean.lua", CLEAN)
    assert main([str(script)]) == 0


def test_a_banned_global_is_printed_with_a_position(tmp_path: Path, capsys) -> None:
    script = write(tmp_path, "banned.lua", BANNED)
    assert main([str(script)]) == 1
    output = capsys.readouterr().out
    assert "banned.lua:2:" in output
    assert "R1" in output
    assert "'print'" in output


def test_json_mode_lists_the_errors(tmp_path: Path, capsys) -> None:
    script = write(tmp_path, "banned.lua", BANNED)
    assert main([str(script), "--json"]) == 1
    document = json.loads(capsys.readouterr().out)
    assert len(document["files"]) == 1
    assert document["files"][0]["path"].endswith("banned.lua")
    assert document["files"][0]["errors"][0]["rule"] == "R1"


def test_several_files_report_each_one(tmp_path: Path, capsys) -> None:
    clean = write(tmp_path, "clean.lua", CLEAN)
    broken = write(tmp_path, "broken.lua", "function other(ctx, df) return df end\n")
    assert main([str(clean), str(broken), "--json"]) == 1
    document = json.loads(capsys.readouterr().out)
    assert len(document["files"]) == 2
    assert document["files"][0]["errors"] == []
    assert [error["rule"] for error in document["files"][1]["errors"]] == ["R4"]


def test_a_custom_entry_name_is_honoured(tmp_path: Path) -> None:
    script = write(tmp_path, "transform.lua", "function transform(ctx, df) return df end\n")
    assert main([str(script), "--entry", "transform"]) == 0
    assert main([str(script)]) == 1


def test_an_unreadable_subset_reports_a_tool_error(tmp_path: Path, capsys) -> None:
    script = write(tmp_path, "clean.lua", CLEAN)
    assert main([str(script), "--subset-file", str(tmp_path / "absent.json")]) == 2
    captured = capsys.readouterr()
    assert "cannot read" in captured.err


def test_a_malformed_subset_reports_a_tool_error(tmp_path: Path, capsys) -> None:
    script = write(tmp_path, "clean.lua", CLEAN)
    subset_file = write(tmp_path, "subset.json", "{")
    assert main([str(script), "--subset-file", str(subset_file)]) == 2
    assert "invalid JSON" in capsys.readouterr().err

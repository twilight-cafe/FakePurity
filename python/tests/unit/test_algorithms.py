"""Tests for the algorithm availability registry."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fakedream import algorithms  # noqa: E402


class FakeModule:
    def __init__(self, version: str) -> None:
        self.__version__ = version


def importer_for(mapping: dict[str, object]):
    def importer(name: str):
        value = mapping[name]
        if isinstance(value, Exception):
            raise value
        return value

    return importer


def test_version_tuple_reads_the_leading_numbers() -> None:
    assert algorithms._version_tuple("4.7.0") == (4, 7, 0)
    assert algorithms._version_tuple("2.6.0+cu124") == (2, 6, 0)
    assert algorithms._version_tuple("1.2rc3") == (1, 2)
    assert algorithms._version_tuple("abc") == ()
    assert algorithms._version_tuple("3") == (3,)


def test_a_missing_package_is_reported_separately() -> None:
    result = algorithms.probe(
        "lightgbm", importer_for({"lightgbm": ModuleNotFoundError("no lightgbm")})
    )
    assert result.available is False
    assert result.reason == "missing-package"
    assert "no lightgbm" in result.detail


def test_a_broken_import_is_not_called_missing() -> None:
    result = algorithms.probe(
        "xgboost", importer_for({"xgboost": RuntimeError("bad wheel")})
    )
    assert result.available is False
    assert result.reason == "import-error"
    assert "bad wheel" in result.detail


def test_the_pinned_versions_are_accepted() -> None:
    mapping = {
        "lightgbm": FakeModule("4.7.0"),
        "xgboost": FakeModule("3.4.1"),
        "sklearn": FakeModule("1.6.1"),
        "torch": FakeModule("2.6.0+cu124"),
    }
    results = algorithms.probe_all(importer=importer_for(mapping))
    assert set(results) == {"sklearn", "lightgbm", "xgboost", "torch"}
    assert all(item.available for item in results.values())
    assert results["torch"].version == "2.6.0+cu124"


def test_an_exact_pin_rejects_another_version() -> None:
    lightgbm = algorithms.probe(
        "lightgbm", importer_for({"lightgbm": FakeModule("4.6.0")})
    )
    xgboost = algorithms.probe(
        "xgboost", importer_for({"xgboost": FakeModule("3.5.0")})
    )
    assert lightgbm.available is False
    assert lightgbm.reason == "version-mismatch"
    assert "need 4.7.0" in lightgbm.detail
    assert xgboost.available is False
    assert "found 3.5.0" in xgboost.detail


def test_a_minimum_version_rejects_an_older_library() -> None:
    sklearn = algorithms.probe(
        "sklearn", importer_for({"sklearn": FakeModule("1.5.2")})
    )
    torch = algorithms.probe("torch", importer_for({"torch": FakeModule("2.5.1")}))
    assert sklearn.reason == "version-mismatch"
    assert "1.6 or newer" in sklearn.detail
    assert torch.available is False
    assert torch.version == "2.5.1"


def test_a_version_without_digits_counts_as_too_old() -> None:
    result = algorithms.probe(
        "sklearn", importer_for({"sklearn": FakeModule("unknown")})
    )
    assert result.available is False
    assert "found unknown" in result.detail
    assert result.version == "unknown"


def test_a_module_without_a_version_uses_the_empty_string() -> None:
    class Bare:
        pass

    result = algorithms.probe("torch", importer_for({"torch": Bare()}))
    assert result.available is False
    assert result.version == ""
    assert "need 2.6 or newer" in result.detail


def test_an_unknown_library_is_reported_by_name() -> None:
    result = algorithms.probe("catboost")
    assert result.available is False
    assert result.reason == "unknown-library"
    assert "'catboost'" in result.detail


def test_available_libraries_follows_the_registry_order() -> None:
    mapping = {
        "sklearn": FakeModule("1.7.0"),
        "lightgbm": FakeModule("4.7.0"),
        "xgboost": ModuleNotFoundError("absent"),
        "torch": FakeModule("2.4.0"),
    }
    results = algorithms.probe_all(importer=importer_for(mapping))
    assert algorithms.available_libraries(results) == ["sklearn", "lightgbm"]
    assert algorithms.available_libraries(
        {
            "z": algorithms.Availability("z", True),
            "a": algorithms.Availability("a", False),
        }
    ) == ["z"]


def test_probe_all_can_be_restricted_to_a_list() -> None:
    mapping = {"lightgbm": FakeModule("4.7.0")}
    results = algorithms.probe_all(["lightgbm"], importer_for(mapping))
    assert list(results) == ["lightgbm"]
    assert results["lightgbm"].available is True


def test_available_libraries_without_a_probe_result_uses_the_real_imports() -> None:
    names = algorithms.available_libraries()
    assert isinstance(names, list)
    assert set(names) <= set(algorithms.REQUIREMENTS)


def test_is_available_answers_yes_and_no() -> None:
    yes = importer_for({"lightgbm": FakeModule("4.7.0")})
    no = importer_for({"lightgbm": FakeModule("4.5.9")})
    assert algorithms.is_available("lightgbm", yes) is True
    assert algorithms.is_available("lightgbm", no) is False
    assert algorithms.is_available("catboost") is False

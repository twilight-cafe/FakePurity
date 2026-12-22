"""Capabilities: the document must be derived from the implementation."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from contract.tools.schema import load, validate  # noqa: E402

from fakedream import VERSION, capabilities  # noqa: E402
from fakedream.train import ALGORITHMS  # noqa: E402

CONTRACT = ROOT / "contract"


def test_document_matches_the_contract_schema() -> None:
    document = capabilities.capabilities_document()
    validate(document, load(CONTRACT / "capabilities.schema.json"))
    assert document["host"] == "python"
    assert document["version"] == VERSION


def test_every_trainer_algorithm_is_declared_once() -> None:
    document = capabilities.capabilities_document()
    identifiers = [entry["id"] for entry in document["algorithms"]]
    assert len(identifiers) == len(set(identifiers))
    assert len(identifiers) == len(ALGORITHMS)
    assert set(identifiers) == {f"{spec.library}/{spec.name}" for spec in ALGORITHMS}


def test_preprocessing_describes_the_python_runtime() -> None:
    preprocessing = capabilities.capabilities_document()["preprocessing"]
    assert preprocessing["language"] == "python"
    assert preprocessing["runtime"] == "cpython"
    assert preprocessing["runtime_version"].startswith("3.")
    assert preprocessing["engine"].startswith("pandas/")
    assert preprocessing["sandbox"] == "fd-python/1"
    assert preprocessing["limits"]["script_seconds"] == 60
    assert preprocessing["limits"]["script_max_rows"] == 200_000


def test_devices_and_storage_are_explicit() -> None:
    document = capabilities.capabilities_document()
    assert document["devices"]["cpu"] is True
    assert isinstance(document["devices"]["cuda"], bool)
    assert document["storage"] == {"engine": "sqlite", "persistence": "filesystem"}
    assert document["limits"]["window"] == 10000


def test_cuda_availability_marks_device_aware_algorithms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(capabilities, "_cuda_available", lambda: True)
    document = capabilities.capabilities_document()
    aware = [entry for entry in document["algorithms"] if entry["gpu"]]
    assert aware
    assert all("cuda" in entry["devices"] for entry in aware)
    assert document["devices"]["cuda"] is True


def test_cuda_probe_survives_a_missing_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    assert capabilities._cuda_available() is False


def test_cuda_probe_survives_a_broken_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    class Broken:
        class cuda:
            @staticmethod
            def is_available() -> bool:
                raise RuntimeError("driver crashed")

    monkeypatch.setitem(sys.modules, "torch", Broken)
    assert capabilities._cuda_available() is False


def test_cuda_probe_reads_the_device_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    class Working:
        class cuda:
            @staticmethod
            def is_available() -> bool:
                return True

    monkeypatch.setitem(sys.modules, "torch", Working)
    assert capabilities._cuda_available() is True


def test_an_unavailable_library_is_not_promised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fakedream.algorithms import Availability

    monkeypatch.setattr(capabilities, "_cuda_available", lambda: True)
    fake = {
        "sklearn": Availability("sklearn", False, reason="missing-package"),
        "lightgbm": Availability("lightgbm", True, version="4.7.0"),
        "xgboost": Availability("xgboost", True, version="3.4.1"),
        "torch": Availability("torch", True, version="2.6.0"),
    }
    document = capabilities.capabilities_document(fake)
    entries = {entry["library"]: entry for entry in document["algorithms"]}
    assert entries["sklearn"]["train"] is False
    assert entries["sklearn"]["predict"] is False
    assert entries["sklearn"]["gpu"] is False
    assert entries["lightgbm"]["train"] is True
    assert all(entry["train"] for entry in document["algorithms"] if entry["library"] != "sklearn")


def test_an_absent_probe_is_treated_as_unavailable() -> None:
    document = capabilities.capabilities_document({})
    assert document["algorithms"]
    assert all(entry["train"] is False for entry in document["algorithms"])
    assert all(entry["devices"] == ["cpu"] for entry in document["algorithms"])

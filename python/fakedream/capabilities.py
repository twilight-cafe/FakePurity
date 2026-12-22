"""The Python host's capabilities document.

Everything here is read from the implementation, not copied from a table: the
algorithm list is the trainer's registry, the preprocessing block is the Python
runtime's metadata, and the model format is the envelope constant.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from . import VERSION
from .algorithms import Availability, probe_all
from .preprocess.py_engine import runtime_metadata
from .train import ALGORITHMS
from .train.envelope import FORMAT


def _cuda_available() -> bool:
    try:
        import torch
    except Exception:  # pragma: no cover - torch is optional at import time
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover - a broken driver is not a capability
        return False


def capabilities_document(
    availability: Optional[Mapping[str, Availability]] = None,
) -> dict[str, Any]:
    cuda = _cuda_available()
    resolved = probe_all() if availability is None else availability
    algorithms = []
    for spec in ALGORITHMS:
        ready = resolved.get(spec.library)
        available = bool(ready is not None and ready.available)
        algorithms.append(
            {
                "id": f"{spec.library}/{spec.name}",
                "library": spec.library,
                "algorithm": spec.name,
                "devices": ["cpu", "cuda"] if spec.device_aware and cuda and available else ["cpu"],
                "gpu": bool(spec.device_aware and cuda and available),
                "train": available,
                "predict": available,
            }
        )
    return {
        "host": "python",
        "version": VERSION,
        "model_format": FORMAT,
        "algorithms": algorithms,
        "preprocessing": runtime_metadata(),
        "devices": {"cpu": True, "cuda": cuda},
        "storage": {"engine": "sqlite", "persistence": "filesystem"},
        "limits": {"max_rows": 0, "window": 10000, "script_seconds": 60},
    }

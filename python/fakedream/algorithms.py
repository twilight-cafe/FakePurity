"""Availability probing for the third-party training libraries.

The capability document must never promise a trainer that cannot be imported.
This module owns the one mapping from a library name to the module, the pinned
version and the reason an import failed, so the API, the CLI and the tests read
the same answer.

The mapping is deliberately small: only the four libraries the adapters know are
listed, and a library that is not listed is reported as unknown rather than
guessed.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Optional


@dataclass(frozen=True)
class Requirement:
    """How to find and validate one library."""

    module: str
    minimum: Optional[tuple[int, int]] = None
    exact: Optional[str] = None


@dataclass(frozen=True)
class Availability:
    """The probe result for one library."""

    library: str
    available: bool
    version: str = ""
    reason: str = ""
    detail: str = ""


REQUIREMENTS: dict[str, Requirement] = {
    "sklearn": Requirement("sklearn", minimum=(1, 6)),
    "lightgbm": Requirement("lightgbm", exact="4.7.0"),
    "xgboost": Requirement("xgboost", exact="3.4.1"),
    "torch": Requirement("torch", minimum=(2, 6)),
}

Importer = Callable[[str], object]


def _version_tuple(version: str) -> tuple[int, ...]:
    """The leading numeric components of a version string.

    ``4.7.0``, ``3.4.1`` and ``2.6.0+cu124`` all become tuples; a string that
    starts with something that is not a number yields an empty tuple.
    """

    parts: list[int] = []
    for piece in version.split("."):
        digits = ""
        for character in piece:
            if character.isdigit():
                digits += character
            else:
                break
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def probe(
    library: str,
    importer: Importer = importlib.import_module,
) -> Availability:
    """Import one library and compare its version with the pin."""

    requirement = REQUIREMENTS.get(library)
    if requirement is None:
        return Availability(
            library,
            False,
            reason="unknown-library",
            detail=f"'{library}' is not a library this host knows",
        )
    try:
        module = importer(requirement.module)
    except ModuleNotFoundError as error:
        return Availability(
            library,
            False,
            reason="missing-package",
            detail=str(error) or requirement.module,
        )
    except Exception as error:  # the import itself is broken, not just absent
        return Availability(library, False, reason="import-error", detail=str(error))
    version = str(getattr(module, "__version__", ""))
    if requirement.exact is not None and version != requirement.exact:
        return Availability(
            library,
            False,
            version=version,
            reason="version-mismatch",
            detail=f"need {requirement.exact}, found {version or 'an unknown version'}",
        )
    if requirement.minimum is not None:
        found = _version_tuple(version)
        if found[:2] < requirement.minimum:
            return Availability(
                library,
                False,
                version=version,
                reason="version-mismatch",
                detail=(
                    f"need {requirement.minimum[0]}.{requirement.minimum[1]} or newer, "
                    f"found {version or 'an unknown version'}"
                ),
            )
    return Availability(library, True, version=version)


def probe_all(
    libraries: Optional[Iterable[str]] = None,
    importer: Importer = importlib.import_module,
) -> dict[str, Availability]:
    """Probe every library once; an explicit list keeps the order stable."""

    names = list(libraries) if libraries is not None else list(REQUIREMENTS)
    return {name: probe(name, importer) for name in names}


def available_libraries(
    results: Optional[Mapping[str, Availability]] = None,
) -> list[str]:
    """The libraries whose probe succeeded, in registry order."""

    resolved = results if results is not None else probe_all()
    return [name for name, item in resolved.items() if item.available]


def is_available(library: str, importer: Importer = importlib.import_module) -> bool:
    return probe(library, importer).available

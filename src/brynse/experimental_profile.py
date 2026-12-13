"""Explicit, session-local opt-in for research features. Never read the environment."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal

OwnershipMode = Literal["legacy", "membership"]
_FLAGS = frozenset(
    {
        "BRYNSE_RECURRENCE_SHADOW",
        "BRYNSE_MEMBERSHIP_SHADOW",
        "BRYNSE_UNCERTAIN_PAD",
        "BRYNSE_REFINED_PAD",
        "BRYNSE_STATION_PAIR_PUBLICATION",
        "BRYNSE_BOUNDARY_SHADOW",
        "BRYNSE_BOUNDARY_AUTHORITY",
        "BRYNSE_HARD_CUT_AUTHORITY",
        "BRYNSE_SPECTRAL_AUTHORITY",
        "BRYNSE_LONG_CUT_AUTHORITY",
        "BRYNSE_SPECTRAL_REFINEMENT",
        "BRYNSE_DISPLACED_EXCLUSION_AUTHORITY",
        "BRYNSE_SEPARATE_CUT_EXPERIMENT",
        "BRYNSE_MULTISCALE_AUTHORITY",
        "BRYNSE_ABSTENTION_AUTHORITY",
        "BRYNSE_RECURRENCE_AUTHORITY",
    }
)
_PATHS = frozenset({"BRYNSE_STATION_SHADOW_DIR", "BRYNSE_RECURRENCE_ROOT"})
_DIGESTS = frozenset({"BRYNSE_RECURRENCE_DIGESTS", "BRYNSE_RECURRENCE_APPROVED_DIGESTS"})
_EMPTY: Mapping[str, str] = MappingProxyType({})


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate experimental profile key: {key}")
        result[key] = value
    return result


@dataclass(frozen=True)
class ExperimentalProfile:
    """Immutable explicit configuration. Settings use legacy names only as JSON keys."""

    ownership: OwnershipMode = "legacy"
    settings: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.ownership not in ("legacy", "membership"):
            raise ValueError("invalid experimental ownership mode")
        clean: dict[str, str] = {}
        for key, value in self.settings.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise ValueError("experimental settings must be strings")
            if len(value) > 16384 or "\x00" in value:
                raise ValueError("invalid experimental setting length")
            if key in _FLAGS:
                valid = value in ("0", "1")
            elif key in _PATHS:
                valid = Path(value).is_absolute()
            elif key in _DIGESTS:
                valid = not value or all(
                    len(d) == 64 and all(c in "0123456789abcdef" for c in d)
                    for d in value.split(",")
                )
            elif key == "BRYNSE_RECURRENCE_STATION":
                valid = bool(value.strip()) and len(value) <= 1024
            elif key == "BRYNSE_EXCLUSION_GATE":
                valid = value in ("", "pad")
            elif key == "BRYNSE_BOUNDARY_SETTLE":
                valid = value in ("", "42")
            else:
                raise ValueError(f"unsupported experimental setting: {key}")
            if not valid:
                raise ValueError(f"invalid experimental setting: {key}")
            clean[key] = value
        if self.ownership == "membership" and clean:
            raise ValueError("ownership trial and other experimental settings cannot be combined")
        object.__setattr__(self, "settings", MappingProxyType(clean))

    @classmethod
    def load(cls, path: Path) -> ExperimentalProfile:
        with path.open("rb") as handle:
            raw = handle.read(65537)
        if len(raw) > 65536:
            raise ValueError("experimental profile exceeds 64 KiB")
        value = json.loads(raw, object_pairs_hook=_unique_pairs)
        if not isinstance(value, dict) or set(value) != {"version", "ownership", "settings"}:
            raise ValueError("experimental profile requires version, ownership and settings")
        if type(value["version"]) is not int or value["version"] != 1:
            raise ValueError("unsupported experimental profile version")
        if value["ownership"] not in ("legacy", "membership") or not isinstance(
            value["settings"], dict
        ):
            raise ValueError("invalid experimental profile fields")
        return cls(ownership=value["ownership"], settings=value["settings"])


_ACTIVE: ContextVar[ExperimentalProfile | None] = ContextVar(
    "brynse_experimental_profile", default=None
)


def experimental_settings() -> Mapping[str, str]:
    profile = _ACTIVE.get()
    return _EMPTY if profile is None else profile.settings


@contextmanager
def use_experimental_profile(profile: ExperimentalProfile | None) -> Iterator[None]:
    token = _ACTIVE.set(profile)
    try:
        yield
    finally:
        _ACTIVE.reset(token)

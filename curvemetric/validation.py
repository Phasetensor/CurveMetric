"""Compatibility evidence and tolerance-based curve validation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import date
from math import isfinite
from typing import TYPE_CHECKING

from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from .curve import Curve


@dataclass(frozen=True)
class Conventions:
    valuation_date: str | None = None
    currency: str | None = None
    day_count: str | None = None

    def __post_init__(self) -> None:
        if self.valuation_date is not None:
            date.fromisoformat(self.valuation_date)
        if self.day_count not in (None, "ACT/360", "ACT/365F"):
            raise ValueError("unsupported day count")
        if self.currency is not None and (
            len(self.currency) != 3
            or not self.currency.isalpha()
            or not self.currency.isupper()
        ):
            raise ValueError("expected uppercase three-letter currency")


def convention_checks(reference: Curve, candidate: Curve) -> dict[str, str]:
    result = {}
    for field in fields(Conventions):
        a = getattr(reference.conventions, field.name)
        b = getattr(candidate.conventions, field.name)
        result[field.name] = (
            "UNKNOWN" if None in (a, b) else ("PASS" if a == b else "FAIL")
        )
    return result


def validate(
    reference: Curve,
    candidate: Curve,
    grid: ArrayLike | None,
    tolerances: Mapping[str, float],
) -> dict:
    """Absolute maximum tolerances in discount units or basis points."""
    from .report import compare

    checks = convention_checks(reference, candidate)
    if any(
        k not in ("discount", "zero_bp", "forward_bp") or not isfinite(v) or v < 0
        for k, v in tolerances.items()
    ):
        raise ValueError("invalid comparison tolerance")
    metrics = {}
    if "FAIL" not in checks.values() and grid is not None and tolerances:
        metrics = compare(reference, candidate, grid)["metrics"]
    for key in ("discount", "zero_bp", "forward_bp"):
        if key in tolerances:
            checks[key] = (
                ("PASS" if metrics[key]["max_abs"] <= tolerances[key] else "FAIL")
                if metrics
                else "UNKNOWN"
            )
    if not tolerances:
        checks["thresholds"] = "UNKNOWN"
    verdict = next((v for v in ("FAIL", "UNKNOWN") if v in checks.values()), "PASS")
    return {"verdict": verdict, "checks": checks, "metrics": metrics}

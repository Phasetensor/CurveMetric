"""Convert point-in-time VintageCheck releases into continuous zero-rate pillars."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from typing import TYPE_CHECKING, Any

from .curve import Curve

if TYPE_CHECKING:
    from vintagecheck import VintageIndex


def from_vintage(
    index: VintageIndex,
    pillars: Iterable[tuple[float, str, str]],
    decision_at: str | datetime,
    **curve_options: Any,
) -> tuple[Curve, list[dict]]:
    """Pillars are (time, series, period). Return curve and ordered release evidence."""
    times, rates, evidence = [], [], []
    for time, series, period in pillars:
        release = index.asof(series, period, decision_at)
        if release is None:
            raise ValueError(
                f"no available quote for {series} {period} at {decision_at}"
            )
        times.append(time)
        rates.append(float(release["value"]))
        evidence.append(release)
    return Curve.from_zero_rates(times, rates, **curve_options), evidence

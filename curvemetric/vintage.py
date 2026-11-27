"""Convert point-in-time VintageCheck releases into continuous zero-rate pillars."""

from .curve import Curve


def from_vintage(index, pillars, decision_at, **curve_options):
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

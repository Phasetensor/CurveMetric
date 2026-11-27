"""Explicit-currency valuation, role-specific risk and illustrative stress."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .analytics import Instrument, rate_risk
from .curve import Curve, vector
from .validation import convention_checks


def deposit(maturity: float, accrual: float, rate: float) -> Instrument:
    """Spot-start deposit, unit principal, simple decimal rate, no payment lag."""
    if (
        not all(np.isfinite([maturity, accrual, rate]))
        or min(maturity, accrual) <= 0
        or 1 + accrual * rate <= 0
    ):
        raise ValueError("invalid deposit")
    return Instrument((maturity,), (1 + rate * accrual,), 1.0)


def quote_risk(
    quotes: ArrayLike,
    calibrate: Callable,
    value: Callable,
    bumps: ArrayLike,
    units: Sequence[str],
) -> list[dict]:
    q, h = vector(quotes, "quotes"), vector(bumps, "bumps")
    if q.shape != h.shape or min(h) <= 0 or len(units) != len(q):
        raise ValueError("one positive bump and unit per quote required")
    result = []
    for i, unit in enumerate(units):
        if unit not in ("full_price", "decimal_rate", "bp", "discount_factor"):
            raise ValueError("unknown quote unit")
        e = np.zeros_like(q)
        e[i] = h[i]
        slopes = [
            (value(calibrate(q + e * k)) - value(calibrate(q - e * k))) / (2 * h[i] * k)
            for k in (1, 0.5)
        ]
        scale = {"decimal_rate": 1e-4, "bp": 1.0}.get(unit)
        result.append(
            {
                "unit": unit,
                "bump": h[i],
                "derivative": slopes[1],
                "convergence_difference": slopes[1] - slopes[0],
                "signed_pv_change_per_bp": None if scale is None else slopes[1] * scale,
            }
        )
    return result


@dataclass(frozen=True)
class Position:
    name: str
    currency: str
    value: Callable[[Curve, Curve], float]


def multicurve(
    discount: Curve, projection: Curve, collateral: tuple[str | None, str | None]
) -> dict:
    checks = convention_checks(discount, projection)
    first, second = collateral
    checks["collateral"] = (
        "UNKNOWN" if None in collateral else ("PASS" if first == second else "FAIL")
    )
    return {
        "checks": checks,
        "discount_pillars": discount.times,
        "projection_pillars": projection.times,
        "verdict": next(
            (v for v in ("FAIL", "UNKNOWN") if v in checks.values()), "PASS"
        ),
    }


def portfolio(
    positions: Sequence[Position],
    discount: Curve,
    projection: Curve,
    currency: str,
    scenarios: Mapping[str, tuple],
    factors: ArrayLike | None = None,
) -> dict:
    if (
        not positions
        or any(p.currency != currency for p in positions)
        or len({p.name for p in positions}) != len(positions)
    ):
        raise ValueError("nonempty single-currency portfolio and unique names required")
    if (
        any(
            c.conventions.currency not in (currency, None)
            for c in (discount, projection)
        )
        or "FAIL" in convention_checks(discount, projection).values()
    ):
        raise ValueError("curve conventions incompatible with portfolio")
    rows: list[dict] = []
    for p in positions:
        pv = p.value(discount, projection)
        dr = rate_risk(discount, lambda c, p=p: p.value(c, projection))
        pr = rate_risk(projection, lambda c, p=p: p.value(discount, c))
        rows.append({"name": p.name, "pv": pv, "discount": dr, "projection": pr})
    total = sum(r["pv"] for r in rows)
    keys = {
        role: np.sum([r[role]["key_rate_dv01"] for r in rows], axis=0)
        for role in ("discount", "projection")
    }
    return {
        "currency": currency,
        "pv": total,
        "positions": rows,
        "key_rates": keys,
        "parallel_dv01": sum(r[role]["parallel_dv01"] for r in rows for role in keys),
        "factor_pnl_first_order": None
        if factors is None
        else -np.asarray(factors) @ np.r_[keys["discount"], keys["projection"]],
        "scenario_pnl": {
            k: sum(
                p.value(discount.shocked(d), projection.shocked(s)) for p in positions
            )
            - total
            for k, (d, s) in scenarios.items()
        },
    }


def stress_shapes(times: ArrayLike, size_bp: float) -> dict:
    t = vector(times, "times")
    if (
        min(t) <= 0
        or np.any(np.diff(t) <= 0)
        or not np.isfinite(size_bp)
        or size_bp < 0
    ):
        raise ValueError(
            "positive ordered maturities and nonnegative shock magnitude required"
        )
    ramp = (t - t[0]) / (t[-1] - t[0]) if len(t) > 1 else np.zeros(1)
    parallel = np.full_like(t, size_bp)
    twist = size_bp * (2 * ramp - 1)
    return {
        "up": parallel,
        "down": -parallel,
        "steepen": twist,
        "flatten": -twist,
        "short": size_bp * (1 - ramp),
        "long": size_bp * ramp,
        **{f"pillar_{i}": v for i, v in enumerate(size_bp * np.eye(len(t)))},
    }


@dataclass(frozen=True)
class RateInstrument:
    """Year-fraction times, explicit accruals, unit notional. Prices are full."""

    kind: str
    quote: float
    start: float
    payments: tuple[float, ...]
    accruals: tuple[float, ...]
    coupon: float = 0.0

    def __post_init__(self) -> None:
        p, a = vector(self.payments, "payments"), vector(self.accruals, "accruals")
        if self.kind not in ("deposit", "zero", "bond", "fra", "swap"):
            raise ValueError(
                "unsupported instrument; overnight conventions are outside this model"
            )
        if (
            p.shape != a.shape
            or min(a) <= 0
            or not np.isfinite([self.start, self.quote, self.coupon]).all()
            or self.start < 0
            or self.start >= p[0]
            or np.any(np.diff(p) <= 0)
        ):
            raise ValueError("invalid schedule")
        if self.kind in ("deposit", "fra", "zero") and len(p) != 1:
            raise ValueError("single-period instrument required")
        if self.kind in ("deposit", "zero", "bond") and self.start != 0:
            raise ValueError("spot-start instrument required")

    def implied(self, discount: Curve, projection: Curve) -> float:
        p = np.array(self.payments)
        d = discount.discount(p)
        a = np.array(self.accruals)
        if self.kind == "zero":
            return float(d[-1])
        if self.kind == "bond":
            return float(d[-1] + self.coupon * (d @ a))
        if self.kind == "deposit":
            return float((1 / d[-1] - 1) / a[-1])
        starts = np.r_[self.start, p[:-1]]
        growth = projection.discount(starts) / projection.discount(p) - 1
        if self.kind == "fra":
            return float(growth[0] / a[0])
        return float((d @ growth) / (d @ a))


def calibrate_market(
    items: Sequence[RateInstrument], discount: Curve | None = None
) -> Curve:
    """Sequential quote calibration. With external discounting, calibrate FRA/swap projection."""
    from scipy.optimize import brentq

    times: list[float] = []
    discounts: list[float] = []
    for item in items:
        if discount is not None and item.kind not in ("fra", "swap"):
            raise ValueError(
                "external discounting requires a projection-dependent quote"
            )
        times.append(item.payments[-1])

        def residual(log_df: float, item: RateInstrument = item) -> float:
            projection = Curve(times, [*discounts, np.exp(log_df)])
            return item.implied(discount or projection, projection) - item.quote

        discounts.append(float(np.exp(brentq(residual, -100, 100, xtol=1e-14))))
    return Curve(times, discounts)


def cross_curve_sensitivity(
    value: Callable,
    discount: Curve,
    projection: Curve,
    discount_bp: ArrayLike,
    projection_bp: ArrayLike,
    step: float = 1.0,
) -> float:
    """Mixed directional PV derivative for the two specified bp vectors."""
    if not np.isfinite(step) or step <= 0:
        raise ValueError("positive finite difference step required")
    d = np.asarray(discount_bp) * step
    p = np.asarray(projection_bp) * step
    return float(
        (
            value(discount.shocked(d), projection.shocked(p))
            - value(discount.shocked(d), projection.shocked(-p))
            - value(discount.shocked(-d), projection.shocked(p))
            + value(discount.shocked(-d), projection.shocked(-p))
        )
        / (4 * step**2)
    )

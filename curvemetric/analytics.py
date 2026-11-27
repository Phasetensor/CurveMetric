"""Calibration, valuation and risk for deterministic cash-flow schedules."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from .curve import Curve, vector


@dataclass(frozen=True)
class Instrument:
    times: tuple[float, ...]
    amounts: tuple[float, ...]
    price: float


def present_value(curve: Curve, times: ArrayLike, amounts: ArrayLike) -> float:
    t, a = vector(times, "times"), vector(amounts, "amounts")
    if t.shape != a.shape:
        raise ValueError("one amount per payment time required")
    return float(curve.discount(t) @ a)


def bootstrap(
    instruments: Iterable[Instrument],
    tolerance: float = 1e-10,
    *,
    diagnostics: list[dict] | None = None,
) -> Curve:
    """Sequential log-discount solve for positive fixed payments, in maturity order."""
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("positive tolerance required")
    pillars: list[float] = []
    discounts: list[float] = []
    for item in instruments:
        t, a = vector(item.times, "times"), vector(item.amounts, "amounts")
        if (
            t.shape != a.shape
            or np.any(np.diff(t) <= 0)
            or min(t) <= 0
            or min(a) < 0
            or a[-1] <= 0
            or not np.isfinite(item.price)
            or item.price <= 0
            or (pillars and t[-1] <= pillars[-1])
        ):
            raise ValueError("invalid instrument or maturity order")
        pillars.append(t[-1])

        def residual(log_discount, t=t, a=a, price=item.price):
            candidate = Curve(pillars, [*discounts, np.exp(log_discount)])
            return present_value(candidate, t, a) - price

        row: dict = {
            "pillar": float(t[-1]),
            "quote": item.price,
            "unit": "full_price",
            "log_discount_bracket": [-100.0, 100.0],
            "tolerance": tolerance,
        }
        if diagnostics is not None:
            diagnostics.append(row)
        row["endpoint_residuals"] = [residual(-100.0), residual(100.0)]
        try:
            root, result = brentq(residual, -100.0, 100.0, xtol=1e-14, full_output=True)
        except ValueError as exc:
            row.update(status="FAIL", reason=str(exc))
            raise
        error = residual(root)
        row.update(
            iterations=result.iterations,
            calls=result.function_calls,
            residual=error,
            absolute_error=abs(error),
            relative_error=error / item.price,
            status="PASS" if abs(error) <= tolerance else "FAIL",
        )
        if abs(error) > tolerance:
            raise ValueError("repricing tolerance exceeded")
        discounts.append(np.exp(root))
    return Curve(pillars, discounts)


def floating_leg_pv(
    discount: Curve,
    projection: Curve,
    starts: ArrayLike,
    ends: ArrayLike,
    payments: ArrayLike,
    notionals: ArrayLike,
    accruals: ArrayLike,
    spread: float = 0.0,
) -> float:
    """Simple forwards use supplied accruals, then discounted coupons pay at payments."""
    s, e, p, n, a = [
        vector(v, "schedule") for v in (starts, ends, payments, notionals, accruals)
    ]
    if (
        any(v.shape != s.shape for v in (e, p, n, a))
        or np.any(e <= s)
        or np.any(p < e)
        or np.any(a <= 0)
        or not np.isfinite(spread)
    ):
        raise ValueError("invalid floating schedule")
    growth = np.expm1(projection.forward(s, e) * (e - s))
    return present_value(discount, p, n * (growth + spread * a))


def rate_risk(curve: Curve, value: Callable, bump_bp: float = 1.0) -> dict:
    """Central signed PV loss per +1 bp, parallel and by zero-rate pillar."""
    if not np.isfinite(bump_bp) or bump_bp <= 0:
        raise ValueError("positive bump required")

    def dv01(shock):
        return float(
            (value(curve.shocked(-shock)) - value(curve.shocked(shock))) / (2 * bump_bp)
        )

    keys = [dv01(row) for row in np.eye(len(curve.times)) * bump_bp]
    return {"parallel_dv01": dv01(bump_bp), "key_rate_dv01": keys}


def stress(curve: Curve, value: Callable, scenarios: Mapping) -> dict:
    base = float(value(curve))
    return {
        name: float(value(curve.shocked(bp))) - base for name, bp in scenarios.items()
    }


def direct_jacobian(instruments: Iterable[Instrument]) -> NDArray:
    """Direct Jacobian of full prices with respect to pillar discounts."""
    instruments = tuple(instruments)
    curve = bootstrap(instruments)
    knots = np.r_[0.0, curve.times]
    weights = np.eye(len(knots))[:, 1:]
    price_by_log_discount = []
    for item in instruments:
        allocation = np.column_stack(
            [np.interp(item.times, knots, col) for col in weights.T]
        )
        discounted = curve.discount(item.times) * item.amounts
        price_by_log_discount.append(discounted @ allocation)
    return np.asarray(price_by_log_discount) / np.asarray(curve.discounts)


def calibration_jacobian(instruments: Iterable[Instrument]) -> NDArray:
    """Inverse Jacobian of pillar discounts with respect to full prices."""
    direct = direct_jacobian(instruments)
    return np.linalg.solve(direct, np.eye(len(direct)))


def market_quote_sensitivity(
    instruments: Iterable[Instrument], value: Callable, bump: float = 0.0001
) -> NDArray:
    """Central rebootstrap PV derivatives per unit full price, in input quote order."""
    from dataclasses import replace

    quotes = list(instruments)
    if not np.isfinite(bump) or bump <= 0:
        raise ValueError("positive price bump required")
    bootstrap(quotes)
    result = []
    for i, item in enumerate(quotes):

        def shocked_value(change, i=i, item=item):
            bumped = quotes.copy()
            bumped[i] = replace(item, price=item.price + change)
            return value(bootstrap(bumped))

        result.append((shocked_value(bump) - shocked_value(-bump)) / (2 * bump))
    return np.asarray(result)

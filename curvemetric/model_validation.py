"""Deterministic validation evidence for dated curves and cash-flow models."""

from collections.abc import Callable, Mapping
from dataclasses import asdict

import numpy as np
from numpy.typing import ArrayLike

from .analytics import present_value, rate_risk
from .curve import Curve, vector
from .validation import convention_checks


def attribution(a: Curve, b: Curve, times: ArrayLike, amounts: ArrayLike) -> dict:
    if "FAIL" in convention_checks(a, b).values():
        raise ValueError("incompatible curve conventions")
    t, cf = vector(times, "times"), vector(amounts, "amounts")
    base = present_value(a, t, cf)
    by_flow = cf * (b.discount(t) - a.discount(t))
    unique, inverse = np.unique(t, return_inverse=True)
    result = {
        "exact_change": float(by_flow.sum()),
        "cashflow_change": by_flow,
        "maturities": unique,
        "maturity_change": np.bincount(inverse, weights=by_flow),
    }
    if (
        a.times == b.times
        and a.method == b.method
        and a.extrapolation == b.extrapolation
    ):
        dz = (b.zero(a.times) - a.zero(a.times)) * 1e4
        deriv = -np.array(
            rate_risk(a, lambda c: present_value(c, t, cf), 0.01)["key_rate_dv01"]
        )
        node = deriv * dz
        parallel = float(deriv.sum() * dz.mean())
        result.update(
            node_first_order=node,
            parallel=parallel,
            nonparallel=float(node.sum() - parallel),
            nonlinear_residual=float(present_value(b, t, cf) - base - node.sum()),
        )
    return result


def dual_attribution(value: Callable, old: tuple, new: tuple) -> dict:
    a, b = old
    c, d = new
    v0 = value(a, b)
    discount = value(c, b) - v0
    projection = value(a, d) - v0
    total = value(c, d) - v0
    return {
        "discount": discount,
        "projection": projection,
        "interaction": total - discount - projection,
        "total": total,
    }


def snapshot(
    curve: Curve,
    grid: ArrayLike,
    version: str,
    source: str,
    extra: Mapping | None = None,
) -> dict:
    t = vector(grid, "grid")
    if np.any(np.diff(t) <= 0) or not version or not source:
        raise ValueError("ordered grid, version and provenance required")
    series = {
        "discount": curve.discount(t),
        "zero": curve.zero(t),
        "instantaneous": curve.instantaneous_forward(t),
    }
    for name, values in (extra or {}).items():
        if name in series:
            raise ValueError("duplicate series")
        series[name] = vector(np.atleast_1d(values), name)
    return {
        "version": version,
        "source": source,
        "grid": t.tolist(),
        "conventions": asdict(curve.conventions),
        "series": {k: v.tolist() for k, v in series.items()},
    }


def regression(a: dict, b: dict, tolerances: Mapping[str, float]) -> dict:
    if not tolerances or any(not np.isfinite(v) or v < 0 for v in tolerances.values()):
        raise ValueError("finite nonnegative tolerances required")
    checks = {}
    compatible = a["grid"] == b["grid"] and a["conventions"] == b["conventions"]
    for name, tol in tolerances.items():
        x, y = a["series"].get(name), b["series"].get(name)
        error = None
        if compatible and x is not None and y is not None and len(x) == len(y):
            error = float(max(abs(vector(x, name) - vector(y, name))))
        checks[name] = {
            "max_error": error,
            "tolerance": tol,
            "verdict": "UNKNOWN"
            if error is None
            else ("PASS" if error <= tol else "FAIL"),
        }
    verdicts = [c["verdict"] for c in checks.values()]
    return {
        "reference": {k: v for k, v in a.items() if k != "series"},
        "candidate": {k: v for k, v in b.items() if k != "series"},
        "checks": checks,
        "verdict": next((v for v in ("FAIL", "UNKNOWN") if v in verdicts), "PASS"),
    }


def economic_checks(
    curve: Curve,
    grid: ArrayLike,
    tolerance: float = 1e-10,
    nonnegative_forwards: bool = False,
    instruments: tuple = (),
) -> list[dict]:
    t = vector(grid, "grid")
    if (
        min(t) <= 0
        or np.any(np.diff(t) <= 0)
        or not np.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("invalid diagnostic grid or tolerance")
    d = curve.discount(t)
    starts = np.r_[0.0, t[:-1]]
    f = curve.forward(starts, t)
    rows = []

    def add(condition: str, evidence: float, passed: bool, assumption: str) -> None:
        rows.append(
            {
                "condition": condition,
                "evidence": float(evidence),
                "verdict": "PASS" if passed else "FAIL",
                "assumption": assumption,
                "domain": t.tolist(),
                "tolerance": tolerance,
                "limitation": "Evaluated observations only.",
            }
        )

    add(
        "D(0)=1",
        float(curve.discount(0)),
        bool(abs(curve.discount(0) - 1) <= tolerance),
        "unit payoff today",
    )
    add("D(t)>0", min(d), bool(min(d) > 0), "positive discounting functional")
    add(
        "finite D and f",
        np.isfinite(f).sum(),
        bool(np.isfinite(d).all() and np.isfinite(f).all()),
        "finite inputs",
    )
    err = max(abs(d - curve.discount(starts) * np.exp(-f * (t - starts))))
    add(
        "forward accumulation identity",
        err,
        err <= tolerance,
        "continuous interval forwards",
    )
    if nonnegative_forwards:
        add(
            "f>=0",
            min(f),
            min(f) >= -tolerance,
            "user-imposed nonnegative interval rates",
        )
    for instrument in instruments:
        residual = (
            present_value(curve, instrument.times, instrument.amounts)
            - instrument.price
        )
        add(
            "PV equals full price",
            residual,
            abs(residual) <= tolerance,
            "known fixed cash flows",
        )
    return rows

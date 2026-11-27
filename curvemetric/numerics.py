"""Local identifiability, delta-method uncertainty and interpolation evidence."""

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import PPoly

from .analytics import Instrument, bootstrap, calibration_jacobian, direct_jacobian
from .curve import Curve


def matrix(value: ArrayLike) -> NDArray:
    a = np.asarray(value, dtype=float)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all():
        raise ValueError("expected nonempty finite matrix")
    return a


def stability(
    jacobian: ArrayLike,
    parameter_scale: ArrayLike = 1.0,
    quote_scale: ArrayLike = 1.0,
    perturbation: ArrayLike | None = None,
    rtol: float | None = None,
) -> dict:
    j = matrix(jacobian)
    p = np.broadcast_to(np.asarray(parameter_scale, dtype=float), (j.shape[1],))
    q = np.broadcast_to(np.asarray(quote_scale, dtype=float), (j.shape[0],))
    if not all(np.isfinite(a).all() and min(a) > 0 for a in (p, q)):
        raise ValueError("scales must be finite and positive")
    tol = max(j.shape) * np.finfo(float).eps if rtol is None else rtol
    if not np.isfinite(tol) or not 0 <= tol < 1:
        raise ValueError("invalid relative rank cutoff")
    scaled = j * p / q[:, None]
    u, s, vh = np.linalg.svd(scaled, full_matrices=True)
    rank = int(np.sum(s > tol * s[0]))
    raw = np.linalg.svd(j, compute_uv=False)
    result: dict = {
        "rank": rank,
        "singular_values": s,
        "raw_singular_values": raw,
        "relative_cutoff": tol,
        "condition": float(raw[0] / raw[-1])
        if raw[-1] > 0 and len(raw) == j.shape[1]
        else np.inf,
        "scaled_condition": float(s[0] / s[-1]) if rank == j.shape[1] else np.inf,
        "weak_direction": vh[-1],
        "unresolved_directions": vh[rank:],
        "rank_deficient": rank < j.shape[1],
    }
    if perturbation is not None:
        delta = np.asarray(perturbation, dtype=float)
        if delta.shape != q.shape or not np.isfinite(delta).all():
            raise ValueError("invalid quote perturbation")
        step = p * (vh[:rank].T @ ((u[:, :rank].T @ (delta / q)) / s[:rank]))
        result.update(parameter_step=step, unexplained_quote_step=delta - j @ step)
    return result


def covariance(value: ArrayLike) -> NDArray:
    a = matrix(value)
    if a.shape[0] != a.shape[1]:
        raise ValueError("covariance must be square")
    tol = np.finfo(float).eps * len(a) * np.linalg.norm(a, ord=2) * 8
    if np.max(abs(a - a.T)) > tol:
        raise ValueError("covariance is asymmetric")
    eigen, axes = np.linalg.eigh((a + a.T) / 2)
    if min(eigen) < -tol:
        raise ValueError("covariance is indefinite")
    return (axes * np.maximum(eigen, 0)) @ axes.T


def propagate(gradient: ArrayLike, quote_covariance: ArrayLike) -> dict:
    g = matrix(gradient)
    sigma = covariance(quote_covariance)
    cov = g @ sigma @ g.T
    return {
        "covariance": cov,
        "standard_deviation": np.sqrt(np.maximum(np.diag(cov), 0)),
        "variance_contributions": g * (g @ sigma),
    }


def observable_jacobian(
    curve: Curve, evaluate: Callable, relative_step: float = 1e-5
) -> NDArray:
    if not 0 < relative_step < 1:
        raise ValueError("step must lie between zero and one")
    d = np.array(curve.discounts)
    columns = []
    for i in range(len(d)):
        step = np.zeros_like(d)
        step[i] = d[i] * relative_step

        def at(nodes: NDArray) -> NDArray:
            return np.atleast_1d(
                evaluate(
                    Curve(
                        curve.times,
                        nodes,
                        curve.method,
                        curve.extrapolation,
                        conventions=curve.conventions,
                    )
                )
            )

        columns.append((at(d + step) - at(d - step)) / (2 * step[i]))
    return np.column_stack(columns)


def calibration_report(items: Sequence[Instrument], tolerance: float = 1e-10) -> dict:
    rows: list[dict] = []
    try:
        bootstrap(items, tolerance, diagnostics=rows)
    except ValueError as exc:
        return {"status": "FAIL", "rows": rows, "reason": str(exc)}
    j = direct_jacobian(items)
    return {
        "status": "PASS",
        "rows": rows,
        "direct": j,
        "inverse": calibration_jacobian(items),
        "stability": stability(j),
    }


def interpolation_audit(curve: Curve, subdivisions: int = 16) -> dict:
    if subdivisions < 4:
        raise ValueError("at least four subdivisions required")
    knots = np.r_[0.0, curve.times]

    def sample(n: int) -> dict:
        grids = np.linspace(knots[:-1], knots[1:], n + 1).T
        df = curve.discount(grids)
        ends = df[:, [0, -1]]
        over = np.maximum(
            np.max(df, axis=1) - ends.max(axis=1), ends.min(axis=1) - np.min(df, axis=1)
        )
        mid = (grids[:, 1:] + grids[:, :-1]) / 2
        f = curve.instantaneous_forward(mid)
        discrete = curve.forward(grids[:, :-1], grids[:, 1:])
        return {
            "max_overshoot": float(max(over)),
            "max_derivative_error": float(np.max(abs(f - discrete))),
            "max_abs_curvature": float(np.max(abs(np.diff(f) / np.diff(mid)))),
            "sampled_turns": int(
                np.sum(np.diff(np.sign(np.diff(df, axis=1)), axis=1) != 0)
            ),
        }

    inner = knots[1:-1]
    jumps = (
        curve.instantaneous_forward(inner)
        - curve.instantaneous_forward(np.nextafter(inner, 0.0))
        if inner.size
        else np.array([])
    )
    roots = None
    if isinstance(curve._integral, PPoly):
        roots = curve._integral.derivative().roots(extrapolate=False)
        roots = roots[np.isfinite(roots)]
    return {
        "coarse": sample(subdivisions),
        "fine": sample(2 * subdivisions),
        "forward_jumps": jumps,
        "stationary_times": roots,
        "pillar_max_error": float(
            max(abs(curve.discount(knots) - np.r_[1.0, curve.discounts]))
        ),
        "extrapolation": curve.extrapolation,
        "domain": (0.0, knots[-1]),
    }


def extrapolation_sensitivity(curve: Curve, maturities: ArrayLike) -> dict:
    """Compare terminal-zero and terminal instantaneous-forward continuations analytically."""
    t = np.asarray(maturities, dtype=float)
    last = curve.times[-1]
    if t.ndim != 1 or not len(t) or not np.isfinite(t).all() or min(t) < last:
        raise ValueError("finite maturities at or beyond the last pillar required")
    d = curve.discounts[-1]
    zero = d * np.exp(-curve.zero(last) * (t - last))
    forward = d * np.exp(-curve.instantaneous_forward(last) * (t - last))
    return {
        "times": t,
        "flat_zero": zero,
        "flat_forward": forward,
        "difference": forward - zero,
    }


def least_squares_influence(
    jacobian: ArrayLike, weights: ArrayLike | None = None
) -> NDArray:
    """Local Gauss-Newton parameter response with fixed positive diagonal WLS weights."""
    j = matrix(jacobian)
    w = np.ones(len(j)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (len(j),) or not np.isfinite(w).all() or min(w) <= 0:
        raise ValueError("each quote requires a finite positive weight")
    root = np.sqrt(w)
    u, s, vt = np.linalg.svd(j * root[:, None], full_matrices=False)
    cutoff = max(j.shape) * np.finfo(float).eps * s[0]
    if len(s) < j.shape[1] or s[-1] <= cutoff:
        raise ValueError("unidentified parameterization for covariance propagation")
    return (vt.T / s) @ (u.T * root)

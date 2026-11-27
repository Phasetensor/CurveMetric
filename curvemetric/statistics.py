"""Scenario sampling, aligned historical curve changes and parametric calibration."""

from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares

from .curve import Curve, parametric_rates, vector
from .numerics import covariance, matrix, stability


def simulate(
    quotes: ArrayLike,
    sigma: ArrayLike,
    calibrate: Callable,
    evaluate: Callable,
    draws: int,
    seed: int,
    sampler: Callable | None = None,
) -> dict:
    mean = vector(quotes, "quotes")
    cov = covariance(sigma)
    if draws < 2 or cov.shape != (len(mean), len(mean)):
        raise ValueError("invalid draw count or covariance dimension")
    rng = np.random.default_rng(seed)
    samples = (
        rng.multivariate_normal(mean, cov, size=draws)
        if sampler is None
        else np.asarray(sampler(rng, mean, cov, draws))
    )
    if samples.shape != (draws, len(mean)):
        raise ValueError("invalid sample shape")
    results = []
    failures: Counter[str] = Counter()
    for q in samples:
        try:
            result = vector(np.atleast_1d(evaluate(calibrate(q))), "outputs")
        except (
            ValueError,
            FloatingPointError,
            OverflowError,
            np.linalg.LinAlgError,
        ) as exc:
            failures[str(exc)] += 1
            continue
        results.append(result)
    r = np.asarray(results)
    return {
        "samples": r,
        "failures": dict(failures),
        "failure_rate": 1 - len(r) / draws,
        "pointwise_quantiles": np.quantile(r, [0.025, 0.5, 0.975], axis=0)
        if len(r)
        else None,
        "conditional_mean_se": r.std(axis=0, ddof=1) / np.sqrt(len(r))
        if len(r) > 1
        else None,
    }


def pca(
    changes: ArrayLike, components: int | None = None, correlation: bool = False
) -> dict:
    x = matrix(changes)
    if len(x) < 2:
        raise ValueError("two or more changes required")
    mean = x.mean(axis=0)
    scale = x.std(axis=0, ddof=1) if correlation else np.ones(x.shape[1])
    if np.any(scale == 0):
        raise ValueError("constant maturity in correlation PCA")
    standardized = (x - mean) / scale
    _, s, vt = np.linalg.svd(standardized, full_matrices=False)
    k = len(s) if components is None else components
    if not 1 <= k <= len(s) or s[0] == 0:
        raise ValueError("invalid dimension or zero total variance")
    loads = vt[:k].copy()
    loads *= np.sign(loads[np.arange(k), np.argmax(abs(loads), axis=1)])[:, None]
    scores = standardized @ loads.T
    return {
        "mean": mean,
        "scale": scale,
        "loadings": loads,
        "scores": scores,
        "eigenvalues": s**2 / (len(x) - 1),
        "explained": s**2 / np.sum(s**2),
        "reconstruction": mean + (scores @ loads) * scale,
        "one_sigma_shocks": loads * scale * (s[:k] / np.sqrt(len(x) - 1))[:, None],
    }


def history(
    dates: Sequence, curves: Sequence[Curve], grid: ArrayLike, window: int
) -> dict:
    from .validation import convention_checks

    t = vector(grid, "maturities")
    dates_array = np.array(dates, dtype="datetime64[D]")
    spans = np.diff(dates_array).astype(int)
    if (
        len(curves) != len(dates_array)
        or np.isnat(dates_array).any()
        or np.any(spans <= 0)
        or np.any(np.diff(t) <= 0)
        or not 2 <= window < len(curves)
    ):
        raise ValueError("invalid dates, grid or rolling window")
    for d, c in zip(dates_array, curves, strict=True):
        if c.conventions.valuation_date not in (None, str(d)):
            raise ValueError("dated curve does not match observation date")
        checks = convention_checks(curves[0], c)
        if any(checks[k] == "FAIL" for k in ("currency", "day_count")):
            raise ValueError("incompatible historical curves")
    levels = np.array([c.zero(t) for c in curves])
    delta = np.diff(levels, axis=0)
    rolling = np.stack(
        [
            np.atleast_2d(np.cov(delta[i - window : i], rowvar=False))
            for i in range(window, len(delta) + 1)
        ]
    )
    return {
        "dates": dates_array,
        "grid": t,
        "levels": levels,
        "changes": delta,
        "days_per_change": spans,
        "volatility_per_observation": delta.std(axis=0, ddof=1),
        "rolling_covariance": rolling,
        "historical_shocks_bp": 1e4 * delta,
    }


def fit_parametric(
    times: ArrayLike,
    rates: ArrayLike,
    starts: Sequence,
    weights: ArrayLike | None = None,
    algorithm: str = "trf",
    holdout: tuple | None = None,
) -> dict:
    t, y = vector(times, "times"), vector(rates, "rates")
    if (
        not len(starts)
        or len(y) != len(t)
        or min(t) < 0
        or algorithm not in ("trf", "dogbox")
    ):
        raise ValueError("invalid fit specification")
    dim = len(starts[0])
    if dim not in (4, 6) or len(t) < dim:
        raise ValueError("insufficient observations or invalid model dimension")
    nb = 3 if dim == 4 else 4
    w = np.ones_like(t) if weights is None else vector(weights, "weights")
    if w.shape != t.shape or min(w) <= 0:
        raise ValueError("positive weights required")
    bounds = (
        np.r_[np.full(nb, -np.inf), np.full(dim - nb, 1e-8)],
        np.full(dim, np.inf),
    )

    def model(z: NDArray, ts: NDArray) -> NDArray:
        return parametric_rates(ts, z[:nb], z[nb:])

    fits = [
        least_squares(
            lambda z: np.sqrt(w) * (model(z, t) - y),
            start,
            bounds=bounds,
            method=algorithm,
            gtol=1e-13,
            xtol=1e-13,
            ftol=1e-13,
        )
        for start in starts
    ]
    best = min(fits, key=lambda f: (not f.success, f.cost))
    return {
        "parameters": best.x,
        "residuals": model(best.x, t) - y,
        "success": best.success,
        "attempts": [(f.status, f.cost, f.nfev) for f in fits],
        "stability": stability(best.jac),
        "holdout_residuals": None
        if holdout is None
        else model(best.x, holdout[0]) - holdout[1],
    }


def rolling_factors(changes: ArrayLike, window: int, components: int) -> list[dict]:
    """Trailing-window subspace angles are invariant to sign flips and basis rotations."""
    x = matrix(changes)
    if not 2 <= window <= len(x) or not 1 <= components <= min(window - 1, x.shape[1]):
        raise ValueError("invalid rolling PCA dimensions")
    records = []
    previous = None
    for end in range(window, len(x) + 1):
        sample = x[end - window : end]
        if np.all(sample == sample[0]):
            records.append(
                {"end_index": end - 1, "status": "UNKNOWN", "reason": "zero variance"}
            )
            previous = None
            continue
        model = pca(sample, components)
        loads = model["loadings"]
        angles: NDArray | None = (
            None
            if previous is None
            else np.arccos(
                np.clip(np.linalg.svd(previous @ loads.T, compute_uv=False), 0, 1)
            )
        )
        records.append(
            {
                "end_index": end - 1,
                "status": "PASS",
                "subspace_angles_rad": angles,
                "eigenvalue_gaps": -np.diff(model["eigenvalues"]),
                "model": model,
                "total_change_variance": float(sum(model["eigenvalues"])),
            }
        )
        previous = loads
    return records


def archive_history(
    path: str, dates: Sequence, curves: Sequence[Curve], provenance: Sequence[str]
) -> None:
    """Store exact pillars, conventions and input lineage for later reconstruction."""
    import json
    from dataclasses import asdict
    from pathlib import Path

    arrays = np.asarray(dates, dtype="datetime64[D]")
    if (
        len(arrays) == 0
        or np.isnat(arrays).any()
        or np.any(np.diff(arrays).astype(int) <= 0)
    ):
        raise ValueError("strictly increasing observation dates required")
    rows = []
    for day, curve, source in zip(arrays, curves, provenance, strict=True):
        if not source or curve.conventions.valuation_date not in (None, str(day)):
            raise ValueError("missing provenance or inconsistent reference date")
        rows.append(
            {
                "day": str(day),
                "source": source,
                "times": curve.times,
                "discounts": curve.discounts,
                "method": curve.method,
                "extrapolation": curve.extrapolation,
                "conventions": asdict(curve.conventions),
            }
        )
    Path(path).write_text(json.dumps(rows, allow_nan=False), encoding="utf8")


def read_history(path: str) -> tuple[list[str], list[Curve], list[str]]:
    import json
    from pathlib import Path

    rows = json.loads(Path(path).read_text(encoding="utf8"))
    dates, curves, sources = [], [], []
    for row in rows:
        dates.append(row.pop("day"))
        sources.append(row.pop("source"))
        curves.append(Curve(**row))
    return dates, curves, sources

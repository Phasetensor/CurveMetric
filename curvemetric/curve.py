"""Discount curves on a year-fraction axis. Public rates are decimals."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline, PchipInterpolator

from .validation import Conventions


def vector(values: ArrayLike, name: str) -> NDArray:
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a nonempty finite vector")
    return a.copy()


def year_fraction(start: date, end: date, basis: str = "ACT/365F") -> float:
    denominators = {"ACT/365F": 365, "ACT/360": 360}
    if basis not in denominators or end < start:
        raise ValueError("unsupported basis or reversed dates")
    return (end - start).days / denominators[basis]


def convex_integral(x: float, left: float, right: float) -> float:
    """Primitive of the Hagan-West forward deviation on one unit interval."""
    if left * right <= 0:
        if abs(right) > 2 * abs(left):
            eta = (right + 2 * left) / (right - left)
            return (
                left * x + (right - left) * max(x - eta, 0) ** 3 / (3 * (1 - eta) ** 2)
                if eta < 1
                else 0.0
            )
        if abs(left) > 2 * abs(right):
            eta = 3 * right / (right - left)
            return (
                right * x
                + (left - right) * (eta**3 - max(eta - x, 0) ** 3) / (3 * eta**2)
                if eta > 0
                else 0.0
            )
        return left * x - (2 * left + right) * x * x + (left + right) * x**3
    eta = right / (left + right)
    center = -left * right / (left + right)
    return (
        center * x
        + (left - center) * (eta**3 - max(eta - x, 0) ** 3) / (3 * eta**2)
        + (right - center) * max(x - eta, 0) ** 3 / (3 * (1 - eta) ** 2)
    )


class Curve:
    """Immutable-by-interface curve. Input pillars exclude the origin."""

    def __init__(
        self,
        times: ArrayLike,
        discounts: ArrayLike,
        method: str = "log_linear_discount",
        extrapolation: str = "error",
        *,
        conventions: Conventions | dict | None = None,
    ) -> None:
        self.conventions = (
            Conventions(**conventions)
            if isinstance(conventions, dict)
            else (conventions or Conventions())
        )
        if not isinstance(self.conventions, Conventions):
            raise TypeError("expected curve conventions")
        self._integral: Callable[..., Any]
        self._slope: Callable[..., Any]
        t, d = vector(times, "times"), vector(discounts, "discounts")
        if len(t) != len(d) or t[0] <= 0 or np.any(np.diff(t) <= 0) or np.any(d <= 0):
            raise ValueError(
                "positive ordered pillars and matching positive discounts required"
            )
        if extrapolation not in ("error", "flat_zero"):
            raise ValueError("unknown extrapolation")
        self._times, self._discounts = tuple(t), tuple(d)
        self._method, self._extrapolation = method, extrapolation
        knots, y = np.r_[0.0, t], np.r_[0.0, -np.log(d)]
        slopes = np.diff(y) / np.diff(knots)

        def interval(q):
            return np.minimum(np.searchsorted(t, q, side="right"), len(t) - 1)

        if method in ("piecewise_constant_forward", "log_linear_discount"):
            self._slope = lambda q: slopes[interval(q)]
            self._integral = lambda q: np.interp(q, knots, y)
        elif method == "linear_zero":
            zero_slopes = np.r_[0.0, np.diff(y[1:] / t) / np.diff(t)]
            self._slope = lambda q: (
                np.interp(q, t, y[1:] / t) + q * zero_slopes[interval(q)]
            )
            self._integral = lambda q: q * np.interp(q, t, y[1:] / t)
        elif method == "cubic_spline":
            spline = CubicSpline(knots, y, bc_type="natural")
            self._integral, self._slope = spline, spline.derivative()
        elif method == "pchip":
            pchip = PchipInterpolator(knots, y)
            self._integral, self._slope = pchip, pchip.derivative()
        elif method == "monotone_convex":
            h = np.diff(knots)
            f = np.diff(y) / h
            middle = (h[1:] * f[:-1] + h[:-1] * f[1:]) / (h[:-1] + h[1:])
            ends = (
                np.r_[
                    1.5 * f[0] - 0.5 * middle[0], middle, 1.5 * f[-1] - 0.5 * middle[-1]
                ]
                if middle.size
                else np.repeat(f, 2)
            )

            def integral(q):
                i = min(int(np.searchsorted(t, q)), len(t) - 1)
                x = (q - knots[i]) / h[i]
                return y[i] + h[i] * (
                    f[i] * x + convex_integral(x, ends[i] - f[i], ends[i + 1] - f[i])
                )

            def slope(q):
                i = interval(q)
                x = (q - knots[i]) / h[i]
                left, right = ends[i] - f[i], ends[i + 1] - f[i]
                if left * right > 0:
                    eta = right / (right + left)
                    center = -left * right / (left + right)
                    dev = (
                        center
                        + (left - center) * (max(eta - x, 0) / eta) ** 2
                        + (right - center) * (max(x - eta, 0) / (1 - eta)) ** 2
                    )
                elif abs(right) > 2 * abs(left):
                    eta = (right + 2 * left) / (right - left)
                    dev = (
                        left + (right - left) * (max(x - eta, 0) / (1 - eta)) ** 2
                        if eta < 1
                        else 0.0
                    )
                elif abs(left) > 2 * abs(right):
                    eta = 3 * right / (right - left)
                    dev = (
                        right + (left - right) * (max(eta - x, 0) / eta) ** 2
                        if eta > 0
                        else 0.0
                    )
                else:
                    dev = left - 2 * (2 * left + right) * x + 3 * (left + right) * x * x
                return f[i] + dev

            self._slope = np.vectorize(slope, otypes=[float])
            self._integral = np.vectorize(integral, otypes=[float])
        else:
            raise ValueError("unknown interpolation method")

    times = property(lambda self: self._times)
    discounts = property(lambda self: self._discounts)
    method = property(lambda self: self._method)
    extrapolation = property(lambda self: self._extrapolation)

    @classmethod
    def from_zero_rates(
        cls,
        times: ArrayLike,
        rates: ArrayLike,
        method: str = "log_linear_discount",
        extrapolation: str = "error",
        compounding: str = "continuous",
        *,
        conventions: Conventions | dict | None = None,
    ) -> Curve:
        t, r = vector(times, "times"), vector(rates, "rates")
        if len(r) != len(t):
            raise ValueError("one rate per pillar required")
        if compounding == "continuous":
            y = t * r
        elif compounding == "annual" and np.all(r > -1):
            y = t * np.log1p(r)
        elif compounding == "simple" and np.all(t * r > -1):
            y = np.log1p(t * r)
        else:
            raise ValueError("invalid compounding or rate domain")
        return cls(t, np.exp(-y), method, extrapolation, conventions=conventions)

    def _y(self, t):
        q = np.asarray(t, dtype=float)
        last = self.times[-1]
        if (
            not np.isfinite(q).all()
            or np.any(q < 0)
            or (self.extrapolation == "error" and np.any(q > last))
        ):
            raise ValueError("maturity outside curve domain")
        return np.where(
            q > last,
            q * (-np.log(self.discounts[-1]) / last),
            self._integral(np.minimum(q, last)),
        )

    def discount(self, t: ArrayLike) -> NDArray:
        return np.exp(-self._y(t))

    def zero(self, t: ArrayLike) -> NDArray:
        if np.any(np.asarray(t) <= 0):
            raise ValueError("zero rate requires positive maturity")
        return self._y(t) / np.asarray(t)

    def forward(
        self, start: ArrayLike, end: ArrayLike, compounding: str = "continuous"
    ) -> NDArray:
        span = np.asarray(end) - np.asarray(start)
        if np.any(span <= 0):
            raise ValueError("forward interval must be positive")
        delta = self._y(end) - self._y(start)
        if compounding == "continuous":
            return delta / span
        if compounding == "simple":
            return np.expm1(delta) / span
        raise ValueError("unsupported forward compounding")

    def instantaneous_forward(self, t: ArrayLike) -> NDArray:
        """Derivative of -log(discount). Right limit at interior knots, left at final knot."""
        self._y(t)
        q = np.asarray(t, dtype=float)
        last = self.times[-1]
        return np.where(q > last, self.zero(last), self._slope(np.minimum(q, last)))

    def shocked(self, bp: ArrayLike) -> Curve:
        shocks = np.broadcast_to(np.asarray(bp, dtype=float), (len(self.times),))
        return Curve.from_zero_rates(
            self.times,
            self.zero(self.times) + shocks * 1e-4,
            self.method,
            self.extrapolation,
            conventions=self.conventions,
        )


def parametric_rates(times: ArrayLike, beta: ArrayLike, tau: ArrayLike) -> NDArray:
    """Nelson-Siegel (3 betas, 1 decay) or Svensson (4 betas, 2 decays)."""
    t, b, decay = vector(times, "times"), vector(beta, "beta"), vector(tau, "tau")
    if (len(b), len(decay)) not in ((3, 1), (4, 2)) or min(decay) <= 0 or min(t) < 0:
        raise ValueError("invalid model parameters")

    def load(scale):
        x = t / scale
        level = np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x != 0)
        return level, level - np.exp(-x)

    level, hump = load(decay[0])
    result = b[0] + b[1] * level + b[2] * hump
    return result if len(b) == 3 else result + b[3] * load(decay[1])[1]

"""Write long-form reproducible model-validation evidence and figure data."""

import csv
import sys
import time
import tracemalloc

import numpy as np

from curvemetric import (
    Curve,
    Instrument,
    bootstrap,
    parametric_rates,
    present_value,
    rate_risk,
)
from curvemetric.model_validation import attribution
from curvemetric.numerics import (
    calibration_report,
    interpolation_audit,
    observable_jacobian,
    propagate,
    stability,
)
from curvemetric.portfolio import Position, portfolio, quote_risk, stress_shapes
from curvemetric.statistics import fit_parametric, pca, simulate


def experiments():
    rows = []

    def record(metric, series, x, value):
        rows.append((metric, series, float(x), float(value)))

    t = np.array([1.0, 2.0, 4.0, 7.0, 10.0])
    d = np.exp(-(0.015 + 0.002 * t) * t)

    def make(q):
        return [
            Instrument((float(m),), (1.0,), float(p)) for m, p in zip(t, q, strict=True)
        ]

    def calibrate(q):
        return bootstrap(make(q))

    c = calibrate(d)

    def outputs(curve):
        return np.r_[
            curve.discount(3.0),
            curve.zero(3.0),
            curve.forward(2.0, 3.0),
            100 * curve.discount(3.0),
        ]

    r = calibration_report(make(d))
    for i, s in enumerate(r["stability"]["singular_values"]):
        record("Spectrum", "direct", i + 1, s)
    for exponent in (0, 3, 6, 9, 12):
        record(
            "Condition number",
            "log10",
            exponent,
            np.log10(stability(np.diag([1.0, 10.0**-exponent]))["condition"]),
        )
    gradient = observable_jacobian(c, outputs) @ r["inverse"]
    for i, column in enumerate(gradient):
        for j, v in enumerate(column):
            record("Quote sensitivity", str(i), j, v)
    correlation = 0.5 + 0.5 * np.eye(5)
    for scale in (0.001, 0.01, 0.05, 0.25):
        sigma = scale**2 * correlation
        prop = propagate(gradient, sigma)
        # Unit-redemption zero coupons admit a direct exact calibration at each draw.
        sim = simulate(d, sigma, lambda q: Curve(t, q), outputs, 2000, 247)
        record("Simulation failures", "fraction", scale, sim["failure_rate"])
        for i, v in enumerate(sim["samples"].std(axis=0, ddof=1)):
            record("MC versus delta", str(i), scale, v / prop["standard_deviation"][i])
        if scale == 0.01:
            for i, col in enumerate(sigma):
                for j, v in enumerate(col):
                    record("Parameter covariance", str(i), j, v)
            for n in (50, 200, 800, 2000):
                record(
                    "MC convergence",
                    "PV mean standard error",
                    n,
                    sim["samples"][:n, -1].std(ddof=1) / np.sqrt(n),
                )
            grid = np.linspace(0.5, 10, 20)
            bands = simulate(
                d,
                sigma,
                lambda q: Curve(t, q),
                lambda curve: curve.zero(grid),
                1000,
                247,
            )
            for label, line in zip(
                ("2.5%", "50%", "97.5%"), bands["pointwise_quantiles"], strict=True
            ):
                for m, v in zip(grid, line, strict=True):
                    record("Scenario zero rates", label, m, v)
    rng = np.random.default_rng(247)
    x = rng.normal(size=(60, 2)) @ np.array(
        [[1.0, 1, 1, 1, 1], [-1.0, -0.5, 0, 0.5, 1.0]]
    )
    pcs = pca(x, 2)
    for i, line in enumerate(pcs["loadings"]):
        for m, v in zip(t, line, strict=True):
            record("PCA loadings", str(i + 1), m, v)
    for i, v in enumerate(pcs["explained"]):
        record("Explained variance", "fraction", i + 1, v)
    for i, line in enumerate(pcs["scores"].T):
        for j, v in enumerate(line):
            record("Historical scores", str(i + 1), j, v)
    record(
        "PCA reconstruction", "max absolute", 0, np.max(abs(pcs["reconstruction"] - x))
    )
    shocked = c.shocked([5, 2, -4, 3, 10])
    payments = [2, 2, 2, 2, 102]
    a = attribution(c, shocked, t, payments)
    for m, v in zip(t, a["cashflow_change"], strict=True):
        record("Pricing attribution", "cash flows", m, v)

    def value(curve):
        return present_value(curve, t, payments)

    for m, v in zip(t, rate_risk(c, value)["key_rate_dv01"], strict=True):
        record("Key rate DV01", "PV loss per bp", m, v)
    for name, line in stress_shapes(t, 20).items():
        for m, v in zip(t, line, strict=True):
            record("Stress scenarios", name, m, v)
    for n in (4, 8, 16, 32):
        record(
            "Interpolation diagnostics",
            "spline derivative error",
            n,
            interpolation_audit(Curve(t, d, "cubic_spline"), n)["fine"][
                "max_derivative_error"
            ],
        )
    for bump in (0.01, 0.001, 0.0001):
        qs = quote_risk(
            d, lambda q: Curve(t, q), value, np.full(5, bump), ["full_price"] * 5
        )
        record(
            "Quote bump convergence",
            "max change",
            bump,
            max(abs(k["convergence_difference"]) for k in qs),
        )
    m = np.linspace(0.2, 20, 40)
    rates = parametric_rates(m, [0.02, -0.01, 0.03], [2])
    for alg in ("trf", "dogbox"):
        fit = fit_parametric(
            m,
            rates,
            [[0.01, -0.02, 0.01, 1.0], [0.03, -0.02, 0.04, 3.0]],
            algorithm=alg,
        )
        record("Parametric calibration", alg, 0, max(abs(fit["residuals"])))
    pos = Position(
        "float", "EUR", lambda dc, pc: 100 * dc.discount(4) * (1 / pc.discount(4) - 1)
    )
    result = portfolio([pos], c, shocked, "EUR", {"parallel": (10.0, 10.0)})
    record("Multi-curve PV", "projection discount ratio", 0, result["pv"])
    record(
        "Portfolio scenario P&L", "parallel 10bp", 0, result["scenario_pnl"]["parallel"]
    )
    for name, fn in (("bootstrap", lambda: calibrate(d)), ("PCA", lambda: pca(x, 2))):
        elapsed = []
        for _ in range(7):
            start = time.perf_counter_ns()
            fn()
            elapsed.append(time.perf_counter_ns() - start)
        tracemalloc.start()
        fn()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        record("Runtime ms", name, 0, np.median(elapsed) / 1e6)
        record("Peak traced bytes", name, 0, peak)
    return rows


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["metric", "series", "x", "value"])
    writer.writerows(experiments())

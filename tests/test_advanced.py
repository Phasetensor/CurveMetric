from dataclasses import replace
import unittest

import numpy as np
from numpy.testing import assert_allclose

from curvemetric import Conventions, Curve, Instrument, present_value
from curvemetric.model_validation import (
    attribution,
    dual_attribution,
    economic_checks,
    regression,
    snapshot,
)
from curvemetric.numerics import (
    calibration_report,
    covariance,
    interpolation_audit,
    observable_jacobian,
    propagate,
    stability,
)
from curvemetric.portfolio import (
    Position,
    RateInstrument,
    calibrate_market,
    deposit,
    multicurve,
    portfolio,
    quote_risk,
    stress_shapes,
)
from curvemetric.statistics import fit_parametric, history, pca, simulate
from curvemetric.curve import parametric_rates
from benchmarks.run import METHODS


class ScientificTests(unittest.TestCase):
    def setUp(self):
        self.ctx = Conventions("2025-01-01", "EUR", "ACT/365F")
        self.c = Curve.from_zero_rates(
            [1, 2, 4], [0.02, 0.035, 0.025], conventions=self.ctx
        )

    def test_identification_and_uncertainty(self):
        j = [[1, 2], [2, 4], [3, 6]]
        r = stability(j, perturbation=[1, 2, 3])
        self.assertEqual(r["rank"], 1)
        assert_allclose(np.array(j) @ r["weak_direction"], 0, atol=1e-12)
        assert_allclose(r["unexplained_quote_step"], 0, atol=1e-12)
        self.assertTrue(np.isinf(r["scaled_condition"]))
        r = stability(np.diag([1, 1e-10]), parameter_scale=[1, 1e10])
        self.assertAlmostEqual(r["scaled_condition"], 1)
        for a in ([[1, 2]], [[1, 2], [1, 1]], [[1, 2], [2, 1]], [[np.nan]]):
            with self.assertRaises(ValueError):
                covariance(a)
        u = propagate([[1, -0.5]], [[1, 1], [1, 1]])
        assert_allclose(u["covariance"], 0.25)
        assert_allclose(u["variance_contributions"].sum(), 0.25)
        for args in (([],), ([[1]], 0), ([[1]], 1, 1, [1, 2]), ([[1]], 1, 1, None, -1)):
            with self.assertRaises(ValueError):
                stability(*args)

    def test_bootstrap_and_outputs(self):
        instruments = [
            Instrument((1,), (1,), 0.98),
            Instrument((1, 2), (0.02, 1.02), 1.0),
        ]
        rep = calibration_report(instruments)
        assert_allclose(rep["direct"], [[1, 0], [0.02, 1.02]])
        assert_allclose(rep["direct"] @ rep["inverse"], np.eye(2), atol=1e-14)
        self.assertTrue(
            all(
                r["iterations"] > 0 and r["absolute_error"] < 1e-12 for r in rep["rows"]
            )
        )
        fail = calibration_report([instruments[0], Instrument((1, 2), (1, 1), 0.01)])
        self.assertEqual(fail["rows"][-1]["status"], "FAIL")
        g = observable_jacobian(self.c, lambda c: c.discount(c.times))
        assert_allclose(g, np.eye(3))
        with self.assertRaises(ValueError):
            observable_jacobian(self.c, lambda c: 1, 2)

    def test_interpolation(self):
        for rates in ([0.01, 0.02, 0.03], [-0.04, -0.03, -0.02], [-0.02, 0.03, -0.01]):
            for method in METHODS:
                c = Curve.from_zero_rates([1, 2, 4], rates, method)
                r = interpolation_audit(c)
                self.assertLess(r["pillar_max_error"], 1e-12)
                self.assertLess(r["fine"]["max_derivative_error"], 0.002)
                if method == "monotone_convex":
                    assert_allclose(r["forward_jumps"], 0, atol=1e-12)
        with self.assertRaises(ValueError):
            interpolation_audit(self.c, 1)

    def test_market(self):
        c = self.c
        instruments = []
        for kind, start, p, a in (
            ("deposit", 0, (0.25,), (0.25,)),
            ("zero", 0, (0.5,), (0.5,)),
            ("fra", 0.5, (1.0,), (0.5,)),
            ("bond", 0, (1.0, 2.0), (1.0, 1.0)),
            ("swap", 0, (1.0, 2.0, 3.0, 4.0), (1.0, 1.0, 1.0, 1.0)),
        ):
            item = RateInstrument(kind, 0, start, p, a, 0.025)
            instruments.append(replace(item, quote=item.implied(c, c)))
        fitted = calibrate_market(instruments)
        assert_allclose(fitted.discounts, c.discount(fitted.times))
        external = c.shocked(50)
        swaps = []
        for t in (1.0, 2.0, 4.0):
            item = RateInstrument("swap", 0, 0, (t,), (t,))
            swaps.append(replace(item, quote=item.implied(external, c)))
        assert_allclose(calibrate_market(swaps, external).discounts, c.discounts)
        item = deposit(1, 0.99, 0.02)
        self.assertAlmostEqual(item.amounts[0], 1 + 0.99 * 0.02)
        risk = quote_risk(
            [0.02],
            lambda q: 1 / (1 + q[0]),
            lambda x: 100 * x,
            [1e-4],
            ["decimal_rate"],
        )[0]
        self.assertAlmostEqual(
            risk["signed_pv_change_per_bp"], -0.01 / 1.02**2, places=9
        )
        for k in ("ois", "unknown"):
            with self.assertRaises(ValueError):
                RateInstrument(k, 0, 0, (1.0,), (1.0,))
        with self.assertRaises(ValueError):
            calibrate_market(instruments, external)

    def test_validation(self):
        a, b = self.c, self.c.shocked([5, 10, -3])
        t, cf = [1, 1, 2, 4], [2, 1, 3, 100]
        r = attribution(a, b, t, cf)
        self.assertAlmostEqual(r["exact_change"], sum(r["maturity_change"]))
        self.assertAlmostEqual(
            r["exact_change"],
            sum(r[k] for k in ("parallel", "nonparallel", "nonlinear_residual")),
        )
        d = dual_attribution(lambda x, y: x.discount(2) * y.discount(3), (a, b), (b, a))
        self.assertAlmostEqual(
            d["total"], sum(d[k] for k in ("discount", "projection", "interaction"))
        )
        sa, sb = [
            snapshot(c, [1, 2], "v1", "synthetic", {"pv": present_value(c, t, cf)})
            for c in (a, b)
        ]
        for other, pol, v in (
            (sa, {"pv": 0}, "PASS"),
            (sb, {"zero": 0}, "FAIL"),
            (sb, {"unknown": 0}, "UNKNOWN"),
        ):
            self.assertEqual(regression(sa, other, pol)["verdict"], v)
        negative = Curve([1, 2], [1.01, 1.02])
        self.assertTrue(
            all(r["verdict"] == "PASS" for r in economic_checks(negative, [1, 2]))
        )
        self.assertEqual(
            economic_checks(negative, [1, 2], nonnegative_forwards=True)[-1]["verdict"],
            "FAIL",
        )

    def test_statistics(self):
        x = np.arange(-3, 4)[:, None] * np.array([[1.0, 2.0, -1.0]])
        for corr in (True, False):
            r = pca(x, 1, corr)
            assert_allclose(r["reconstruction"], x, atol=1e-13)
            self.assertAlmostEqual(r["explained"][0], 1)
        h = history(
            ["2024-01-01", "2024-01-02", "2024-01-07"],
            [Curve.from_zero_rates([1], [r]) for r in [0.01, 0.02, 0.04]],
            [1],
            2,
        )
        assert_allclose(h["days_per_change"], [1, 5])
        assert_allclose(h["volatility_per_observation"], np.std([0.01, 0.02], ddof=1))
        x = simulate([1], [[0.01]], lambda q: q, lambda q: 2 * q, 2000, 123)
        self.assertLess(abs(x["samples"].std() - 0.2), 0.015)

        def calibrate(q):
            if q[0] < 0:
                raise ValueError("negative draw")
            return q

        bad = simulate([0], [[1]], calibrate, lambda q: q, 20, 42)
        self.assertGreater(bad["failure_rate"], 0)
        t = np.linspace(0.1, 20, 50)
        for b, tau in (
            ([0.02, -0.01, 0.03], [2.0]),
            ([0.02, -0.01, 0.03, -0.02], [2.0, 5.0]),
        ):
            y = parametric_rates(t, b, tau)
            for method in ("trf", "dogbox"):
                fit = fit_parametric(
                    t, y, [np.r_[b, tau] * 1.01], algorithm=method, holdout=(t, y)
                )
                self.assertLess(np.max(abs(fit["holdout_residuals"])), 1e-7)

    def test_portfolio(self):
        a, b = self.c, self.c.shocked(10)
        p = Position("fixed", "EUR", lambda x, y: 100 * x.discount(2))
        q = Position(
            "float", "EUR", lambda x, y: 100 * x.discount(2) * (1 / y.discount(2) - 1)
        )
        scenarios = {"twist": (stress_shapes(a.times, 10)["steepen"], -10)}
        r = portfolio([p, q], a, b, "EUR", scenarios, np.eye(6))
        self.assertAlmostEqual(r["pv"], p.value(a, b) + q.value(a, b))
        d, s = scenarios["twist"]
        self.assertAlmostEqual(
            r["scenario_pnl"]["twist"],
            sum(i.value(a.shocked(d), b.shocked(s)) for i in (p, q)) - r["pv"],
        )
        self.assertEqual(multicurve(a, b, ("EUR", "EUR"))["verdict"], "PASS")
        self.assertEqual(multicurve(a, b, (None, "EUR"))["verdict"], "UNKNOWN")
        with self.assertRaises(ValueError):
            portfolio([p], a, b, "USD", {})


class FactorStabilityTests(unittest.TestCase):
    def test_rolling_factors_and_tail(self):
        from curvemetric.statistics import rolling_factors
        from curvemetric.numerics import extrapolation_sensitivity

        x = np.arange(8)[:, None] * np.array([[1.0, 2.0, 3.0]])
        rows = rolling_factors(x, 4, 1)
        assert_allclose(rows[-1]["subspace_angles_rad"], 0, atol=1e-7)
        self.assertEqual(rolling_factors(x * 0, 4, 1)[0]["status"], "UNKNOWN")
        with self.assertRaises(ValueError):
            rolling_factors(x, 1, 1)
        c = Curve.from_zero_rates([1, 2], [0.02, 0.05])
        tail = extrapolation_sensitivity(c, [2, 3])
        assert_allclose(tail["difference"][0], 0)
        self.assertLess(tail["difference"][1], 0)
        with self.assertRaises(ValueError):
            extrapolation_sensitivity(c, [1])


class IndependentReferences(unittest.TestCase):
    def test_archive_and_mixed_derivative(self):
        import tempfile
        from pathlib import Path
        from curvemetric.statistics import archive_history, read_history
        from curvemetric.portfolio import cross_curve_sensitivity

        c = Curve([1, 2], [0.98, 0.94])
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "history.json")
            dates = ["2025-01-01", "2025-01-02"]
            archive_history(path, dates, [c, c.shocked(3)], ["A", "B"])
            days, curves, sources = read_history(path)
            self.assertEqual(days, dates)
            self.assertEqual(sources, ["A", "B"])
            assert_allclose(curves[1].discounts, c.shocked(3).discounts)
            with self.assertRaises(ValueError):
                archive_history(path, dates[::-1], [c, c], ["A", "B"])
            with self.assertRaises(ValueError):
                archive_history(path, dates, [c, c], ["A", ""])
        expected = 4e-8 * 0.94**2
        actual = cross_curve_sensitivity(
            lambda a, b: a.discount(2) * b.discount(2), c, c, 1.0, 1.0
        )
        self.assertAlmostEqual(actual, expected, places=14)
        with self.assertRaises(ValueError):
            cross_curve_sensitivity(sum, c, c, 1.0, 1.0, 0.0)

    def test_quantlib_bond_full_price(self):
        import QuantLib as ql
        from curvemetric.portfolio import RateInstrument

        today = ql.Date(2, 1, 2025)
        settings = ql.Settings.instance()
        previous = settings.evaluationDate
        try:
            settings.evaluationDate = today
            schedule = ql.Schedule(
                today,
                today + ql.Period(3, ql.Years),
                ql.Period(ql.Annual),
                ql.NullCalendar(),
                ql.Unadjusted,
                ql.Unadjusted,
                ql.DateGeneration.Forward,
                False,
            )
            dc = ql.Actual365Fixed()
            ref = ql.FlatForward(today, 0.03, dc)
            bond = ql.FixedRateBond(0, 100.0, schedule, [0.04], dc, ql.Unadjusted)
            bond.setPricingEngine(
                ql.DiscountingBondEngine(ql.YieldTermStructureHandle(ref))
            )
            dates = list(schedule)
            times = tuple(dc.yearFraction(today, d) for d in dates[1:])
            accruals = tuple(dc.yearFraction(a, b) for a, b in zip(dates, dates[1:]))
            c = Curve.from_zero_rates(times, [0.03] * len(times))
            instrument = RateInstrument("bond", 0, 0, times, accruals, 0.04)
            self.assertAlmostEqual(
                100 * instrument.implied(c, c), bond.dirtyPrice(), places=10
            )
        finally:
            settings.evaluationDate = previous


class WeightedInfluenceTests(unittest.TestCase):
    def test_redundant_quotes_and_unidentified_parameters(self):
        from curvemetric.numerics import least_squares_influence

        g = least_squares_influence([[1], [1]], [1, 3])
        assert_allclose(g, [[0.25, 0.75]])
        assert_allclose(propagate(g, [[1, 0], [0, 1]])["covariance"], [[0.625]])
        for j, w in (([[1, 1]], [1]), ([[1]], [-1]), ([[0]], [1])):
            with self.assertRaises(ValueError):
                least_squares_influence(j, w)

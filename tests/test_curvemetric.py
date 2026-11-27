import importlib.util
import json
from datetime import date
from pathlib import Path
import tempfile
import unittest
import numpy as np
from curvemetric import *
from curvemetric.cli import main
from benchmarks.run import METHODS, runs


class CurveTests(unittest.TestCase):
    def test_shapes_at_pillars(self):
        for r in ([-0.02, -0.01, 0.01], [0.01, 0.07, 0.03], [0.04, 0.02, -0.01]):
            for method in METHODS:
                with self.subTest(r=r, method=method):
                    c = Curve.from_zero_rates([1, 2, 5], r, method)
                    np.testing.assert_allclose(c.zero(c.times), r, atol=1e-14)
                    self.assertEqual(c.discount(0), 1)
                    for t in c.times:
                        np.testing.assert_allclose(
                            c.discount(t - 1e-8), c.discount(t), atol=1e-8
                        )

    def test_flat_and_negative(self):
        for method in METHODS:
            c = Curve.from_zero_rates([5], [-0.01], method)
            self.assertAlmostEqual(c.forward(0.2, 4), -0.01)
            self.assertAlmostEqual(c.discount(2), np.exp(0.02))

    def test_domain(self):
        for t, d in (
            ([0], [1]),
            ([1, 1], [1, 1]),
            ([1], [-1]),
            ([2], [np.inf]),
            ([1, 2], [1]),
        ):
            with self.assertRaises(ValueError):
                Curve(t, d)
        c = Curve([1], [0.9])
        for fn in (
            lambda: c.discount(-1),
            lambda: c.zero(0),
            lambda: c.discount(1.1),
            lambda: c.forward(1, 1),
        ):
            with self.assertRaises(ValueError):
                fn()
        self.assertAlmostEqual(
            Curve([1], [0.9], extrapolation="flat_zero").discount(2), 0.81
        )

    def test_conventions(self):
        for convention, expected in (("annual", 1 / 1.05**2), ("simple", 1 / 1.1)):
            self.assertAlmostEqual(
                Curve.from_zero_rates([2], [0.05], compounding=convention).discount(2),
                expected,
            )
        self.assertEqual(
            year_fraction(date(2024, 1, 1), date(2024, 12, 26), "ACT/360"), 1.0
        )
        for b, tau in (([0.03, 0.01, 0], [2]), ([0.03, 0.01, 0, 0], [2, 4])):
            self.assertAlmostEqual(parametric_rates([0], b, tau)[0], 0.04)

    def test_bootstrap(self):
        instruments = [Instrument((1,), (100,), 98), Instrument((0.5, 2), (2, 102), 95)]
        c = bootstrap(instruments)
        for i in instruments:
            self.assertAlmostEqual(
                present_value(c, i.times, i.amounts), i.price, places=10
            )
        with self.assertRaises(ValueError):
            bootstrap(instruments[::-1])

    def test_risk_and_stress(self):
        c = Curve.from_zero_rates([1, 3], [0.02, 0.02])
        pv = lambda x: present_value(x, [1, 3], [4, 104])
        r = rate_risk(c, pv)
        expected = (4 * np.exp(-0.02) + 312 * np.exp(-0.06)) * 1e-4
        self.assertAlmostEqual(r["parallel_dv01"], expected, places=8)
        self.assertAlmostEqual(sum(r["key_rate_dv01"]), r["parallel_dv01"])
        self.assertLess(stress(c, pv, {"up": 100})["up"], 0)

    def test_projection(self):
        d, p = Curve([1], [0.95]), Curve([1], [0.98])
        actual = floating_leg_pv(d, p, [0], [1], [1], [100], [0.99], 0.01)
        self.assertAlmostEqual(actual, 95 * (1 / 0.98 - 1 + 0.0099))

    def test_comparison_and_outputs(self):
        c = Curve.from_zero_rates([1, 4], [0.02, 0.02])
        report = compare(c, c.shocked(1), [1, 2, 4])
        m = report["metrics"]["zero_bp"]
        for key in ("rmse", "mae", "max_abs"):
            self.assertAlmostEqual(m[key], 1.0)
        self.assertAlmostEqual(m["l1"], 3.0)
        self.assertAlmostEqual(m["l2"], 3**0.5)
        with tempfile.TemporaryDirectory() as folder:
            for ext in ("json", "html", "csv"):
                path = Path(folder) / ("result." + ext)
                main(["examples/comparison.json", str(path)])
                self.assertGreater(path.stat().st_size, 100)
                if ext == "json":
                    self.assertEqual(len(json.loads(path.read_text())["rows"]), 6)

    def test_benchmarks(self):
        results = list(runs())
        self.assertEqual(len(results), 60)
        for row in results:
            self.assertTrue(np.isfinite(row["pv_error"]))
            if row["shape"] == "flat":
                self.assertLess(row["forward_rmse_bp"], 1e-8)
                self.assertLess(abs(row["pv_error"]), 1e-10)

    @unittest.skipUnless(importlib.util.find_spec("QuantLib"), "optional QuantLib")
    def test_quantlib(self):
        import QuantLib as ql

        source = ql.FlatForward(ql.Date(1, 1, 2025), 0.03, ql.Actual365Fixed())
        c = from_quantlib(source, [1, 3, 10])
        for t in (0.2, 1.0, 5.0, 10.0):
            self.assertAlmostEqual(c.discount(t), source.discount(t))

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "optional pandas")
    def test_frame(self):
        c = Curve([2], [0.95])
        self.assertEqual(to_frame(compare(c, c, [1, 2])).shape, (2, 4))

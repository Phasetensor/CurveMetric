import importlib.util
import unittest
import numpy as np
from curvemetric import (
    Conventions,
    Curve,
    Instrument,
    calibration_jacobian,
    compare,
    from_vintage,
    market_quote_sensitivity,
    validate,
)
from benchmarks.run import METHODS


class ExtensionTests(unittest.TestCase):
    def test_instantaneous(self):
        for method in METHODS:
            c = Curve.from_zero_rates(
                [1, 2, 4, 6], [0.02, -0.01, 0.05, 0.03], method, "flat_zero"
            )
            t = np.array([0.5, 1.7, 3.2, 5.9])
            np.testing.assert_allclose(
                c.instantaneous_forward(t), c.forward(t - 1e-5, t + 1e-5), atol=1e-8
            )
            self.assertAlmostEqual(
                c.instantaneous_forward(2), c.forward(2, 2 + 1e-7), places=6
            )
            self.assertAlmostEqual(
                c.instantaneous_forward(6), c.forward(6 - 1e-7, 6), places=6
            )
            self.assertAlmostEqual(c.instantaneous_forward(7), 0.03)

    def test_verdicts(self):
        ctx = Conventions("2025-01-01", "EUR", "ACT/365F")
        a = Curve([1], [0.99], conventions=ctx)
        grid = [0.5, 1.0]
        args = {"zero_bp": 0.01}
        self.assertEqual(validate(a, a, grid, args)["verdict"], "PASS")
        self.assertEqual(validate(a, a.shocked(0.5), grid, args)["verdict"], "FAIL")
        self.assertEqual(
            validate(a, Curve([1], [0.99]), grid, args)["verdict"], "UNKNOWN"
        )
        self.assertEqual(validate(a, a, None, args)["verdict"], "UNKNOWN")
        self.assertEqual(validate(a, a, grid, {})["verdict"], "UNKNOWN")
        other = Curve([1], [0.99], conventions={"currency": "GBP"})
        with self.assertRaises(ValueError):
            compare(a, other, grid)
        self.assertEqual(validate(a, other, grid, args)["verdict"], "FAIL")

    def test_quote_jacobian(self):
        quotes = [Instrument((1,), (100,), 98), Instrument((0.5, 2), (3, 103), 99)]
        jac = calibration_jacobian(quotes)
        for i, t in enumerate([1, 2]):
            np.testing.assert_allclose(
                jac[i],
                market_quote_sensitivity(quotes, lambda c: c.discount(t)),
                atol=1e-10,
            )
        np.testing.assert_allclose(jac[0], [0.01, 0], atol=1e-12)

    def test_vintage(self):
        from vintagecheck import VintageIndex

        releases = [
            dict(
                series="EUR1",
                period="2025",
                available_at=f"2025-01-0{n}T12:00:00Z",
                value=r,
            )
            for n, r in [(1, 0.02), (3, 0.07)]
        ]
        idx = VintageIndex(releases)
        c, evidence = from_vintage(idx, [(1, "EUR1", "2025")], "2025-01-02T00:00:00Z")
        self.assertAlmostEqual(c.zero(1), 0.02)
        self.assertTrue(evidence[0]["record_sha256"])
        with self.assertRaises(ValueError):
            from_vintage(idx, [(1, "EUR1", "2025")], "2024-01-01T00:00:00Z")

    @unittest.skipUnless(importlib.util.find_spec("QuantLib"), "optional QuantLib")
    def test_nonflat_quantlib(self):
        import QuantLib as ql

        start = ql.Date(1, 1, 2025)
        for dc, basis in ((ql.Actual365Fixed(), 365), (ql.Actual360(), 360)):
            for ds in ([1, 0.99, 0.94, 0.8], [1, 1.01, 1.025, 1.02]):
                days = [0, 90, 365, 730]
                ref = ql.DiscountCurve([start + i for i in days], ds, dc)
                c = Curve(np.array(days[1:]) / basis, ds[1:])
                for t in np.linspace(0.02, 1.95, 15):
                    self.assertAlmostEqual(c.discount(t), ref.discount(t))
                    self.assertAlmostEqual(
                        c.zero(t), ref.zeroRate(t, ql.Continuous).rate()
                    )
                    self.assertAlmostEqual(
                        c.forward(t, t + 0.01),
                        ref.forwardRate(t, t + 0.01, ql.Continuous).rate(),
                    )
                    self.assertAlmostEqual(
                        c.instantaneous_forward(t),
                        ref.forwardRate(t, t, ql.Continuous).rate(),
                        places=8,
                    )

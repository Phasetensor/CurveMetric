import tempfile
import unittest
from datetime import date
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

from curvemetric import (
    Conventions,
    Curve,
    Instrument,
    bootstrap,
    compare,
    floating_leg_pv,
    market_quote_sensitivity,
    parametric_rates,
    present_value,
    rate_risk,
    validate,
    write_report,
    year_fraction,
)
from curvemetric.cli import main
from curvemetric.model_validation import (
    attribution,
    economic_checks,
    regression,
    snapshot,
)
from curvemetric.portfolio import (
    Position,
    RateInstrument,
    deposit,
    portfolio,
    quote_risk,
    stress_shapes,
)
from curvemetric.statistics import fit_parametric, history, pca, simulate


class BoundaryTests(unittest.TestCase):
    def test_curve_domain_contract(self):
        c = Curve([1], [0.98])
        calls = [
            lambda: Curve([1], [1], "missing"),
            lambda: Curve([1], [1], extrapolation="linear"),
            lambda: Curve([1], [1], conventions=42),
            lambda: Curve([], []),
            lambda: Curve.from_zero_rates([1, 2], [0.1]),
            lambda: Curve.from_zero_rates([1], [-1], compounding="annual"),
            lambda: c.forward(0, 1, "invalid"),
            lambda: Conventions(currency="e1"),
            lambda: Conventions(day_count="unknown"),
            lambda: Conventions(valuation_date="tomorrow"),
            lambda: year_fraction(date(2025, 1, 1), date(2024, 1, 1)),
            lambda: parametric_rates([-1], [1, 1, 1], [2]),
            lambda: validate(c, c, [0.5, 1], {"discount": -1}),
            lambda: compare(c, c, [1, 0.5]),
        ]
        for call in calls:
            with self.subTest(call=call), self.assertRaises((ValueError, TypeError)):
                call()
        self.assertAlmostEqual(c.forward(0, 1, "simple"), 1 / 0.98 - 1)

    def test_calibration_and_valuation_boundaries(self):
        c = Curve([1], [0.98])
        calls = [
            lambda: present_value(c, [1], [1, 2]),
            lambda: bootstrap([], 0),
            lambda: bootstrap([Instrument((1, 2), (1, -1), 2)]),
            lambda: floating_leg_pv(c, c, [0], [1], [0.8], [1], [1]),
            lambda: rate_risk(c, lambda c: 1, 0),
            lambda: market_quote_sensitivity([], lambda c: 1, -1),
            lambda: deposit(-1, 1, 0.01),
            lambda: RateInstrument("zero", 1, 0, (1, 2), (1, 1)),
            lambda: RateInstrument("zero", 1, 0.1, (1,), (1,)),
            lambda: RateInstrument("swap", 1, 0, (1,), (0,)),
            lambda: quote_risk([1], lambda x: x, lambda y: y, [1], ["bad"]),
            lambda: quote_risk([1], lambda x: x, lambda y: y, [], []),
            lambda: stress_shapes([2, 1], 1),
            lambda: portfolio(
                [Position("p", "EUR", lambda a, b: 1)],
                Curve([1], [1], conventions={"currency": "USD"}),
                c,
                "EUR",
                {},
            ),
        ]
        for call in calls:
            with self.subTest(call=call), self.assertRaises(ValueError):
                call()
        for k, v in stress_shapes([1], 10).items():
            self.assertEqual(len(v), 1)
        rows = economic_checks(c, [1], instruments=(Instrument((1,), (1,), 0.8),))
        self.assertEqual(rows[-1]["verdict"], "FAIL")

    def test_report_boundaries(self):
        c = Curve([1], [0.98])
        d = Curve([1], [0.98], conventions={"currency": "USD"})
        e = Curve([1], [0.98], conventions={"currency": "EUR"})
        for call in (
            lambda: attribution(d, e, [1], [1]),
            lambda: economic_checks(c, [0]),
            lambda: snapshot(c, [1, 1], "v", "s"),
            lambda: snapshot(c, [1], "v", "s", {"zero": [1]}),
            lambda: regression({}, {}, {}),
        ):
            with self.assertRaises(ValueError):
                call()
        self.assertNotIn("parallel", attribution(c, Curve([2], [0.98]), [1], [1]))
        report = compare(c, c, [0.1, 1.0])
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                write_report(report, Path(tmp) / "bad.xml")
            with self.assertRaises(SystemExit):
                main([str(Path(tmp) / "missing"), "unused.json"])

    def test_sampling_boundaries(self):
        def reject(q):
            raise ValueError("no admissible calibration")

        result = simulate([0], [[1]], reject, lambda c: c, 4, 1)
        self.assertEqual(result["failures"], {"no admissible calibration": 4})
        self.assertIsNone(result["pointwise_quantiles"])
        custom = simulate(
            [0],
            [[1]],
            lambda q: q,
            lambda c: c,
            3,
            1,
            sampler=lambda rng, m, s, n: np.ones((n, 1)),
        )
        assert_allclose(custom["samples"], 1)
        for call in (
            lambda: simulate([1], [[1]], sum, sum, 0, 1),
            lambda: simulate([1], [[1]], sum, sum, 3, 1, lambda *a: []),
            lambda: pca([[1]]),
            lambda: pca([[1], [1]], correlation=True),
            lambda: pca([[1], [1]]),
            lambda: history([], [], [1], 2),
            lambda: fit_parametric([1], [1], []),
            lambda: fit_parametric([1], [1], [[1, 2, 3, 4]]),
            lambda: fit_parametric(
                [1, 2, 3, 4], [1, 2, 3, 4], [[1, 2, 3, 4]], weights=[1, -1, 1, 1]
            ),
        ):
            with self.assertRaises(ValueError):
                call()
        dates = ["2025-01-01", "2025-01-02", "2025-01-03"]
        for contexts in (
            ({"valuation_date": "2025-01-02"}, {}, {}),
            ({"currency": "USD"}, {"currency": "EUR"}, {}),
        ):
            with self.assertRaises(ValueError):
                history(
                    dates, [Curve([1], [0.98], conventions=m) for m in contexts], [1], 2
                )

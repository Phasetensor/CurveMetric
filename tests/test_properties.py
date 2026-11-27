import unittest
import numpy as np
from hypothesis import given, settings, strategies as st
from curvemetric import Curve
from benchmarks.run import METHODS


class CurveProperties(unittest.TestCase):
    @settings(max_examples=120, deadline=None, derandomize=True)
    @given(
        st.sampled_from(METHODS),
        st.lists(st.floats(-0.15, 0.15), min_size=1, max_size=12),
        st.floats(0.01, 0.98),
    )
    def test_discount_forward_identity(self, method, rates, fraction):
        t = np.arange(1, len(rates) + 1, dtype=float)
        curve = Curve.from_zero_rates(t, rates, method)
        np.testing.assert_allclose(curve.zero(t), rates, atol=1e-13)
        end = t[-1]
        mid = fraction * end
        ratio = np.exp(-curve.forward(mid, end) * (end - mid))
        self.assertAlmostEqual(
            curve.discount(mid) * ratio, curve.discount(end), places=11
        )


class CalibrationProperties(unittest.TestCase):
    @settings(max_examples=50, deadline=None, derandomize=True)
    @given(st.floats(0.01, 2.0), st.floats(0.01, 2.0), st.floats(0.001, 0.9))
    def test_correlated_covariance_matches_quadratic_form(self, x, y, rho):
        from curvemetric.numerics import propagate

        sigma = [[x * x, rho * x * y], [rho * x * y, y * y]]
        result = propagate([[1.0, -1.0]], sigma)
        self.assertAlmostEqual(
            result["covariance"][0, 0], x * x + y * y - 2 * rho * x * y, places=10
        )

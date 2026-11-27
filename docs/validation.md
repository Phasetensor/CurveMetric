# Validation and sensitivities

    from curvemetric import Curve, Conventions, validate
    ctx = Conventions("2025-01-02", "EUR", "ACT/365F")
    curve = Curve.from_zero_rates([1, 3], [.02, .03], conventions=ctx)
    result = validate(curve, curve.shocked(.2), [1, 2, 3], {"zero_bp": .5})
    assert result["verdict"] == "PASS"

A known mismatch in date, currency or day count prevents comparison. Missing metadata yields UNKNOWN in validation. A measured breach takes precedence over missing evidence. Tolerances bound the maximum absolute deviation on the supplied grid. Discount units and basis points are separate. Input compounding is normalized when the curve is built.

Instantaneous forward is the analytic derivative of minus log discount. At interior pillars use the right derivative, at the last pillar the left derivative, and strictly outside use the configured extrapolation policy.

For the fixed-cash-flow bootstrap, calibration_jacobian returns the derivative of pillar discounts with respect to full prices. The price derivative with respect to each pillar log discount is the sum of discounted cash flows times their log-linear interpolation weights. Solving the price Jacobian system and scaling by pillar discounts gives the inverse sensitivity. market_quote_sensitivity independently shifts a single input price up and down, recalibrates and returns the central PV derivative per unit full price.

from_vintage accepts a VintageCheck VintageIndex, ordered (time, series, period) triples and an offset-aware decision timestamp. Supply decimal continuously compounded rates. The returned pair contains the curve and the exact release evidence for every pillar. Missing eligible quotes raise ValueError.

## Scientific benchmarks

![Interval forward error by interpolation method](forward-error.svg)

The comparison uses analytical interval forwards for a synthetic humped curve with five pillars. [Numerical results](../benchmarks/results.csv).

![Median instantaneous forward runtime](runtime.svg)

Seven warm wall-clock samples per operation and a separate tracemalloc measurement cover curve construction, discount and instantaneous forward evaluation. Memory records peak Python-traced allocations, which can exclude native allocations. Hardware, dependency versions and workload dimensions appear in the [performance CSV](../benchmarks/performance.csv). Run from the repository root:

    PYTHONPATH=. python benchmarks/performance.py > benchmarks/performance.csv
    Rscript docs/figures.R

CI runs Ruff and Mypy on the package and measures branch-inclusive coverage for each Python version. Coverage JSON is attached to each validation run. The property suite checks the forward-discount identity and pillar recovery across generated signed-rate curves. QuantLib comparisons include two day counts, positive and negative rates, and non-flat log-linear discount structures.

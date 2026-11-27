# Public API and numerical conventions

All times are year fractions from a common valuation date. Users align dates, currencies, collateral assumptions and day counts before comparison. Rates are decimal and shocks are basis points. Cash-flow amounts are in the user's currency.

| Entry point | Contract |
| --- | --- |
| Curve(times, discounts, method, extrapolation) | Positive finite discount factors and strictly increasing positive times. The origin has discount 1. Negative rates and increasing discounts are admissible. |
| Curve.from_zero_rates | Accepts continuous, annual or simple compounding via the compounding keyword. |
| discount(t), zero(t), forward(start,end) | Scalar or array evaluation. Zero and interval forward outputs are continuously compounded. Forward also supports simple compounding. Zero requires positive maturity. |
| year_fraction | ACT/365F and ACT/360 using actual days. |
| parametric_rates | Nelson–Siegel or Svensson spot rates given beta coefficients and positive decay times. Sample these rates to construct curve pillars. |
| compare(reference,candidate,grid) | Candidate minus reference. Discount errors are dimensionless. Zero and forward errors are in bp. Forwards cover successive grid intervals starting at zero. |
| present_value | Sum of amount times discount for supplied payment times. |
| bootstrap | One new pillar per instrument, solving log discount on [-100,100] with log-linear interpolation. Instruments have positive prices, nonnegative payments and positive final redemption. Include coupons, accruals and principal in the cash flows. Quotes are full prices. |
| floating_leg_pv | Project each coupon using the projection discount ratio, add spread times accrual and discount at payment time. Excludes principal. |
| Curve.shocked, stress | Shift continuously compounded pillar zero rates, interpolate again and report scenario PV minus base PV. A scalar is parallel. A vector supplies one shift per pillar. |
| rate_risk | Central difference PV loss per +1 bp, parallel and at each pillar. Bumps are in zero-rate space. To measure quote sensitivity, perturb input prices and repeat bootstrap. |
| from_quantlib | Sample discounts on the source term structure's own time axis. Interpolation between sampled pillars follows the selected CurveMetric method. |
| write_report, to_frame | Export results as JSON, CSV, HTML or optional pandas DataFrame. |

## Interpolation

Write Y(t) = -log D(t). Log-linear discount and piecewise-constant forward are mathematically equivalent and share an implementation. Linear zero interpolates continuous zero rates and holds the first rate to the origin. Natural cubic spline and PCHIP interpolate Y including the origin. Monotone-convex integrates piecewise quadratic forward deviations using maturity-weighted knot forwards and one-sided endpoint estimates. This implementation permits signed forwards and omits the optional positivity clamp. Splines can introduce extrema between knots.

The default extrapolation policy rejects maturities beyond the last pillar. Flat-zero extrapolation extends the last continuous zero. Negative times are rejected. Comparisons use a strictly increasing positive grid of at least two maturities. MAE and RMSE weight grid points equally. L1 and L2 use trapezoidal quadrature on sampled absolute or squared errors over the first to last grid point. L2 takes the square root. Forward metrics use interval forwards labelled by their right endpoints.

## Benchmark interpretation

The analytical families are constant, rising, inverted, sinusoidally humped and negative-rate curves. A semiannual coupon schedule with principal 100 fixes the PV scale. Signed PV error uses interpolated minus analytical valuation. The boundary test extends the last zero to year 11 against the analytical continuation. Results quantify interpolation and extrapolation under these assumptions. They are synthetic examples rather than market calibration evidence.

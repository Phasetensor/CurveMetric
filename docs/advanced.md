# Advanced curve validation — development edition

The public v1.1 API remains available. New functions live in the four modules below. All examples use synthetic inputs, decimal continuously compounded zero rates and explicit year fractions. Financial interpretation requires aligned reference dates, currencies, collateral and accrual clocks.

## Reproduce the experiments

    python -m pip install '.[quantlib,tables]' vintagecheck hypothesis
    python -m unittest discover -s tests -v
    PYTHONPATH=. python benchmarks/advanced.py > benchmarks/advanced.csv
    Rscript docs/advanced-figures.R

![Calibration, uncertainty, historical and portfolio experiments](advanced-figures.svg)

## Calibration stability and error propagation

Let J be the derivative of instrument quotes with respect to pillar discounts. For fixed payments and log-linear interpolation, element (i,j) is the sum of each discounted payment times its interpolation weight on pillar j, divided by that pillar discount. The existing calibration_jacobian returns the inverse mapping for an identifiable square bootstrap. The new analytics.direct_jacobian computes J directly from the cash flows.

    from curvemetric import Instrument
    from curvemetric.numerics import calibration_report, propagate, stability
    quotes = [Instrument((1.,), (1.,), .98), Instrument((1., 2.), (.02, 1.02), 1.)]
    report = calibration_report(quotes)
    uncertainty = propagate(report["inverse"], [[1e-6, 3e-7], [3e-7, 2e-6]])

numerics.stability decomposes the scaled matrix diag(1/qscale) J diag(pscale) by SVD. The default relative cutoff is machine epsilon times the larger matrix dimension. It estimates numerical rank in floating-point arithmetic. Choose quote and parameter scales in their physical units. The weak direction and unresolved directions use scaled parameter coordinates. For a quote perturbation it returns a truncated minimum-norm least-squares parameter change and the unexplained quote residual. Redundant instruments can reduce residual noise while leaving parameter directions unidentified.

For output gradient H and quote-to-parameter map G, the delta covariance is (HG) Σ (HG)ᵀ. observable_jacobian estimates H by central relative discount bumps. propagate accepts positive semidefinite covariance, rejects materially indefinite or asymmetric inputs, and reports Euler contributions by input. Correlation can produce negative contributions. Compare uncertainty across several bump sizes near interpolation regime boundaries. An identifiable weighted parametric fit uses a weighted least-squares influence map, not the square bootstrap inverse.

## Instrument model and risk units

portfolio.RateInstrument uses explicit increasing payment times and positive accrual fractions. Spot zero coupons quote discount factors. Fixed bonds quote full price per unit principal with coupon rate times accrual plus redemption. Spot deposits quote (1/D−1)/accrual. A FRA quotes the simple forward from the projection discount ratio. A swap quotes the sum of discounted projected coupon growth divided by the fixed annuity. The supplied schedule is common to both legs, payment is at period end and the first floating period begins at the specified start. This subset excludes stubs inferred from calendars, different leg schedules, exchange of principal, past fixings, payment lags and overnight compounding conventions.

calibrate_market solves one terminal log discount per quote. Its optional external discount curve is fixed while calibrating projection-dependent FRAs and swaps. quote_risk recomputes both sides of each quote bump at two sizes. Derivatives are per native quote unit. Rate PV01 is the signed PV change for +1 bp. The original rate_risk convention reports PV loss for a positive node shift. Prices and discounts have derivatives per unit price and per unit discount respectively. Scenario P&L is fully repriced.

## Interpolation, attribution and regression

numerics.interpolation_audit evaluates each pillar interval separately at two resolutions. It checks discounts at pillars, local overshoot, sampled curvature, changes of direction, interval derivative errors and one-sided instantaneous forward jumps. Spline and PCHIP stationary points come from polynomial derivative roots. Sampled extrema elsewhere can miss a narrow excursion. extrapolation_sensitivity compares flat terminal zero and flat terminal forward continuations beyond observed support.

model_validation.attribution sums exact fixed-payment changes CF × (Db−Da) by payment and maturity. With compatible nodes and interpolation it decomposes the linearized node exposure into a constant shift (arithmetic mean of node shifts) and a shape change. The residual reconciles to full repricing. dual_attribution changes each curve role in isolation and reports the two-role interaction. In sequential attribution that interaction would depend on ordering.

snapshot stores numerical outputs, grid, source, version and curve conventions as JSON-compatible values. Include priced instruments, sensitivities or calibration residuals under stable, unit-labelled names in extra. regression compares matched vectors by maximum absolute error. An unmatched grid, convention or series yields UNKNOWN for that comparison. economic_checks returns bounded evidence for a finite set of identities and optional full-price repricing. Nonnegative interval rates are a user-selected economic assumption. Passing these conditions cannot establish general absence of arbitrage.

## Statistical and historical assumptions

statistics.simulate uses a seeded multivariate Gaussian in native quote units unless a user supplies a sampler. The calibration and vector-valued evaluation callables define the observations. It reports pointwise scenario quantiles and standard errors of conditional means. Failed calibrations remain in the denominator of failure frequency. Their exclusion from output distributions can bias means and tails. These are neither simultaneous bands nor confidence limits for unknown true rates.

statistics.history samples curves at common maturities and records absolute changes, elapsed days, historical shocks and rolling covariances. No time scaling or imputation is implicit. Supply curves built with from_vintage as of their actual observation timestamps and retain its release evidence alongside the history. statistics.pca centers observations, optionally standardizes maturity columns and decomposes by SVD. Eigenvalues use n−1. Scores times loadings restore the standardized change before reversing the scale. The sign of each loading is chosen by its largest absolute element. Repeated eigenvalues make individual axes non-unique. rolling_factors reports eigenvalue gaps, realized variance and principal angles between successive retained subspaces. Use trailing windows for descriptive regime diagnostics. No predictive factor names or banking compliance classifications are assigned.

fit_parametric estimates Nelson–Siegel or Svensson coefficients and decay times by weighted nonlinear least squares. Multiple initial guesses and either trust-region reflective or dogleg steps are supported. Decay parameters have a positive lower bound. Compare convergence, residuals, singular values and held-out maturity errors. Tiny residuals can coexist with weakly identified decays, particularly for near-flat curves or similar Svensson decay parameters. Maturity holdout measures interpolation performance, not future predictive performance.

## Portfolio conventions

portfolio.portfolio accepts valued positions in one stated currency. The valuation callable explicitly receives discount and projection curves. It returns instrument values, each role's key-rate DV01, joint first-order parallel exposure, factor P&L and scenario repricing. Factor rows are in basis points, ordered first by discount pillars then projection pillars. Pass a portfolio-valuing callable to quote_risk for calibrated portfolio quote exposures. multicurve returns role-specific dependencies and compatibility of dates, currency, day count and explicitly supplied collateral identifiers. Different clocks may be economically compatible after a documented conversion outside this year-fraction model.

## Selected results and limitations

In 2,000 Gaussian quote draws with quote standard deviation 0.01, the simulated/linear zero-rate standard deviation ratio at year three was 1.003. At standard deviation 0.25 it rose to 1.103 among successful calibrations, and 10 of 2,000 draws failed. Two retained components reconstructed a noiseless two-factor dataset to maximum absolute error 1.34e−15. The zero-coupon PV bump experiment uses payments at pillars, so its small bump differences primarily measure rounding. Runtime and tracemalloc peaks depend on the Python runtime and machine. No production market dataset or OIS reference engine was used.

[Data and results](../benchmarks/advanced.csv) · [NIST uncertainty propagation](https://www.nist.gov/pml/nist-technical-note-1297/nist-tn-1297-appendix-law-propagation-uncertainty) · [BIS zero-coupon yield curve methods](https://www.bis.org/publ/bppdf/bispap25.htm) · [OpenGamma market quote sensitivities](https://strata.opengamma.io/apidocs/com/opengamma/strata/pricer/sensitivity/MarketQuoteSensitivityCalculator.html)

Historical storage is available through statistics.archive_history and read_history. The JSON archive retains exact pillars, interpolation, extrapolation, conventions, observation dates and source identifiers. Retain the corresponding vintage release records for reproducibility. portfolio.cross_curve_sensitivity evaluates the mixed directional derivative by the four combinations of opposite role-specific shocks. Units are PV per squared multiplier of the supplied shock vectors. CI independently compares the documented annual fixed-coupon bond model with a QuantLib discounted fixed-rate bond including its accrual schedule.

For an overdetermined full-column-rank model with fixed positive diagonal fitting weights W, least_squares_influence obtains G from the thin SVD of √W J. The resulting map minimizes the weighted linearized residual. Pass G and the actual quote covariance separately to propagate. A singular quote covariance is admissible even when it cannot define inverse-variance fitting weights. For a nonlinear model this Gauss–Newton response neglects residual-weighted second derivatives; recalibration experiments are needed when residuals are large or parameter bounds bind. Unidentified parameterizations raise an error for inference on the full parameter vector.

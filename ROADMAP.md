# CurveMetric roadmap

| Milestone | Implemented scope | Reproduction |
| --- | --- | --- |
| v0.1.0 | Discount, zero and interval forward curves, six interpolation choices, comparison metrics and cash-flow pricing | Run the analytical benchmark and the CLI example. |
| v0.2.0 | Fixed-cash-flow bootstrap, repricing, central-difference sensitivities, stress scenarios and optional QuantLib sampling | Run calibration, risk and optional integration tests. |
| v0.3.0 | Separate projection and discount curves, key-rate DV01, perturbation experiments and HTML/CSV/JSON reporting | Run projection, stress and report tests. Inspect the perturbation field in benchmark results. |
| v1.0.0 | Public API, numerical conventions, deterministic benchmark dataset and validation suite | Install the package and follow README reproduction commands. |

The milestones describe the cumulative source implementation. See the repository releases and package index for distribution status.

## Advanced internal milestones

Status uses Planned, Implemented, Tested, Validated (against a stated reference), Released and Blocked. The development candidate uses 1.x additive APIs. None of these four internal milestones is independently published.

| Milestone and module | Implementation | Reference or acceptance test | Status and scope |
| --- | --- | --- | --- |
| 1.2 Stability | numerics.stability, analytics.direct_jacobian | rank-one system, scaled diagonal, controlled residual | Validated on synthetic matrices |
| 1.2 Propagation | numerics.propagate, observable_jacobian | correlated singular covariance, MC comparison | Validated locally to first order |
| 1.2 Bootstrap | numerics.calibration_report | analytical coupon Jacobian and failed bracket | Tested for full prices |
| 1.2 Interpolation | numerics.interpolation_audit, extrapolation_sensitivity | six methods, three signed-rate families | Tested on finite grids |
| 1.3 Market risk | portfolio.calibrate_market, quote_risk | five instrument forms, external discounting | Validated for documented schedules |
| 1.3 Attribution | model_validation.attribution, dual_attribution | payment identity and interaction reconciliation | Validated on synthetic payments |
| 1.3 Regression | model_validation.snapshot, regression | exact match, breach and missing series | Tested |
| 1.3 Arbitrage diagnostics | model_validation.economic_checks | negative-rate controls and failed repricing | Tested under explicit policies |
| 1.4 Monte Carlo | statistics.simulate | normal variance, failure frequency, failed draws | Validated for seeded examples |
| 1.4 PCA | statistics.pca, rolling_factors | rank-one and rank-two reconstruction | Validated on synthetic factors |
| 1.4 History | statistics.history and existing VintageCheck adapter | irregular spacing and dated-curve checks | Tested on synthetic history |
| 1.4 Parametric fit | statistics.fit_parametric | two optimizers and two known model families | Validated on synthetic rates |
| 1.5 Multi-curve | portfolio.multicurve, calibrate_market | projection calibration with fixed discount curve | Tested on supported schedules |
| 1.5 Portfolio | portfolio.portfolio | position aggregation, currency constraint and scenario reconciliation | Tested |
| 1.5 Stress | portfolio.stress_shapes, historical and PCA shock arrays | tenor shocks and full repricing | Tested for illustrative shocks |

## Release checklist

Baseline main 68aa971 and GitHub release v1.1.0. Baseline CI reran 17 tests on 3.11–3.13. Python 3.12 covered 317/344 statements and 86/110 branches. Ruff, Mypy and dependency resolution passed. The public PyPI JSON endpoint returned 404 for 1.1.0. Therefore an artifact hash match for that version was unavailable. [Baseline job](https://github.com/Phasetensor/CurveMetric/actions/runs/45996934356/job/140498566017).

Before final publication require passing branch checks, separate statement and branch coverage thresholds, wheel and sdist validation, a clean external installation, and project-owner approval. When approved, publish an unused release version and verify both distribution hashes and installation from PyPI. OIS projection, cross-currency FX aggregation and jurisdiction-specific IRRBB scenarios are outside the verified scope.

The baseline GitHub tag v1.1.0 resolves to 56a1a02. The development candidate branches from the later main commit 68aa971. Release assets exist on GitHub. Public PyPI verification of v1.1.0 could not proceed past the HTTP 404 lookup. These are distinct distribution states.

## Execution ledger

| Checkpoint | Commit | Executed evidence |
| --- | --- | --- |
| Audit | 7657dbc | 17 tests per Python version, package-index lookup, separate branch and statement counts |
| Internal 1.2–1.5 implementation | 865b309 | Fifteen modules implemented as cumulative changes; tests/test_advanced.py maps synthetic reference cases to each module |
| Benchmark consolidation | bd28618 | Reproducible run data in benchmarks/advanced.csv, generated scientific figures and adverse scenarios |
| Validation and packaging | 0c1be78 | Separate coverage gates, source manifest, wheel install outside source and Twine checks |
| Expanded independent checks | 26dc8cc | 33 tests per Python version including direct QuantLib bond valuation, property tests, covariance and PCA reference cases |
| API and optional dependency review | 4cf83fb | Python 3.12 measured 99.490% statement coverage and 98.347% branch coverage; see CI for per-module missing lines |

The advanced milestones share one cumulative test suite and coverage denominator. There is no separate per-milestone coverage estimate. Version 1.5.0.dev0 identifies the development distribution. Final GitHub tagging and PyPI publication remain pending owner approval and publisher authorization.

## Release decision

The project owner approved the cumulative 1.5.0 release on 2026-11-27. The release workflow validates the stable distributions before tagging. PyPI availability is tracked independently by the publishing workflow.

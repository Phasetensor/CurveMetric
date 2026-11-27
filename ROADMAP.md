# Release roadmap

| Target | Scope | Verification goal |
| --- | --- | --- |
| v0.1.0 | Curve representation, discount factors, zero and forward rates, interpolation, curve comparison, input validation and pricing impact | Reproduce an analytical reference curve, compare interpolants on a common maturity grid and measure the change in present value for a fixed cash-flow schedule. Publish reproducible benchmarks. |
| v0.2.0 | Bootstrapping, calibration diagnostics, sensitivities, stress scenarios and optional QuantLib integration | Reprice calibration instruments and compare sensitivities with independently calculated reference values under documented conventions. |
| v0.3.0 | Multi-curve analysis, key-rate risk, numerical stability and reporting | Exercise separate projection and discount curves and report how tenor-specific shocks affect valuation. |
| v1.0.0 | Stable public API, consolidated benchmarks, scientific documentation and validation | Publish the API contract, assumptions, benchmark inputs and results so users can reproduce validation from a clean environment. |

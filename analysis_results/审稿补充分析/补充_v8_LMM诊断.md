# Supplement_v8_LMM Diagnostic Report

Source file: `H2_语域调节_LMM.txt`

## H2a Style-Wrapping Sub-Model

| Diagnostic Metric | Value | Judgment |
|:---|:---|:---|
| Convergence status | Converged: Yes | ✓ Normal |
| Observations | 566 | |
| Groups | 19 | |
| Group size | 29–30 (mean 29.8) | Near-equal groups |
| Residual variance (Scale) | 0.7959 | |
| **Random-intercept variance (Group Var)** | **0.026** | Borderline low, but > 0 |
| Random-intercept SE | 0.019 | |
| Singular fit? | No (Group Var > 0, not at boundary) | ✓ Non-singular |

**Conclusion**: H2a LMM converged normally; random-intercept variance 0.026 is low but has not reached the singular-fit threshold. Fixed-effect estimates are reliable.

## H2b Ironic-Wrapping Sub-Model

| Diagnostic Metric | Value | Judgment |
|:---|:---|:---|
| Convergence status | Converged: Yes | ⚠ Formal convergence but substantively singular |
| Observations | 299 | |
| Groups | 10 | |
| Group size | 29–30 (mean 29.9) | Near-equal groups |
| Residual variance (Scale) | 0.6986 | |
| **Random-intercept variance (Group Var)** | **0.000** | ❌ Singular fit |
| Intercept SE | 5,447,981.263 | ❌ Extreme inflation (numerical overflow) |
| Log-Likelihood | inf | ❌ Anomalous likelihood |

**Conclusion**: H2b LMM exhibits a **singular fit** — random-intercept variance is estimated at 0 (boundary solution), meaning the model has effectively degenerated to a fixed-effects-only model. The intercept SE is extremely inflated (>5 million), confirming this. Although fixed-effect point estimates may still be roughly reliable (because between-group variance is minimal), standard errors are likely underestimated.

**Root cause**: Only 10 groups, each with ~30 observations, and minimal between-group variance → the ML estimator pushes the random-effect variance to the boundary.

**Recommendation**: Paper v8 should note that H2b LMM exhibits singular fitting and report this result as robustness evidence rather than the primary test. Alternatively, switch to OLS with cluster-robust SE as a substitute.

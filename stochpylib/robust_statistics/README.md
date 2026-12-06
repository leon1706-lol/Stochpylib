# stochpylib.robust_statistics

Outlier-resistant estimators, natively on numpy/scipy. 28 public names across five
submodules:

- Robust location: trimmed/winsorized means, median (Maritz-Jarrett SE, a
  distribution-free order-statistic CI), Hodges-Lehmann, L/M/R-estimators.
- Robust scale: MAD, Qn, Sn, IQR, and a Huber/biweight/tau/Qn/Sn dispatcher.
- High-breakdown regression: Theil-Sen, Siegel repeated medians, RANSAC, FAST-LTS,
  FAST-S+MM, Huber.
- Robust covariance: FAST-MCD, MVE, OGK, robust correlation.
- Covariance shrinkage: Ledoit-Wolf, OAS, constant correlation.
- Resampling: i.i.d./wild/block/stationary bootstraps.

Location/scale estimators and regressors reuse
`stochpylib.statistics.EstimateResult`/`RegressionResult` rather than defining new
result types.

**Status:** implemented & tested (28/28 spec names).

## Files

- `_common.py` — private helpers: seeded RNG, `_kth_pairwise`/`_kth_cross_diff` (exact for
  small n, an O(n log n) monotone bisection above it, used by Hodges-Lehmann/Qn/R-estimator
  confidence intervals), the M-estimator psi/weight family (Huber, Tukey biweight, Hampel,
  Andrews, Cauchy, Welsch, Fair, logistic), `_m_scale` (S-scale fixed point),
  `_huber_proposal2` (Huber 1981 joint location/scale, transcribed from
  `statsmodels.robust.scale.Huber` to match it exactly), `_tau_scale`/`_biweight_midvariance`
  (M-scales), `_chi2_consistency` (MCD/MVE/OGK raw-scatter correction), `_subsets`/
  `_weiszfeld` (randomized subsampling, spatial median).
- `_base.py` — `RobustEstimator` (location/scale: `fit(x)`, `estimate_`/`std_error_`,
  `confidence_interval()`, `to_result()` -> `EstimateResult`), `RobustRegressor`
  (`fit(X, y)`, `coef_` intercept-first, `predict`/`score`/`conf_int`/`to_result()` ->
  `RegressionResult`), `RobustCovarianceEstimator` (`location_`/`covariance_`,
  `mahalanobis()`, `outliers()`), `Resampler` (the shared base of the four bootstraps).
- `location.py` — `TrimmedMean`/`WinsorizedMean` (Tukey-McLaughlin SE), `Median`
  (Maritz-Jarrett SE, order-statistic CI), `HodgesLehmann` (one/two-sample, Hollander-Wolfe
  signed-rank/rank-sum CI), `L_Estimator` (trimean/Gastwirth/midhinge/trimmed/winsorized/
  callable/explicit weights), `M_Estimator` (Huber-family IRLS, H1 asymptotic SE, matches
  `statsmodels.RLM` exactly), `R_Estimator` (Wilcoxon score exactly equals `HodgesLehmann`;
  sign score exactly equals the median; normal/van-der-Waerden scores via root-finding).
- `scale.py` — `MedianAbsoluteDeviation`/`IQR_Scale` (match `scipy.stats` exactly),
  `Qn_Estimator`/`Sn_Estimator` (Rousseeuw & Croux 1993; `Qn_Estimator` matches
  `statsmodels.robust.scale.qn_scale` exactly -- no small-sample correction beyond the
  asymptotic constant, matching that oracle's own convention), `RobustStd` (dispatcher:
  mad/qn/sn/iqr/huber/biweight/tau).
- `regression.py` — `TheilSenRegression` (simple regression matches
  `scipy.stats.theilslopes` exactly including its Sen 1968 CI; multiple predictors via the
  spatial median of random `p+1`-point subset fits), `SiegalRegression` (+ `SiegelRegression`
  alias; matches `scipy.stats.siegelslopes` exactly; one predictor only), `RANSACRegression`
  (adaptive trial-count stopping; default residual threshold from a Theil-Sen pilot fit's
  MAD, not the raw response -- see Known limitations), `LTS_Regression` (FAST-LTS with exact
  h-subset enumeration below 5000 subsets), `MMRegression` (FAST-S scale-equivariant start +
  one M-step at fixed scale), `HuberRegression` (matches `statsmodels.RLM` with
  `M=HuberT()`, `scale_est="mad"`, `cov="H1"` exactly).
- `covariance.py` — `MCD`/`MVE` (exact subset enumeration below 5000 subsets, else FAST
  resampling with concentration/volume-shrinking steps; chi-square consistency-corrected,
  reweighted by default), `OGK` (Maronna & Zamar 2002 pairwise orthogonalization, composed
  over `n_iter` passes), `RobustCovariance`/`RobustCorrelation` (dispatchers; the rank
  correlations reuse `stochpylib.copulas._utils.kendall_tau_estimate`/
  `spearman_rho_estimate` rather than reimplementing them), `CovShrinkage` (Ledoit-Wolf
  toward identity/diagonal/constant-correlation targets, OAS, or a fixed intensity; the
  identity-target Ledoit-Wolf path matches `financial_stochastics.CovarianceEstimation`
  exactly).
- `bootstrap.py` — `RobustBootstrap` (any callable, `RobustEstimator` instance, or named
  statistic; percentile/basic/normal/BCa intervals), `WildBootstrap` (Rademacher/Mammen/
  normal/Webb multipliers on regression residuals, refitting OLS or any `RobustRegressor`),
  `BlockBootstrap` (moving/circular/nonoverlapping blocks), `StationaryBootstrap`
  (Politis-Romano geometric block lengths).

## Conventions

- **Result objects reused, not reinvented.** `RobustEstimator.to_result()` returns a
  `statistics.EstimateResult`; `RobustRegressor.to_result()` returns a
  `statistics.RegressionResult` — this module's siblings of `bayesian.Posterior`.
- **`.fit(X, y)`/`.fit(x)` returns `self`**, fitted attributes end in `_`, every stochastic
  method takes `random_state=`.
- **`coef_` is intercept-first** when `fit_intercept=True` (matching
  `statistics.RegressionResult`), so `coef_[1:]` are the slopes.
- **Exact enumeration below 5000 subsets, seeded resampling above it.** `MCD`/`MVE`/
  `LTS_Regression` and multi-predictor `TheilSenRegression` all follow this rule; `MCD`/`MVE`
  additionally apply the chi-square raw-scatter consistency correction (`_chi2_consistency`)
  both to the raw fit and to the reweighted refit.
- **Scale estimators report the sigma scale by default** (`normal=True` multiplies the raw
  statistic by its Gaussian consistency constant); pass `normal=False` for the raw statistic.

## New in V0.20.5

- **`MCD`/`MVE`/`OGK(finite_sample=True)`** apply a simulation-calibrated finite-sample consistency factor; the exhaustive subset search runs up to `_EXHAUSTIVE_MAX_SUBSETS = 5000` and beyond that the full **FAST-MCD / FAST-LTS nested extension** is used (with `exact_fit_` detection).
- **`TheilSenRegression` / `SiegelRegression`** give bootstrap `std_errors_` / `conf_int_` for any number of predictors; **`R_Estimator`** finds its exact root over the candidate set.
- **`Sn_Estimator`** in `O(n log n)`, **`Qn_Estimator`** and the Hodges-Lehmann estimators by exact order-statistic selection (no bisection fallback); **`M_Estimator`/`MMRegression`/`HuberRegression`** accept a callable `psi` (or `{psi, rho, weight, psi_prime}`), and `HuberRegression(scale="huber")` updates its scale.

## New in V0.21.0

- `RobustBootstrap`, `WildBootstrap`, `BlockBootstrap`, `StationaryBootstrap` and the scale-estimator bootstrap standard errors resample in parallel chunks (default from the options (`stochpylib.utils.options`, see [`development/performance.md`](../../development/performance.md))); results are identical for any worker count.

## Notes

- `RANSACRegression`'s default `residual_threshold` comes from a Theil-Sen pilot fit's MAD; pass `residual_threshold=` explicitly when the response's own spread reflects the slope.
- `OGK` is not affine equivariant by construction (the Gnanadesikan-Kettenring pairwise approach), unlike `MCD`/`MVE`.
- Above 5000 candidate subsets the subset search is the reference FAST algorithm (random starts with concentration steps), which is the standard practice, not an exhaustive enumeration.

Spec: vault `Modules/robust_statistics.md` (private). Tests:
`tests/robust_statistics/tests.py` (oracles: `scipy.stats`, `statsmodels`, brute-force
enumeration, `scipy.integrate`) and `tests/robust_statistics/e2e.py` (API sweep).

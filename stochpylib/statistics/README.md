# stochpylib.statistics

Classical statistical toolkit: descriptive statistics, point/interval
estimation (MLE/MOM/Bayesian conjugate/bootstrap/jackknife/delta method/
profile likelihood), hypothesis tests (z/t/chi2/F/ANOVA/MANOVA/rank tests/
normality/multiple comparisons), regression (OLS/GLM/ridge/lasso/elastic
net/quantile), and multivariate methods (PCA/factor analysis/canonical
correlation/discriminant analysis/clustering/MDS). 48 public names across
five submodules, natively on numpy/scipy — no wrapper dependencies.

**Status:** implemented & tested (48/48 spec names).

**Note:** the module name shadows the Python standard library's `statistics`
module if imported bare from inside this package's own directory — always
`import stochpylib.statistics` (or `from stochpylib import statistics`),
never a plain `import statistics` from code that also needs the stdlib
module in the same scope.

## Files

- `_common.py` — private shared helpers: normal/Student-t/chi2/F CDFs and
  quantiles via `scipy.special` (never `scipy.stats`), the Kolmogorov
  survival function, a from-scratch studentized-range CDF/quantile
  (`_ptukey`/`_qtukey`, log-space Gauss-Legendre double quadrature, matches
  `scipy.stats.studentized_range` to ~1e-11), numerical gradient/Jacobian/
  Hessian, and a jittered Cholesky factor.
- `_result.py` — `TestResult`, `EstimateResult`, `DescribeResult`,
  `RegressionResult`, and six multivariate result classes.
- `descriptive.py` — `mean`/`median`/`mode`/`variance`/`std`/`quantile`
  (all nine Hyndman-Fan interpolation types)/`iqr`/`skewness`/`kurtosis`/
  `covariance`/`correlation` (Pearson/Spearman/Kendall tau-b, tie-corrected)/
  `describe`.
- `estimation.py` — `MLE` (any `Distribution` subclass or a
  `loglik(params, data)` callable; Hessian-based standard errors), `MOM`
  (closed forms for 8 named distributions, least-squares fallback for any
  other), `bayesian_estimator` (normal-normal/beta-binomial/gamma-Poisson/
  gamma-exponential conjugate families, or a generic grid posterior),
  `confidence_interval` (mean/proportion/variance/median/mean-difference/
  correlation), `bootstrap_ci` (percentile/basic/normal/BCa),
  `jackknife`, `delta_method`, `profile_likelihood` (Wilks' theorem).
- `hypothesis.py` — `z_test`, `t_test`, `chi2_test`, `f_test` (variance
  ratio or nested-model), `ANOVA` (one-way, Welch, or two-way Type-II SS via
  nested-model comparison), `MANOVA` (Wilks/Pillai/Hotelling-Lawley/Roy with
  their F-approximations), `mann_whitney`/`wilcoxon` (exact DP null
  distributions or tie-corrected asymptotic normal), `ks_test`,
  `shapiro_wilk` (Royston 1992 AS R94), `levene`/`bartlett`, `tukey_hsd`,
  `bonferroni` (bonferroni/holm/sidak/holm-sidak/fdr_bh).
- `regression.py` — `linear_regression` (OLS/WLS, nonrobust or HC0-HC3
  sandwich SEs), `glm` (IRLS; gaussian/binomial/poisson/gamma/
  inverse_gaussian/negative_binomial families x 8 links), `logistic_regression`/
  `poisson_regression` (GLM facades), `ridge` (closed-form SVD, optional
  GCV), `lasso`/`elastic_net` (coordinate descent, warm-started paths),
  `quantile_regression` (exact LP + Koenker-Bassett kernel sandwich SEs).
- `multivariate.py` — `PCA`, `factor_analysis` (ML via profiled Jöreskog
  concentration, or iterated principal axis; varimax/quartimax rotation),
  `canonical_correlation` (with Wilks sequential-dimensionality tests),
  `discriminant_analysis` (LDA/QDA, direct Gaussian Bayes classification),
  `cluster_analysis` (k-means++ or agglomerative Lance-Williams linkage),
  `MDS` (classical Torgerson or SMACOF, metric or non-metric).

## Conventions

- Every function that returns a fitted/tested quantity returns one of the
  ten shared result classes (`TestResult`, `EstimateResult`,
  `RegressionResult`, `DescribeResult`, or a multivariate result) —
  point estimate + standard error/p-value + confidence interval, matching
  `stochpylib`'s library-wide convention (`MCResult`, `ForecastResult`).
  `TestResult.table` carries multi-row outputs (ANOVA/MANOVA/pairwise/
  multiple-testing) as a list of dicts.
- `alternative` (`"two-sided"`/`"greater"`/`"less"`) is consistent across
  every test that supports directional alternatives.
- Every stochastic function (`bootstrap_ci`, `cluster_analysis`,
  `MDS(method="smacof")`) takes `random_state=`.
- Library code never imports `scipy.stats` — every distribution CDF/PPF is
  built from `scipy.special` directly; `scipy.stats`/`scipy.cluster`/
  `statsmodels` are the test suite's independent oracles only.
- `spl show TestResult` (and `EstimateResult`, etc.) resolves to this
  module's class, since `cmd_show` walks `stochpylib.__all__` in order and
  `statistics` is the only module exporting those names.

## New in V0.20.5

- **Exact two-sample KS** (`ks_test(method="auto")`, n up to 10 000) and exact Mann-Whitney / Wilcoxon null distributions with ties and any n (float DP); `wilcoxon` honours `zero_method`.
- **`shapiro_wilk`** beyond n = 5000 by Monte Carlo (`method="mc"`, `n_mc`, `random_state`).
- **`glm`** step-halving (`converged_`, `n_iter_`), **`factor_analysis(n_starts=5)`** multi-start, and **`MDS(n_init=4)`** with a working non-metric fit.

## New in V0.21.0

- `bootstrap_ci(..., n_jobs=, parallel_backend=)` splits the resamples (and the BCa jackknife) over workers; default from the options (`stochpylib.utils.options`, see [`development/performance.md`](../../development/performance.md)). Results are identical for any worker count.

## Notes

- A GLM whose maximum likelihood lies on the boundary of the parameter space has no interior MLE; the IRLS reports non-convergence rather than a spurious solution.
- Maximum-likelihood factor analysis and non-metric MDS are multi-start local optimisers; `extras` report every start so a global optimum can be audited.

Spec: vault `Modules/statistics.md` (private). Tests:
`tests/statistics/tests.py`.

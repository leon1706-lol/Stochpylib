# stochpylib.gaussian_processes

A composable kernel zoo with exact, sparse and approximate-classification
inference: 10 covariance functions combined via `+` / `*` / `**` operator
overloading, exact GP regression, FITC/VFE sparse approximations, Laplace/EP/VI
classification, and L-BFGS hyperparameter optimization over the flattened
parameter tree.

**Status:** implemented & tested (36/36 spec names).

## Files

- `kernels/` ([README](kernels/README.md)) — RBF (incl. ARD), Matérn closed forms (nu in {0.5, 1.5, 2.5}),
  Periodic, Linear, Polynomial, RationalQuadratic, WhiteNoise, SpectralMixture,
  NeuralNetwork (RW eq. 4.29–4.31), ArcCosine — all callable and composable.
- `kernel_ops.py` — `KernelSum`/`KernelProduct`/`KernelPower`/`KernelComposition`
  with flattened `part<i>__<name>` parameter trees for optimizers;
  `kernel_matrix`, finite-difference `kernel_grad`.
- `models.py` — `ExactInference` (jittered Cholesky + analytic log-ML),
  `GaussianProcess`, `GPRegression`, `GPTimeSeriesModel`, and the spec-facing
  `GPClassification` facade over the classification engines.
- `inference.py` — binary classification engines: `LaplacePropagation`
  (RW Alg. 3.1, logit/probit), `ExpectationPropagation` (**experimental**, may
  not converge — prefer Laplace or VI), `VariationalInference`
  (Jaakkola-Jordan bound, logit only).
- `sparse.py` — FITC (`InducingPointGP`) and VFE/Titsias SGPR
  (`SparseVFE`, `SparseGaussianProcess`) in a **whitened parameterization**: all
  solves through jittered Cholesky factors; verified against a brute-force
  Titsias reference and the M=T-is-exact identity to machine precision
  (`development/Probleme.md` [23]).
- `deep_gp.py` — documented two-layer composition (sparse latent → observed).
- `hyperparams.py` — `MarginalLikelihood`, log-space L-BFGS
  `optimize_hyperparams()` walking the kernel parameter tree, `ARD`,
  `cross_validate_gp`.

## Conventions

- Models expose fluent `.fit()` returning self; predictions return means plus
  pointwise std (full covariance with `full_cov=True`); forecasts wrap in the
  shared `ForecastResult`; everything runs on native numpy/scipy.

## New in V0.20.5

- **`ExpectationPropagation`** rewritten (Rasmussen & Williams Algs. 3.5/3.6, closed-form probit moments, `log_marginal_likelihood()`); `VariationalInference` and `LaplacePropagation` corrected and given marginal likelihoods, so `optimize_hyperparams` works on every classifier.
- **`ExactInference(mean_function=...)`**: constant/linear/callable trends by GLS with the trend-uncertainty term in the predictive variance; `optimize_hyperparams` uses analytic gradients and can fit the noise.
- **Sparse GPs** fix the FITC/VFE marginal likelihood and select inducing points automatically (`inducing_points="auto"`, greedy pivoted Cholesky, `trace_residual_`); an under-sized user `Z` warns.
- **`DeepGP`**: a MAP latent-layer deep GP (a kernel per layer, hidden inputs optimised jointly with autodiff gradients, MC-propagated predictions).

## Notes

- Zero-mean (or `mean_function`) GP predictions revert to the prior under long-horizon extrapolation -- trust the growing predictive std.
- `DeepGP` is a MAP (point-estimate) latent model, not a full variational posterior over the hidden layers.

Spec: vault `Modules/gaussian_processes.md` (private). Tests:
`tests/gaussian_processes/tests.py`.

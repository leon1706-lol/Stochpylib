# stochpylib.experimental_design

Design of experiments: classical factorial/screening/response-surface designs, exact
optimal designs, space-filling designs for computer experiments, response-surface and
surrogate models, and analysis of designed experiments — 29 spec names across five
submodules, natively on numpy/scipy.

- Every design class returns a `Design` (run matrix + factor names, units, bounds,
  properties) from `generate()`.
- Surrogates and analyses fit with `.fit(...)` returning `self`.
- Both reuse the library's own result types (`statistics.TestResult`/`RegressionResult`,
  `montecarlo.MCResult`) rather than a new one.

**Status:** implemented & tested (29/29 spec names).

```python
from stochpylib.experimental_design import (CCD, FractionalFactorial, NormalPlot,
                                            ResponseSurface, SobolIndex)

ff = FractionalFactorial(5, p=1).generate()        # 2^(5-1), resolution V
ff.properties["resolution"], ff.properties["aliases"]["AB"]   # 5, ["CDE"]

ccd = CCD(2, center=5).generate()                  # rotatable central composite
X = ccd.to_natural([(150, 200), (1.0, 3.0)])       # coded -> natural units
fit = ResponseSurface(order=2, bounds=[(150, 200), (1.0, 3.0)]).fit(X, y)
fit.canonical_analysis()["nature"], fit.stationary_point()

S = SobolIndex(n_samples=4096, random_state=0).analyze(model, bounds=[(-3.14, 3.14)] * 3)
S.first_order_[0].confidence_interval()            # each index is an MCResult
```

## Files

- `_design.py` — `Design`, the one result type: `points` (`(n_runs, n_factors)`),
  `factor_names`, `space` (`"coded"` = `[-1, 1]`, `"unit"` = `[0, 1]`, `"natural"`),
  `bounds`, `kind`, `properties`, `run_order`. `np.asarray(design)` gives the points;
  `to_natural`/`to_coded`, `randomized`, `with_center_points`, `model_matrix`, and the
  quality metrics `d_efficiency`, `min_distance`, `fill_distance`, `discrepancy`,
  `max_abs_correlation`.
- `_base.py` — `DesignGenerator` (seed resolution, `generate()` storing `design_`) and
  `OptimalDesign`, the multi-start modified-Fedorov point-exchange engine over a candidate
  grid, batched over candidates through eigendecompositions of the information matrices.
- `_common.py` — model-term expansion (`"linear"`, `"interaction"`, `"quadratic"`,
  `"cubic"`, `"full"`, exponent tuples or a callable), GF(q) arithmetic for prime powers
  (behind Plackett-Burman, Graeco-Latin squares and orthogonal arrays), mutually orthogonal
  Latin squares, the CD/WD/MD/L2-star discrepancies, distance metrics, rank/correlation
  helpers.
- `classical.py` — `FullFactorial` (Yates order, mixed levels), `FractionalFactorial`
  (explicit generators or a maximum-resolution / minimum-aberration search; defining
  relation, resolution, word-length pattern, alias structure, `fold_over()`),
  `Plackett_Burman` (Sylvester and Paley constructions — the cyclic ones reproduce the
  published N = 12/20/24 generator rows), `CCD` (rotatable/orthogonal/face/inscribed alpha,
  optional fractional cube), `BoxBehnken` (3–7 factors), `LatinSquare` and `GraecoLatin`
  (with `analyze(y)` ANOVA).
- `optimal.py` — `D_OptimalDesign`, `A_OptimalDesign`, `G_OptimalDesign`,
  `I_OptimalDesign` (exact uniform moment matrix for polynomial models), `T_OptimalDesign`
  (Atkinson-Fedorov model discrimination), `BayesianDesign` (`log det(F'F + R)` for linear
  models; pseudo-Bayesian D-optimality over prior draws for nonlinear ones).
- `space_filling.py` — `LatinHypercubeDesign` (delegates to
  `montecarlo.LatinHypercubeSampling`; centred, maximin- or correlation-screened),
  `MaximinLHD` (Morris-Mitchell simulated annealing on `phi_p`), `MinimaxDesign`
  (fill-distance minimization on a Sobol reference set), `UniformDesign` (good lattice
  points minimizing a discrepancy, threshold-accepting fallback), `OrthogonalArrayDesign`
  (Bush construction over GF(s); `lhs=True` gives Tang's OA-based Latin hypercube).
- `response_surface.py` — `MetaModel` (surrogate base; instantiated directly it selects
  the best candidate by k-fold CV), `ResponseSurface` (OLS through
  `statistics.linear_regression`; stationary point, canonical analysis, steepest ascent,
  box-constrained `optimize` via `optimization.DifferentialEvolution`), `RSM_ANOVA`
  (sequential linear/interaction/quadratic SS, lack of fit vs pure error, PRESS-based
  predicted R²), `PolynomialChaos` (Legendre/Hermite bases, least-squares or tensor Gauss
  quadrature via `numerical_methods`, analytic mean/variance/Sobol indices),
  `KrigingSurrogate` (universal kriging on `gaussian_processes` kernels, GLS trend,
  trend-aware variance, expected improvement, sequential design).
- `analysis.py` — `ANOVA_DOE` (contrast SS for orthogonal two-level designs, Type II SS
  otherwise), `MainEffects`, `InteractionPlot`, `NormalPlot` (Daniel plot + Lenth's
  PSE/ME/SME), `SensitivityIndex` (Morris, SRC, PRCC, correlation), `SobolIndex`
  (Saltelli 2010 first-order, Jansen total-order, Saltelli 2002 second-order, bootstrap
  standard errors as `MCResult`s).

## Conventions

- **Coded, unit and natural spaces.** Classical and optimal designs are coded to
  `[-1, 1]` (an m-level factor is `linspace(-1, 1, m)`), space-filling designs live in
  `[0, 1]^d`; `Design.to_natural(bounds)` maps either onto real units.
- **`generate()` returns a `Design`, `.fit()` returns `self`.** Every stochastic
  generator takes `random_state=` (constructor, or a `generate()` override) and reproduces
  a design exactly from a seed. Two-level designs come in Yates standard order; call
  `Design.randomized()` for a run order.
- **Factor names skip `I`** (`A B C D E F G H J K …`): `I` is the identity word of a
  defining relation. Effect labels concatenate letters (`"AC"`); model-term labels use
  `"A*C"`.
- **No new result types beyond `Design`.** ANOVA tables are `statistics.TestResult`s,
  response-surface fits carry a `statistics.RegressionResult`, Sobol indices are
  `montecarlo.MCResult`s.
- **Delegation, not reimplementation.** Latin hypercubes come from `montecarlo`, OLS from
  `statistics`, kernels/Cholesky/hyperparameters from `gaussian_processes`, Gauss rules
  from `numerical_methods`, box optimization from `optimization`. Nothing wraps
  `scipy.stats` or `scipy.optimize` (a test enforces it).

## New in V0.20.5

- **Constructions**: `Plackett_Burman` for every multiple of 4 up to 100 (Paley I/II, Williamson order 92), `BoxBehnken` for any `k >= 3` (BIBD blocks for k = 9, 11, 13, 16), `GraecoLatin` for orders 10, 14, 18 (cyclic Bose-Shrikhande-Parker constructions; 2 and 6 are impossible).
- **`FractionalFactorial`** searches generators by exact branch and bound (`exact_`, minimum aberration with symmetry breaking and a node budget).
- **`OptimalDesign(algorithm="fedorov"|"coordinate"|"annealing")`** with `efficiency_bound_` / `continuous_optimum()` (multiplicative algorithm); **`MinimaxDesign`** reports the exact fill distance for `dim <= 2`.
- **`PolynomialChaos`** uses the Askey family of each input (Laguerre for Gamma/Exponential, Jacobi for Beta); **`KrigingSurrogate`** maximises the concentrated likelihood (`loglik_`).

## Notes

- `InteractionPlot` and `NormalPlot` compute their data and a text table; `to_figure()` renders them through `stochpylib.viz` (a lazy import).
- Exact optimal designs are NP-hard: the exchange algorithms are heuristics (certified against the continuous optimum by `efficiency_bound_`), and the minimax fill distance for `dim >= 3` is measured on a Sobol reference set (a lower bound).
- Gradients for `BayesianDesign` come from autodiff (finite differences only as a fallback, or pass `jacobian=`).

Spec: vault `Modules/experimental_design.md` (private). Tests:
`tests/experimental_design/tests.py` (oracles: statsmodels OLS/ANOVA,
`scipy.stats.qmc.discrepancy`, `scipy.stats.sobol_indices`, `scipy.stats.norm`,
brute-force enumeration of exact optimal designs, published constructions and textbook
data — Montgomery's filtration-rate 2^4, Plackett & Burman's generator rows, the Ishigami
function's analytic Sobol indices, Box-Lucas' nonlinear optimal design) and
`tests/experimental_design/e2e.py` (API sweep).

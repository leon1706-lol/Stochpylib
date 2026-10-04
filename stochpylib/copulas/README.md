# stochpylib.copulas

Dependence modeling end to end: elliptical and Archimedean copula families,
empirical estimators, and C-/D-/R-vine models — with the `CopulaFit`
dispatcher ranking families by AIC and the full dependence-measure toolkit
(tau, rho, tail dependence) alongside.

**Status:** implemented & tested (26/26 spec names).

## Files

- `_base.py` — `BaseCopula`: fluent `.fit(data)` via rank pseudo-observations,
  params on `attr_`, `random_state=` convention, shared
  cdf/sample/density/kendall_tau/tail_dependence/loglik/aic surface.
- `_utils.py` — pseudo-observations U = rank/(n+1), O(n log n) Kendall's tau-b
  (Fenwick inversion counting, verified against scipy.stats), Spearman's rho,
  native Student-t quantile function (incomplete-beta inverse, no scipy.stats).
- `elliptical.py` — `GaussianCopula`, `StudentTCopula` (any dimension). Exact
  recursive-integration CDF for any dimension (validated vs a bivariate-normal
  quadrature oracle to ~1e-16); tau-based correlation + coarse-grid profile-MLE
  degrees of freedom.
- `archimedean.py` — Clayton/Gumbel/Frank/Joe/AliMikhailHaq (d-dimensional) plus
  BB1/BB7 and Plackett (bivariate). Generator framework: CDF = psi(sum(phi(u))),
  exact bivariate densities via psi'', Genest–MacKay tau, closed-form tau
  inversion where known (Clayton/Gumbel; Frank via Debye D1), cached numeric
  tau(theta) curve elsewhere; Marshall–Olkin fast paths (Clayton gamma mixer,
  Gumbel Kanter stable mixer), else sequential conditional inversion.
- `empirical.py` — `EmpiricalCopula` (multivariate e.c.d.f., row bootstrap),
  `CheckerboardCopula` (binned masses, multilinear CDF), `BetaCopula`
  (Bernstein-polynomial smoothing, converges to checkerboard as m grows).
- `pair.py` — `PairCopulaConstruction`: family x rotation (0/90/180/270)
  selection by AIC; h-functions verified against dC/dv of each rotated CDF.
- `vine.py` — `CVine`/`DVine`/`RVine` built on one recursive edge machinery;
  R-vines use maximum-spanning-tree selection on |tau| among
  proximity-admissible pairs (Disshmann-style heuristic under the simplifying
  assumption). Likelihood replays the stored columns; simulation follows a
  peel-order plan. `VineStructureSelect` compares structures by AIC;
  `VineCopula` facade matches the spec quickstart.
- `methods.py` — `CopulaFit` (family dispatcher ranked by AIC), `CopulaSample`,
  `kendall_tau`, `spearman_rho`, `tail_dependence` (analytic + threshold
  estimators), `copula_density`, `conditional_copula`.

## Conventions

- Everything native numpy/scipy.special/optimize/integrate — no scipy.stats
  anywhere; sampling uses the library's own distributions machinery where
  relevant; every stochastic method takes `random_state=`.

## New in V0.20.5

- **Exact Frank/Joe/AMH sampling in any dimension** (log-series / Sibuya / geometric mixing), with an explicit error for Frank theta < 0 beyond d = 2.
- **`RVine(structure="exhaustive", criterion="tau"|"aic")`** enumerates every regular vine (d <= 5) and **vine `cdf()`** by vectorised Monte Carlo (`cdf_se_`).
- Exact `BetaCopula` sampler, closed-form `PlackettCopula.spearman_rho()`, and exact BB7 tail dependence (`2 - 2^(1/theta)`, `2^(-1/delta)`); fixed the BB7 generator cap and replaced the Plackett grid sampler by a closed-form conditional inverse.

## Notes

- BB1/BB7/Plackett are bivariate families by construction; Plackett's Kendall tau is evaluated numerically (Spearman's rho has a closed form).
- Vine CDFs have no closed form; `cdf()` is a Monte Carlo estimate with a reported standard error.

Spec: vault `Modules/copulas.md` (private). Tests:
`tests/copulas/tests.py`.

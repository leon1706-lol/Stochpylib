# stochpylib.spatial_statistics

Geostatistics and spatial modeling: variogram models and fitting, kriging (simple,
ordinary, universal, co-, indicator, disjunctive), covariance-driven random fields (exact
Cholesky/circulant-embedding sampling, plus Brownian/fractional-Brownian sheets), spatial
point processes (Poisson, Thomas, Matérn cluster, log-Gaussian Cox) with Ripley's K and the
pair correlation function, and spatial autocorrelation tests (Moran's I, Geary's C,
Getis-Ord, nearest-neighbour distance) — 32 spec names across five submodules, natively on
numpy/scipy.

- `SARModel`/`CARModel` (lattice models) and `SpatialWeights`/`SpatialFunction` are
  documented extras beyond the spec.

**Status:** implemented & tested (32/32 spec names).

```python
import numpy as np
from stochpylib.spatial_statistics import (
    ExperimentalVariogram, VariogramFitting, OrdinaryKriging, MoransI, SpatialWeights,
    RipleyK,
)

coords = np.random.default_rng(0).uniform(0, 10, size=(80, 2))
values = np.random.default_rng(1).normal(size=80)

ev = ExperimentalVariogram(bins=12).fit(coords, values)
vf = VariogramFitting(model=["spherical", "exponential", "gaussian"]).fit(ev)

ok = OrdinaryKriging(variogram=vf.variogram_).fit(coords, values)
mean, std = ok.predict([[5.0, 5.0]], return_std=True)   # mirrors GPRegression.predict

k = RipleyK(coords, window=((0, 10), (0, 10)), n_simulations=99, random_state=2)
k.pvalue                                                  # CSR envelope test

W = SpatialWeights.knn(coords, k=6)
mi = MoransI(values, W)                                   # -> statistics.TestResult
mi.statistic, mi.pvalue
```

## Files

- `_common.py` — `_as_coords`/`_as_values`, `_box_window` (normalizes a window to `(d, 2)`
  bounds plus its volume), `_ball_volume` (d-dimensional ball volume via `scipy.special`),
  `_lag_bins`. Pairwise/nearest-neighbour distances are reused (not duplicated) from
  `experimental_design._common`.
- `_result.py` — `SpatialFunction`, the one new result type: `r`/`estimate`/`theoretical`
  plus an optional Monte Carlo envelope (`lower`/`upper`/`pvalue`) and `L()` (Besag's
  variance-stabilizing transform).
- `weights.py` — `SpatialWeights` (`knn`, `distance_band`, `inverse_distance`, `kernel`,
  `lattice` constructors; `row_standardize`, `symmetrize`, the Cliff & Ord `S0`/`S1`/`S2`
  moment sums).
- `variogram.py` — `Variogram` (abstract; `+` nests structures), `Semivariogram`
  (spherical/exponential/gaussian/matern/cubic/linear/power/nugget, with a general-nu Matern
  via `scipy.special.kv`), `SpatialCovariance` (`to_kernel()`/`from_kernel()` bridge to
  `gaussian_processes`), `ExperimentalVariogram` (Matheron/Cressie-Hawkins/Dowd estimators,
  optional directional binning), `VariogramFitting` (weighted least squares, or the best of
  several models by AIC), `Nugget`/`Sill`/`Range` curve-based estimators.
- `kriging.py` — `Kriging`/`OrdinaryKriging`/`UniversalKriging` share one gamma-Lagrange
  linear system (so unbounded power/linear variograms work); `SimpleKriging` uses the
  covariance form directly; `CoKriging` uses the Markov Model 1 simplification (see
  Conventions); `IndicatorKriging` (order-relation-corrected ccdf); `DisjunctiveKriging`
  (Gaussian anamorphosis, Hermite expansion via `numerical_methods.GaussHermite`).
- `random_fields.py` — `GaussianRandomField` (covariance-driven; Cholesky on scattered
  points, exact circulant embedding on grids, or `method="spectral"` delegating to
  `levy_processes.GaussianRandomField`'s FFT synthesis), `MaternField` (general-nu),
  `OrnsteinUhlenbeckField` (exact per-axis AR(1) on separable grids), `BrownianSheet`,
  `FractionalBrownianSheet` (exact via the separable Kronecker Cholesky structure).
- `point_processes.py` — `SpatialPointProcess` base (`sample`/`intensity`/`K`/`pcf`/`fit`,
  Diggle's `K**(1/4)` minimum-contrast helper), `PoissonPointProcess`,
  `InhomogeneousPoisson` (Lewis-Shedler thinning; log-linear MLE), `ThomasProcess`,
  `MaternCluster`, `LogGaussianCox`; `RipleyK`/`PairCorrelation` are plain functions
  returning a `SpatialFunction`, with translation, quadrature-evaluated isotropic
  ("ripley"), and border edge corrections.
- `tests.py` — `MoransI`, `GearyC` (Cliff & Ord normality/randomization variances, optional
  permutation p-value), `SpatialAutocorrelation` (global or local Moran/Geary/Getis-Ord),
  `NNDistanceTest` (Clark-Evans R with the Donnelly edge correction, or the G-function CSR
  envelope test). All four are plain functions returning a `statistics.TestResult`.
- `lattice.py` — `SARModel`/`CARModel` (extras): concentrated-likelihood spatial lag /
  conditional autoregressive models, log-det via the weights matrix's eigenvalues, standard
  errors from the numerical Hessian (`statistics._common._numeric_hessian`).

## Conventions

- **`fit(...)` returns `self`.** Every stochastic method takes `random_state=`.
- **No new result types beyond `SpatialFunction`.** Kriging predictions reuse
  `timeseries.ForecastResult` (`predict_result(X)`); autocorrelation and nearest-neighbour
  tests reuse `statistics.TestResult`.
- **`Semivariogram`'s sill is the total sill (nugget included)**; `partial_sill` is
  `sill - nugget`. `range` is the *practical* range for spherical/exponential/gaussian/cubic
  (gamma reaches ~95% of the partial sill there) but the raw correlation length scale for
  `"matern"` (no natural single practical-range rescaling for general nu). `"linear"`/
  `"power"` reinterpret `sill` as the slope coefficient (unbounded models have no sill).
- **Windows are boxes**: `((x0, x1), (y0, y1), ...)`, any dimension. Point processes and
  `RipleyK`/`PairCorrelation`'s exact isotropic correction assume a 2-D rectangle only
  where noted; translation and border corrections work in any dimension.
- **`spatial_statistics.GaussianRandomField` is a separate class from
  `levy_processes.GaussianRandomField`.** The levy one is FFT spectral synthesis on a grid
  from a prescribed power spectrum; this one is covariance-driven (Cholesky/circulant) and
  only calls into the levy class when `method="spectral"` is explicitly requested. `spl show
  GaussianRandomField` lists both owners; use `spl show <module>.GaussianRandomField` (or
  the qualified import) to disambiguate.
- **`CoKriging` uses the Markov Model 1 simplification**: the cross-covariance is
  proportional to the primary's own correlation function (`rho * sqrt(sill1*sill2) *
  corr1(h)`), guaranteeing a valid model with no separate cross-variogram fit, at the cost
  of assuming the two variables share a spatial range — a standard, documented
  geostatistical simplification (Journel 1999), not the fully general linear model of
  coregionalization.
- **Cluster-process fitting is by minimum contrast on K, not maximum likelihood** —
  `mu` (offspring count) is not identifiable from K alone (K only depends on the clustering
  shape, not the overall intensity), so it is derived afterward from the fitted `kappa` and
  the observed count: `mu_hat = (n / |W|) / kappa_hat`.

## New in V0.20.5

- **`ObservationWindow`** (boxes in any dimension, polygons with holes in 2-D): containment, uniform sampling, boundary distance, set covariance and exact isotropic circle fractions; every point-process function, sampler and `NNDistanceTest` accepts it.
- **Exact edge corrections**: `RipleyK`/`PairCorrelation` use the exact 2-D box circle fraction (arc union), sphere quadrature in 3-D and the correct sphere-area normalisation; `ThomasProcess.K`/`pcf` hold in any dimension.
- **`CoKriging(model="lmc").fit_multi(primary, secondaries)`**: a linear model of coregionalization fitted by Goulard-Voltz with PSD projection; **`SpaceTimeVariogram`** (separable, product-sum, metric) and **`SpaceTimeKriging`** (global or local).
- **`fit(method="palm")`** (edge-aware Palm likelihood) for Thomas/Matern/LGCP, `SARModel` with complex eigenvalues, `CARModel(adjacency=A)`, `Kriging(max_dist=)`, `ExperimentalVariogram(bandwidth=)`, and conditional-permutation local p-values.

## Notes

- `VariogramFitting` bounds `range` at 3x the maximum observed lag and the partial sill at 5x the maximum observed gamma: a fit sitting at a bound means "not resolved by this data", not a real practical range.
- Global kriging systems are `O(n^3)`; use `n_neighbors=` / `max_dist=` (local kriging) or `sample_grid`'s circulant embedding for large problems.
- `DisjunctiveKriging`'s anamorphosis is estimated from data ranks, so it converges slowly for strongly correlated data (verified on a domain large relative to the range).
- A truly asymmetric weights matrix is not a CAR model; pass the symmetric adjacency (`CARModel(adjacency=A)`) for row-standardised weights.

Spec: vault `Modules/spatial_statistics.md` (private). Tests:
`tests/spatial_statistics/tests.py` (oracles: `scipy.special.kv`/`scipy.stats.poisson`,
brute-force pairwise formulas, cross-module identities against `gaussian_processes`,
`experimental_design.KrigingSurrogate`, `levy_processes.GaussianRandomField`, and
`scipy.integrate` numerical checks) and `tests/spatial_statistics/e2e.py` (API sweep).

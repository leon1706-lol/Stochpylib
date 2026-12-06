# stochpylib.financial_stochastics

Quantitative finance: option pricing (closed-form, lattice, Monte Carlo,
Fourier), Greeks, stochastic/local volatility, short-rate models, risk
(VaR/ES/stress/scenario), credit risk, and portfolio construction. 50 public
names across seven submodules, natively on numpy/scipy — no wrapper
dependencies.

**Status:** implemented & tested (50/50 spec names).

**Note:** the vault Quickstart's `BlackScholes(S=100, K=105, ...).call_price()
# 10.45` comment is a spec typo — the true value at `K=105` is `8.0214`
(`10.4506` is the `K=100` price); the tests assert the correct numbers.

## Files

- `_common.py` — private shared helpers: the Black-76 pricing kernel
  (`_black_price`) that every closed-form price in this module ultimately
  calls, Black-Scholes d1/d2, an implied-vol solver, an `MCResult` builder,
  a jittered Cholesky factor, a tridiagonal (Thomas) solver, and numpy-only
  matrix log/exp (for `CreditMigration.generator()`).
- `option_pricing.py` — `BlackScholes` (closed form + Greeks properties),
  `BlackScholes_American` (Barone-Adesi-Whaley), `BinomialTree` (CRR
  lattice), `TrinomialTree` (Kamrad-Ritchken), `MonteCarloOptionPricing`
  (plain/antithetic/control-variate/QMC, path-dependent and Asian payoffs),
  `LongstaffSchwartz` (American least-squares MC), `FourierOptionPricing`
  (Carr-Madan or Fang-Oosterlee COS inversion of any characteristic
  function).
- `greeks.py` — `Delta`/`Gamma`/`Vega`/`Theta`/`Rho`/`Vanna`/`Volga` closed
  forms; `Greeks_FD` (central finite differences around any pricer);
  `Greeks_MC` (pathwise, likelihood-ratio, and common-random-number bump
  estimators).
- `stochastic_vol.py` — `HestonModel` ("little trap" characteristic function,
  QE or full-truncation Euler simulation, Carr-Madan pricing, least-squares
  calibration), `SABRModel` (Hagan 2002 implied vol), `RoughHeston`
  (fractional Adams-scheme Riccati equation), `RoughBergomi` (exact-Cholesky
  Riemann-Liouville fBM simulation), `LocalVol` (Crank-Nicolson PDE or MC),
  `Dupire` (local vol from an implied-vol surface), `LVSV` (local-stochastic
  vol with a histogram-calibrated leverage function), `VarianceSwap` (closed
  form, replication, or realized MC).
- `rate_models.py` — `VasicekModel`, `CIRProcess` (exact noncentral-chi-square
  simulation), `HullWhiteModel` and `HoLeeModel` (constant-theta or
  curve-fitted), `G2ppModel` (two-factor Gaussian), `BlackKarasinski`
  (log-OU, Monte Carlo pricing — no closed form), `LMM` (spot-measure
  log-Euler LIBOR Market Model), `HJM` (Gaussian one-factor Musiela
  parametrization).
- `risk.py` — `HistoricalVaR`, `ParametricVaR` (normal/Student-t/
  Cornish-Fisher/EWMA/GARCH), `ValueAtRisk` (facade + Kupiec backtest),
  `ExpectedShortfall`, `ConditionalVaR` (+ Rockafellar-Uryasev CVaR portfolio
  optimization), `StressTest`, `ScenarioAnalysis`.
- `credit.py` — `DefaultIntensity` (piecewise-constant hazard curve),
  `CDSPricing` (premium/protection legs, bootstrapping), `MertonCreditModel`
  (structural PD, distance-to-default, equity-implied calibration),
  `CreditMigration` (rating transition matrix, generator via matrix
  logarithm), `CreditRiskModel` (independent-default portfolio loss),
  `CopulaCreditModel` (Gaussian/Student-t copula-dependent defaults, reusing
  `copulas.elliptical`).
- `portfolio.py` — `CovarianceEstimation` (sample/EWMA/Ledoit-Wolf
  shrinkage), `MeanVariance`, `PortfolioOptimization` (fluent fit/optimize),
  `BlackLitterman` (He-Litterman posterior), `RiskParity` (Spinu convex
  coordinate descent).

## Conventions

- Every stochastic method takes `random_state=`; Monte Carlo estimators
  return the shared `MCResult` (`montecarlo._result`), and VaR/ES estimators
  return `RiskResult` (`montecarlo.applications`) — both library-wide
  conventions, not reimplemented here.
- Closed-form prices/rates return `float` (or an array for vectorized
  strikes); nothing that isn't a Monte Carlo/statistical estimate returns a
  result object.
- `BlackScholes.Delta/.Gamma/.Vega/.Theta/.Rho/.Vanna/.Volga` are call-side
  properties delegating to the `greeks.py` functions of the same name (per
  the vault Quickstart); `.delta(kind)`/`.theta(kind)`/`.rho(kind)` take an
  explicit `kind` for the put side.
- `CopulaCreditModel` sets `correlation_`/`df_` directly on a
  `GaussianCopula`/`StudentTCopula` instance before `.sample()` — those
  classes have no constructor path for a fixed correlation matrix (see
  `copulas/elliptical.py`).
- `RiskParity.optimize()` solves Spinu's convex objective over *unnormalized*
  weights and normalizes only once, after convergence — renormalizing every
  coordinate-descent sweep breaks the fixed point (see `Probleme.md`).
- **`n_jobs=`/`backend=` parallel/GPU execution** (via
  `utils.ParallelSimulation`/`GPUBackend`):
  - Every path-based MC pricer accepts `n_jobs=<int>` (chunked, independently reseeded,
    pooled into one `MCResult`): `MonteCarloOptionPricing.price()` (plain/antithetic;
    rejects `n_jobs` together with `qmc=True`, since scrambling loses its
    low-discrepancy guarantee once split into independently-seeded chunks),
    `.price_path_dependent()`, `.asian_price()`, `HestonModel`/`RoughHeston`/
    `RoughBergomi.call_price_mc()`, `LocalVol`/`LVSV.price_mc()`,
    `BlackKarasinski.zcb_price()`, `LMM.caplet_price_mc()`, `HJM.zcb_price_mc()`.
  - `n_jobs=None` (the default) matches the legacy serial single-stream result
    exactly; it is not bit-identical to a parallel run at the same seed.
  - `MonteCarloOptionPricing.simulate_paths()`/`.price()` and `option_pricing_mc()`
    also accept `backend=` (a device name or `utils.GPUBackend`) to move the GBM
    exp/arithmetic — never the random draw itself — onto that device.
  - Excluded by design: `LongstaffSchwartz` (regression needs every path together),
    QMC scrambling, the greeks (dict-returning), VaR/ES (quantile-based).

## New in V0.20.5

- **`BlackKarasinski.zcb_price(method="pde")`** (Crank-Nicolson on `ln r` with upwinding), alongside the Monte Carlo default.
- **`RoughBergomi(scheme="cholesky"|"hybrid"|"auto")`**: the Bennedsen-Lunde-Pakkanen hybrid scheme with FFT convolution (`auto` switches above 500 steps).
- **`LongstaffSchwartz.price(out_of_sample=True, upper_bound=True)`**: an independent-path low estimate and an Andersen-Broadie dual upper bound (`extras["upper"]`, `"duality_gap"`).
- **`LMM.simulate(scheme="pc")`** (Hunter-Jaeckel-Joshi predictor-corrector, the default) removes most of the Euler drift bias; `"euler"` remains.

## New in V0.21.0

- The credit, option-pricing, rate-model and stochastic-volatility simulators take `n_jobs=`/`parallel_backend=` (default from the options (`stochpylib.utils.options`, see [`development/performance.md`](../../development/performance.md))); results are identical for any worker count.
- `MonteCarloOptionPricing.simulate_paths`/`price` take `backend=` (CuPy) and `dtype="float32"`; the estimate and its standard error are always accumulated in float64.

## Notes

- The Longstaff-Schwartz in-sample standard error is slightly optimistic; use the out-of-sample estimate and the duality gap for a defensible bracket.

Spec: vault `Modules/financial_stochastics.md` (private). Tests:
`tests/financial_stochastics/tests.py`.

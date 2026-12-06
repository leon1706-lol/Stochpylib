# stochpylib.montecarlo

Quasi-random sequences, Monte Carlo estimators, variance-reduction techniques,
and applications — option pricing validated against Black–Scholes, historical
VaR/ES, reliability driven by the library's own distribution objects. Every
estimator returns a shared `MCResult` carrying its point estimate together with
an honest standard error and confidence interval.

**Status:** implemented & tested (25/25 spec names).

## Files

- `quasi_random.py` — Halton, Faure, Sobol and Niederreiter base-2 digital nets
  driven by programmatically-verified GF(2) generator polynomials, plus the
  general `DigitalNetBase2` engine (spec alias `DigitalNet`) and the
  `LowDiscrepancy` facade. Sobol embeds the standard Joe-Kuo direction-number
  table (64 dims): every `generate_block(m)` is an *exactly* balanced net block
  and set-identical to scipy's (`generate(n)` streams from index 1, so plain
  windows are ±1 off by construction). Niederreiter and custom-polynomial nets
  use the GF(2) machinery (balance within ±1, documented).
- `simulation.py` — `simulate()`, `crude_mc()`, `importance_sampling()`
  (self-normalized, with ESS), `rejection_sampling()`, `stratified_sampling()`,
  `quasi_montecarlo()`.
- `variance_reduction.py` — AntitheticVariates (incl. European call/put pricing),
  ControlVariates (optional custom sampler hook), StratifiedSampling,
  LatinHypercubeSampling, OrthogonalSampling, ConditionedMC, RejectionControl.
- `applications.py` — MonteCarloIntegration, pi_estimation(), option_pricing_mc(),
  risk_analysis() (historical VaR/ES → `RiskResult`), reliability_mc() driven by
  library distribution objects, sensitivity_analysis().
- `_result.py` — shared `MCResult` (`.estimate`, `.std_error`,
  `.confidence_interval()`, float coercion).

## Conventions

- Every sampler takes `random_state=`; sequences advance on successive
  `generate(n)` calls (`reset()` restarts); integrands map `(m, dim) -> (m,)`.
- No scipy.stats in library code — it is the test oracle in
  `tests/montecarlo/tests.py`.
- **`n_jobs=`/`parallel_backend=` (via `utils.ParallelSimulation`):**
  - `crude_mc()`, `simulate()`, `pi_estimation()`, `option_pricing_mc()` and
    `reliability_mc()` accept `n_jobs=<int>` (`-1` for all CPUs), splitting the
    run into independently-seeded chunks pooled into one `MCResult`.
  - `n_jobs=None` (the default) matches the legacy serial single-stream result
    exactly; a parallel run is reproducible but **not** bit-identical to the
    serial one at the same seed (each chunk draws its own child stream).
  - `option_pricing_mc()` also accepts `backend=` (a device name or
    `utils.GPUBackend`) to move the exp/arithmetic — never the random draw
    itself — onto that device.

## New in V0.20.5

- **True Niederreiter base-2 nets** (`NiederreiterSequence(construction="niederreiter")`, the Bratley-Fox-Niederreiter generator matrices; `"recurrence"` keeps the earlier generator) and **`DigitalNetBase2.t_value(m)`** by GF(2) rank, so net quality is certified, not within +-1.
- **Sobol in up to 1111 dimensions** (Joe-Kuo direction numbers stored compactly, the matrix built lazily), equal to `scipy.stats.qmc.Sobol` set-wise.
- **`risk_analysis(method="filtered")`**: filtered historical simulation (GARCH(1,1) volatility, bootstrapped standardised residuals) with horizon scaling and quantile standard errors.

## New in V0.21.0

- `pi_estimation` and `option_pricing_mc` take `dtype="float32"` and `backend=` (CuPy); estimates stay float64. `parallelizable` estimators take their `n_jobs`/`parallel_backend` default from the options (`stochpylib.utils.options`, see [`development/performance.md`](../../development/performance.md)).

## Notes

- Historical VaR/ES (`method="historical"`) are quantile estimates on the raw sample; use `"filtered"` for volatility-clustered returns.

Spec: vault `Modules/montecarlo.md` (private). Tests:
`tests/montecarlo/tests.py`.

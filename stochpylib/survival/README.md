# stochpylib.survival

Survival and reliability analysis: Kaplan-Meier and Nelson-Aalen estimators,
parametric censored fits, Cox proportional hazards regression, the log-rank
test family, and competing-risks modeling — with `lifelines` as a dev-only
test oracle for the nonparametric core.

**Status:** implemented & tested (28/28 spec names).

## Files

- `nonparametric.py` — Kaplan-Meier (Greenwood CI, log-log or linear),
  Nelson-Aalen cumulative hazard, actuarial `LifeTable`, `EmpiricalSurvival`,
  `BreslowEstimator` for baseline hazards.
- `functions.py` — wrappers bridging data fits and distribution objects:
  `SurvivalFunction`, `HazardFunction` (generic pdf/(1-cdf) fallback for
  library distributions), `CumulativeHazard` (integration grid starts near
  zero — see `development/Probleme.md` [32]), `ResidualLifetime`,
  `MeanResidualLife` (log-time quadrature).
- `parametric.py` — Weibull/Exponential (closed-form rate)/LogNormal/
  LogLogistic/Gompertz censored MLE with AIC.
- `regression.py` — Cox PH (Breslow/Efron ties, vectorised suffix-sum risk
  sums), `StratifiedCox` with per-stratum baselines, Weibull
  `AcceleratedFailureTime`, `AalenAdditiveModel` (per-event-time LS with
  stabilisation guards), `FineGrayModel` (weighted-Cox scoring with
  inverse-KM-of-censoring weights).
- `tests.py` — log-rank family: `LogRankTest`, `WilcoxonSurvival`
  (Gehan-Breslow), `TaroneWareTest`, `PetoTest`, `FlemingHarrington(rho, gamma)`.
- `competing_risks.py` — `CauseSpecificHazard`, `CumulativeIncidenceFunction`
  (Aalen-Johansen, exact CIF+KM=1 identity), `CompetingRisksModel` facade.

## Conventions

- Fluent `.fit(durations, events)` returning self; `random_state=` on sampling
  methods; native numpy/scipy only.

## New in V0.20.5

- **`FineGrayModel`**: published subdistribution weights, `variance="sandwich"` (default) / `"bootstrap"` / `"naive"`, `converged_`; fits are vectorised.
- **`AalenAdditiveModel(penalizer=...)`** ridge increments (rank-deficient risk sets no longer skipped when `penalizer > 0`; otherwise `skipped_times_` lists them).
- **Parametric fitters** (`LogLogistic`, `Gompertz`, AFT) use jet-safe likelihoods with autodiff L-BFGS in log space, return `variance_matrix_`, `standard_errors_`, `confidence_intervals_`, and no longer clip the likelihood.

## Notes

- The sandwich variance ignores the variability of the estimated censoring weights, which makes it slightly conservative (Fine & Gray 1999); use `variance="bootstrap"` to include it.

Spec: vault `Modules/survival.md` (private). Tests:
`tests/survival/tests.py`.

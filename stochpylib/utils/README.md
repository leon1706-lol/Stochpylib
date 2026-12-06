# stochpylib.utils

Infrastructure & utilities: seeding/reproducible streams, benchmarking/profiling and
parallel/GPU/JIT execution, reproducibility scaffolding, distribution fitting & data
cleaning, serialization, and interop with numpy/scipy/pandas/torch/jax — 38 spec names
across six submodules.

- `FitResult`/`OutlierResult`/`from_pickle` are documented extras beyond the spec: a
  fit-comparison table, an outlier report, and the untrusted-pickle counterpart to
  `to_pickle`.

**Status:** implemented & tested (38/38 spec names).

```python
import numpy as np
from stochpylib.utils import set_seed, fit, outlier_detection, ParallelSimulation, to_json
from stochpylib.montecarlo import MCResult

set_seed(2026)                         # library-wide root: random_state=None becomes reproducible

data = np.concatenate([np.random.default_rng(0).gamma(3.0, 2.0, 950), [80, -40, 90]])
best = fit(data)                       # AIC-ranked distribution comparison
print(best.best_name_, best.summary())

out = outlier_detection(data, method="mad")
clean = data[~out.mask]

def sim(n, rng):
    x = rng.standard_normal(n)
    return MCResult(float(x.mean()), float(x.std(ddof=1) / np.sqrt(n)), n, "demo")

est = ParallelSimulation(n_jobs=4).estimate(sim, n=200_000, random_state=1)
to_json(est, path="estimate.json")
```

## Files

- `random.py` — `set_seed()`/`random_state()`/`spawn_generator()` (the public face of
  `stochpylib._rng`), plus `Generator`/`SeedSequence` (identity re-exports of numpy's own
  classes, not stochpylib wrappers).
- `performance.py` — `Benchmark`/`Profiler` (stdlib `time`/`cProfile`/`tracemalloc`);
  `ParallelSimulation` (the public face of `stochpylib._parallel` — thread/process/auto
  backends, worker-count-invariant chunking); `GPUBackend` (numpy/cupy/torch/jax array
  ops, `simulate_gbm`); `JIT_compile` (numba/jax, falls back to plain Python with one
  warning on any compile/first-call failure — including a backend that is installed but
  broken for the running environment); `VectorizedOps` (log-domain stability, rolling
  stats, pairwise distances); `MemoryPool` (LRU ndarray buffer reuse).
- `reproducibility.py` — `Reproducibility` (seeding context manager + reproducibility
  self-check), `RandomStream` (named, checkpointable/jumpable stream), `VersionLock`
  (dependency-version snapshot/check), `EnvironmentCapture` (Python/numpy/scipy/BLAS/
  optional-backend snapshot), `ExperimentLogger` (JSON-Lines run logging).
- `data.py` — `fit()`/`goodness_of_fit()`/`moment_matching()`/`ecdf()` (all delegate to
  `distributions`/`statistics`/`nonparametric` rather than re-deriving anything);
  `DataValidation`; `outlier_detection()` (MAD/IQR/z-score/Grubbs/Hampel/MCD);
  `missing_imputation()` (mean/median/mode/constant/LOCF/NOCB/linear/kNN/EM/MICE).
- `io.py` — `to_dict()`/`from_dict()`/`to_json()`/`from_json()`/`to_pickle()` (+
  `from_pickle()`); `Serialization` (format-dispatching json/pickle/npz);
  `Configuration` (nested, dot-path, env-overridable, freezable); `Logging` (a facade
  over the stdlib `"stochpylib"` logger); `summary()` (a universal dispatcher over
  results/distributions/arrays/dicts).
- `compat.py` — `numpy_interface()` (duck-typed, no import needed); `scipy_interface()`
  (a read-only `scipy.stats`-frozen-distribution-shaped view over a stochpylib
  `Distribution` — never imports `scipy.stats` itself); `pandas_interface()`;
  `torch_interface()`/`jax_interface()` (arrays, native distribution objects, and
  autodiff-gradient wrappers usable as `advanced_mcmc`'s `grad_log_prob=`).
- `_backends.py` — the **only** file in the package allowed to import
  pandas/torch/jax/jaxlib/numba/cupy, and only lazily, inside function bodies (an AST
  guard in `tests/library/tests.py` enforces both rules, mirroring `viz/_mpl.py`'s
  matplotlib discipline). `import_backend()` turns any import failure — missing *or*
  installed-but-broken (e.g. numba against a newer numpy than it supports) — into one
  clear `ImportError` naming the pip extra.
- `_results.py` — `FitResult`/`OutlierResult` (private module; re-exported at the
  package level as documented extras).

## Conventions

- **Reuse, not re-derivation.** `fit()`/`goodness_of_fit()`/`moment_matching()`/`ecdf()`
  delegate to `distributions.*.fit()`, `statistics.{ks_test,chi2_test,MOM}`,
  `nonparametric.{AndersenDarling,CramerVonMises,EmpiricalCDF}` and
  `robust_statistics.{_mad,MCD}`; estimates come back as `montecarlo.MCResult` or
  `statistics.TestResult`, never a new ad hoc result type (`FitResult`/`OutlierResult`
  are reports, not estimates).
- **Every stochastic function takes `random_state=`**, resolved through the shared
  `stochpylib._rng.as_generator` (accepts `None`, an int/seed sequence, a `Generator`,
  a `RandomState`, or anything with `_as_generator()` such as `RandomStream`).
- **`set_seed()` is opt-in, not global by default.** It sets a library-wide root that
  `random_state=None` calls spawn independent children from; it never touches numpy's
  or Python's own global random state unless `numpy_global=`/`python_random=True` is
  passed explicitly.
- **Parallel results are reproducible but not serial-equivalent.** `ParallelSimulation`/
  `n_jobs=` on `montecarlo`/`financial_stochastics`/`advanced_mcmc` give the same answer
  for any worker count at a fixed `(seed, n, chunk_size)`, because each chunk draws an
  independently spawned child stream — but that differs from the single-stream serial
  result at the same seed. `n_jobs=None`/`backend=None` (the defaults everywhere) run the
  exact single-stream serial path.
- **Optional backends never gate import.** `import stochpylib.utils` (and the rest of
  the library) needs none of pandas/torch/jax/numba/cupy; each is imported only when a
  function that actually needs it is called, and a missing or broken one raises one
  clear `ImportError` naming the extra to install.

## New in V0.20.5

- **Native automatic differentiation**: `grad`, `jacobian`, `hessian`, `value_and_grad` (forward-mode jets with exact second derivatives; `AutodiffError` and a finite-difference fallback for unsupported callables). It powers `gradient="auto"` across `advanced_mcmc`, `optimization`, `numerical_methods`, `bayesian`, `survival`, `timeseries` and `statistics`.
- **`goodness_of_fit(correction="auto")`** bootstraps the KS/AD/CvM p-values when parameters were estimated from the data (Lilliefors-type correction; `extras["p_uncorrected"]`).
- **`missing_imputation`**: real `max_iter`/`tol` handling, per-column logistic/Poisson/Bayesian-OLS models for `"mice"`, multiple imputation (`n_imputations`), and an EM M-step with the conditional-covariance term.
- **`torch_interface`/`jax_interface`** map many more distributions (subclasses by MRO) and wrap any other `Distribution` generically; `jax` runs inside a scoped float64 context.

## New in V0.21.0

- Six names: `PerformanceOptions`, `options` (context manager, also `preset="fast"|"gpu"|"server"|"exact"`), `set_options`, `reset_options`, `get_options`, `use_profile`. Defaults reproduce v0.20.5 exactly; see [`development/performance.md`](../../development/performance.md).
- `GPUBackend(dtype=...)` draws and returns float32/float64 and seeds the device RNG from `random_state`; `uniform()` was added. float32 applies to path simulation and pricing only, never to fits or `rvs`, and estimates return float64.
- `_backends` gained `numba_jit`, `numba_facts`, `cupy_facts` and `cupy_kernel_check` (all lazy imports).

## Notes

- `Generator`/`SeedSequence` are numpy's own classes, re-exported for convenience; numpy's semantics apply.
- Results are independent of the worker count by design (`n_jobs=` spawns per-task streams); `n_jobs=None` keeps the single legacy stream. The thread/process choice is `parallel_backend=` (default `"thread"`).
- `cupy` is exercised in CI only through an injected fake module (GitHub runners have no GPU); `GPUBackend("cupy")` has not been validated on real hardware.

Spec: vault `Modules/utils.md` (private). Tests: `tests/utils/tests.py` (oracles:
`scipy.stats`, `scipy.special`, real pandas), `tests/utils/e2e.py` (API sweep), and
`tests/utils/backend_optional.py` (real torch/jax/numba/pandas checks, run only by the
`utils-optional` CI job — every other test in this module passes with none of them
installed at all).

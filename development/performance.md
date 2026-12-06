# Performance options

Every speed-up is **opt-in and off by default**. With no option set, every function returns
byte-identical results to v0.20.5 at the same seed (checked by a golden-hash script before each
release). Parallel, float32 and GPU results are compared by tolerance or standard errors, never
by hash.

## Options

Set through `stochpylib.utils` (`options`, `set_options`, `reset_options`, `get_options`,
`use_profile`; the context manager is also `stochpylib.options`):

| Option | Values | Effect | Numerically |
|---|---|---|---|
| `n_jobs` | `None` (default), `-1`, `N` | split Monte Carlo / path / resampling / MCMC-chain work over workers | identical for any `n_jobs >= 1` (streams are tied to chunks, not workers); differs from `None` only by the stream |
| `parallel_backend` | `thread` (default), `process`, `serial`, `auto` | `thread` for NumPy-bound work, `process` for pure-Python callbacks | none |
| `chunk_size` | `None` or int | paths / resamples per chunk | changes the stream split, not the distribution |
| `device` | `cpu` (default), `cuda`, `auto` | run the simulation on a CuPy device; results return as NumPy | CPU and device agree to float rounding (same host-seeded draws unless `native_rng`) |
| `dtype` | `float64` (default), `float32` | draws and path state in float32 | estimates and standard errors are always accumulated in float64 |
| `jit` | `off` (default), `auto`, `numba` | numba kernels for GARCH/EGARCH/ARMA recursions | identical to the pure loops (`auto` falls back with one warning; `numba` raises) |
| `blas_threads` | `None` or int | BLAS threads inside process workers | none |

**Precedence:** explicit argument > `options()` / `set_options()` > opted-in profile > defaults.
`n_jobs=None` passed explicitly always forces the legacy single-stream path. Results built under a
non-default configuration record it in `extras["compute"]`.

float32 never applies to `rvs` inverse-CDF sampling, fits, likelihoods or MCMC: halving memory
helps path simulation, and estimators still return float64.

## Presets and the profile

`options(preset=...)`: `exact` (defaults) · `fast` (`n_jobs=-1`, auto backend, `jit="auto"`) ·
`gpu` (`fast` + `device="auto"`, float32) · `server` (process pool) · `workstation` (auto device).

`spl hardware profile --set workstation` writes `~/.stochpylib/profile.json`. It is **ignored**
unless you opt in with `STOCHPYLIB_PROFILE=1` or `stochpylib.utils.use_profile()`.

`rvs` needs no option: 40 of the 47 distribution classes already sample with NumPy's native generators (the
inverse-CDF fallback only remains for Fréchet, GEV, GPareto, Kumaraswamy, Conway-Maxwell-Poisson, AlphaStable and SubExponential), and
changing a sampler would change the stream.

## What is parallel

`parallelizable` Monte Carlo estimators, 23 path simulators (`levy_processes`: jump-diffusion,
Lévy, SDE, subordinators; `financial_stochastics`: credit, option pricing, rate models, stochastic
volatility), the bootstrap / permutation resamplers (`statistics`, `robust_statistics`,
`nonparametric`) and MCMC chains. Not wrapped: Hawkes / Cox / branching processes, the
`numerical_methods` SDE solvers and time-series `simulate` (no path-count argument, or they
return solution objects).

## GPU (CuPy)

`pip install "stochpylib[gpu-cuda13]"` (RTX 50-series / Blackwell, sm_120, needs CUDA >= 12.8 and
an NVIDIA driver >= R580); `stochpylib[gpu]` is the CUDA 12 wheel. User drift / diffusion
callables must use NumPy ufuncs and array methods (no `float()` / `math.*`) because they receive
CuPy arrays.

## Proof on a machine

- `spl hardware verify` runs nine checks (parallel invariance, float32, numba, CuPy kernel and
  device agreement, GPU pricing against Black-Scholes) and writes a JSON report.
- `spl bench --matrix --save` times seven workloads per configuration; every row also checks its
  answer, so a fast but wrong configuration fails.
- Measured on the 4 GB development PC (v0.21.0): `import stochpylib` 3.7 s → 0.22 s,
  `spl --version` 3.6 s → 0.65 s; numba GARCH(1,1) fit (n = 3000) 3.1 s → 0.17 s with identical
  variances.
- Measured on the Ryzen 9 9950X3D / RTX 5080 workstation (v0.21.0.3, other processes running, so timings are indicative): speedup over the default configuration, all answers checked. CuPy float32 / float64: `pi_mc` 71x / 51x, `sde_paths` 21x / 10x, `gbm_option` 2.5x / 2.4x; numba `garch_fit` 27x; threads `pi_mc` / `sde_paths` / `bootstrap` 2.4x / 3.0x / 2.6x; float32 on the CPU 1.2-1.9x. Process workers lose on these short workloads (start-up cost) and threads slow `mcmc_rwm` to 0.47x, so `n_jobs` pays only for long runs.

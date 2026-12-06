# project_structure

The annotated directory tree of the stochpylib repository — what every folder
and top-level file is for. Every folder carries its own short `README.md` as
an entry-point guide.

```
Stochpylib/
├── README.md                    # project front page: banner, quickstart, status tables, roadmap
├── CONTRIBUTING.md              # dev setup, ground rules, semver & deprecation policy, PR checklist
├── CODE_OF_CONDUCT.md           # Contributor Covenant 2.1
├── SECURITY.md                  # private vulnerability reporting (72 h acknowledgment)
├── LICENSE                      # MIT
├── pyproject.toml               # setuptools packaging: deps, dev extras, spl console script, pytest config
├── .gitattributes / .gitignore
├── .github/
│   ├── workflows/               # ci.yml (test matrix), publish.yml (PyPI on tags), release.yml (GitHub Release)
│   ├── ISSUE_TEMPLATE/          # bug report + feature request YAML forms (spl --version pre-flight)
│   └── PULL_REQUEST_TEMPLATE.md # checklist mirroring the wrap-up rules
├── stochpylib/                  # the installable package (guide: stochpylib/README.md)
│   ├── __init__.py              # re-exports all twenty-three subpackages; __version__
│   ├── _rng.py                  # shared random_state= resolution every module routes through
│   ├── _parallel.py             # shared n_jobs=/backend= chunking, pooling, thread/process dispatch
│   ├── _autodiff.py             # native forward-mode autodiff engine (public via utils.grad/jacobian/hessian)
│   ├── _neighbors.py            # native kNN / range-count search (no scipy.spatial)
│   ├── _config.py               # opt-in performance options, presets, saved profile
│   ├── _kernels.py              # numba-compatible GARCH/EGARCH/ARMA loops (pure unless jit is on)
│   ├── _lazy.py                 # lazy scipy.optimize / scipy.integrate proxies
│   ├── cli.py                   # the spl console command: --help inventory, --version [--list],
│   │                            #   --test, and the update/info/show/demo/cite subcommands
│   ├── cli_pypi.py              # PyPI metadata access behind spl --version/update (cache, offline-safe)
│   ├── cli_demo.py              # the twenty-three live mini-examples behind spl demo
│   ├── cli_machine.py           # spl hardware show/verify/profile
│   ├── cli_bench.py             # spl bench
│   ├── cli_migrate.py           # spl migrate export/import/verify
│   ├── selftest.py              # embedded 302-check self-check suite shipped in the wheel
│   ├── probability/             # sample spaces, Bayes, exact combinatorics, independence
│   ├── distributions/           # 47 classes behind the common interface (_base.py fallbacks)
│   ├── montecarlo/              # QMC sequences, estimators, variance reduction, applications
│   ├── timeseries/              # ARIMA/GARCH families, filters, changepoints, spectral, forecasting
│   ├── gaussian_processes/      # kernel zoo, exact/sparse/classification inference, hyperparams
│   ├── copulas/                 # elliptical/Archimedean/empirical, vines, methods dispatcher
│   ├── survival/                # KM/NA, parametric fits, Cox/AFT/additive/FineGray, competing risks
│   ├── queueing/                # single queues, birth-death, networks, discrete-event simulation
│   ├── information_theory/      # entropy, divergences, mutual info, channels, coding
│   ├── levy_processes/          # Levy-Khintchine core, jump-diffusion pricing, subordinators, SDE solvers
│   ├── financial_stochastics/   # option pricing & Greeks, stochastic/local vol, rate models, risk, credit, portfolio
│   ├── statistics/              # descriptive, estimation, hypothesis tests, regression, multivariate
│   ├── random_matrix/           # ensembles, limit laws (semicircle/MP/Tracy-Widom), Haar rotations, spectral statistics
│   ├── advanced_mcmc/           # MCMC samplers (MH..NUTS/RMHMC), slice/tempering/SMC/particle/transdimensional, diagnostics, variational inference
│   ├── numerical_methods/       # quadrature, ODE/SDE solvers, linear algebra, root finding, interpolation, PDE (FD/FEM/BEM/spectral, FEniCS adapter)
│   ├── bayesian/                # priors/likelihoods/posteriors, conjugate engine, models, selection, computation
│   ├── robust_statistics/       # robust location/scale, Theil-Sen/RANSAC/LTS/MM/Huber regression, MCD/MVE/OGK covariance, bootstraps
│   ├── nonparametric/           # KDE/kNN/orthogonal-series/log-spline density, empirical dist/CDF/cf, resampling/rank tests, dependence, local regression
│   ├── optimization/            # gradient/adaptive-step, quasi-Newton/trust-region/LM, metaheuristics, stochastic approximation, constrained solvers
│   ├── experimental_design/     # factorial/screening/RSM designs, optimal & space-filling designs, response surfaces & surrogates, DOE analysis, Sobol
│   ├── spatial_statistics/      # variograms & fitting, kriging (simple/ordinary/universal/co-/indicator/disjunctive), random fields, point processes, spatial autocorrelation
│   ├── viz/                     # SVG-native statistical plots (matplotlib optional): distribution/process/diagnostic/multivariate/special-purpose plots
│   └── utils/                   # seeds/streams, parallel/GPU/JIT backends (_backends.py: the only lazy pandas/torch/jax/numba/cupy import site), reproducibility, data fitting/cleaning, serialization, interop
├── tests/                       # test suite OUTSIDE the package on purpose (guide: tests/README.md)
│   ├── __init__.py              # anchors every suite's import at the repo root (tests.<module>.tests)
│   ├── <module>/tests.py        # one deterministic oracle suite per implemented module (twenty-three)
│   ├── <module>/e2e.py          # end-to-end API sweep: one exercise per public name, guarded against gaps
│   ├── viz/backend_mpl.py       # real-matplotlib backend checks; excluded from the main pytest run, run
│   │                            #   only by the viz-matplotlib CI job (after installing matplotlib)
│   ├── utils/backend_optional.py    # real pandas/torch/jax/numba checks; excluded from the main pytest
│   │                            #   run, run only by the utils-optional CI job
│   ├── utils/_workers.py        # picklable module-level functions for the backend="process" test cases
│   ├── library/                 # cross-module suite: spec conformance, pinned extras, workflows
│   │   ├── _extract_spec_names.py   # generates conformance lists from the checklist
│   │   └── _spec_names.json         # cached spec-name lists
│   ├── docs/tests.py            # doc-consistency suite: every doc claim recomputed from reality
│   ├── cli/tests.py             # spl CLI suite (PyPI/update/info/show/demo/cite; mocked, offline)
│   ├── machine/tests.py         # spl hardware/bench/migrate and the dev scripts (injected probes, real tmp git repo)
│   └── conftest.py              # keeps the owner's saved profile out of every test
├── development/                 # build history & process docs (guide: development/README.md)
│   ├── architecture.md          # system architecture: contracts, conventions, module map
│   ├── infrastructure.md        # packaging/CLI/CI/release runbook
│   ├── project_structure.md     # this file
│   ├── Development.md           # layout decisions & workflow notes
│   ├── CHANGELOG.md             # append-only per-phase build history
│   ├── Probleme.md              # bug audit log (Problem → Fix → Verification, severity, status)
│   ├── Implementation-Checklist.md  # every planned public name as a checkbox (794/794 done)
│   ├── performance.md           # opt-in performance options, presets, GPU/float32/numba rules
│   ├── logo.png                 # project logo, referenced by the README banner
│   ├── stats.json               # live counts; README's tests/public-names badges read this
│   └── scripts/                 # update_stats.py, run_tests.py (parallel shards), new_pc_setup.ps1, server_setup.sh
├── build/  dist/  *.egg-info/   # local build artifacts (gitignored, never edited by hand)
└── Stochpylib-Obsidian-Vault/   # the full design-spec vault (private, not part of the repo)
    ├── Modules/<name>.md        # per-module target API (23 modules)
    ├── ARCHITECTURE.md  Module-Map.md  Ratings.md  Quickstart-Examples.md  Dependencies.md
    ├── Essential-Tasks.md       # the standard wrap-up checklist for any task
    ├── HANDOFF.MD               # append-only agent/session handoff log
    ├── code/                    # auto-generated per-file/per-function code-graph notes
    └── scripts/                 # generate_code_graph.py, regenerate_vault.py
```

Two deliberate structural rules (history in [`Development.md`](Development.md)
and [`Probleme.md`](Probleme.md) [3]):

- **Tests live outside the package** — `tests/<module>/tests.py`, never
  colocated, so no test file or pytest import ever ships in the built wheel.
- **The package stays nested** under `stochpylib/` rather than flattened to the
  repo root — a normal nested package directory avoids non-standard
  `package-dir` mapping in `pyproject.toml` (tried and deliberately reverted).

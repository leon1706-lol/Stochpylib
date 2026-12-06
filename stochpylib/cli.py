"""``spl`` - the stochpylib command-line interface.

Installed as a console script via ``[project.scripts]`` in pyproject.toml.

Top-level flags:

- ``spl --help``            overview of what the installed library offers (modules, API
                            shape, quick-start snippet). The module inventory is
                            generated from each module's ``__all__`` so it never goes
                            stale.
- ``spl --version``         prints the installed version (pip metadata, falling back to
                            the in-code version) plus the latest version published on
                            PyPI (cached 24 h, non-blocking, offline-safe; disable all
                            PyPI traffic with STOCHPYLIB_SKIP_UPDATE_CHECK=1).
- ``spl --version --list``  additionally lists every version ever published on PyPI,
                            marking the installed one (``*``) and the latest (``latest``).
- ``spl --test``            runs the embedded self-check suite (see
                            :mod:`stochpylib.selftest`) against the installed copy -
                            works after any ``pip install``, no pytest or source
                            checkout needed.

Subcommands:

- ``spl update [--vers X] [--yes] [--dry-run] [--force]``
                            switch the installed PyPI package to any published
                            version (no ``--vers`` = latest). Validates the target,
                            shows the exact pip command, asks for confirmation unless
                            ``--yes``; ``--dry-run`` stops before executing; editable
                            installs are refused without ``--force``.
- ``spl info``              environment report: python/platform, numpy/scipy versions,
                            stochpylib version and install mode, module inventory.
- ``spl show <Name>``       signature + docstring of any public name (searches every
                            module; suggests close matches on a miss).
- ``spl demo [module]``     runs a live mini-example for a module (bare: lists demos).
                            See :mod:`stochpylib.cli_demo`.
- ``spl cite``              citation text (plain + BibTeX) for research use.
"""

import argparse
import difflib
import sys

from stochpylib.cli_pypi import (
    fetch_pypi_meta,
    install_mode,
    update_available,
)


def get_version():
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("stochpylib")
        except PackageNotFoundError:
            pass
    except ImportError:  # pragma: no cover (package requires >= 3.10 anyway)
        pass
    import stochpylib

    return stochpylib.__version__


def _module_public_names(module_name):
    """Public names exported by one installed module (via its __all__)."""
    import stochpylib

    mod = getattr(stochpylib, module_name)
    return list(getattr(mod, "__all__", []))


def _implemented_overview():
    """Human-readable inventory of what the installed package actually provides.

    Generated from each module's ``__all__`` (plus a hand-written one-line
    summary per module) so newly shipped modules can never be forgotten here.
    The distributions block additionally lists every class name, dynamically.
    """
    import textwrap

    import stochpylib

    summaries = {
        "probability":
            "sample spaces, events, P(), conditional_P(), bayes_theorem(),\n"
            "                   total_probability(), combinatorics (factorial ... derangements,\n"
            "                   Stirling, Bell, Catalan), independence/exclusion checks",
        "distributions":
            "47 distribution classes behind ONE common interface:\n"
            "                   .pdf()/.pmf(), .cdf(), .ppf(), .rvs(), .mean(), .var(),\n"
            "                   .skewness(), .kurtosis(), .entropy(), .mgf(), .cf(),\n"
            "                   .fit(), .ks_test()",
        "montecarlo":
            "quasi-random sequences (Sobol, Halton, Faure, Niederreiter,\n"
            "                   digital nets), crude_mc() / QMC / importance / rejection /\n"
            "                   stratified estimators with honest standard errors, variance\n"
            "                   reduction (antithetic, control variates, Latin hypercube,\n"
            "                   conditioned MC), applications (integration, pi, option\n"
            "                   pricing, VaR/ES, reliability, sensitivity)",
        "timeseries":
            "AR/MA/ARMA/ARIMA/SARIMA/ARFIMA, VAR/VARMA/VECM, GARCH family\n"
            "                   (ARCH..FIGARCH, MGARCH/DCC), Kalman/EKF/UKF/particle\n"
            "                   filters, HMM & regime switching, changepoint detection,\n"
            "                   spectral analysis (periodogram, CWT/DWT/STFT/Hilbert),\n"
            "                   ADF/KPSS/Ljung-Box/Granger diagnostics, forecasting &\n"
            "                   backtesting",
        "gaussian_processes":
            "GP regression & classification: composable kernel zoo\n"
            "                   (RBF, Matern, Periodic, Linear, Polynomial,\n"
            "                   RationalQuadratic, WhiteNoise, SpectralMixture, NN,\n"
            "                   ArcCosine) with +/*/** operators, exact inference,\n"
            "                   Laplace/EP/VI classification engines, FITC/VFE sparse\n"
            "                   approximations, DeepGP, hyperparameter optimization",
        "copulas":
            "dependence modeling: elliptical (Gaussian, Student-t),\n"
            "                   Archimedean (Clayton, Gumbel, Frank, Joe, AMH, BB1, BB7)\n"
            "                   + Plackett, empirical copulas (Empirical, Checkerboard,\n"
            "                   Beta/Bernstein), C-/D-/R-vines with AIC pair selection &\n"
            "                   rotations, CopulaFit dispatcher, Kendall's tau /\n"
            "                   Spearman's rho / tail dependence",
        "survival":
            "survival & reliability analysis: Kaplan-Meier, Nelson-Aalen,\n"
            "                   life tables, parametric fits (Weibull, Exponential,\n"
            "                   LogNormal, LogLogistic, Gompertz), Cox PH (Breslow/Efron)\n"
            "                   with stratification, Weibull AFT, Aalen additive hazards,\n"
            "                   Fine-Gray competing risks, log-rank test family,\n"
            "                   Aalen-Johansen CIF",
        "queueing":
            "queueing theory & networks: M/M/1, M/M/c, M/M/inf, M/D/1,\n"
            "                   M/G/1, GI/G/1 (Kingman), priority queues, Erlang B/C and\n"
            "                   Engset formulas, Jackson/closed/BCMP networks with\n"
            "                   mean-value analysis, Little's law, discrete-event\n"
            "                   simulation with warmup filtering",
        "information_theory":
            "information-theoretic measures: Shannon/Renyi/Tsallis/\n"
            "                   differential/max entropy, divergences (KL, Jensen-Shannon,\n"
            "                   Wasserstein, Hellinger, TV, chi-square, alpha), mutual-\n"
            "                   information quantities, channel capacity (BSC/BEC/Z),\n"
            "                   transfer entropy, Huffman coding, typical sets, AEP",
        "levy_processes":
            "Levy & advanced stochastic processes: Levy-Khintchine core,\n"
            "                   stable/subordinated processes, subordinators (Gamma,\n"
            "                   Inverse-Gaussian, stable, tempered), jump-diffusion pricing\n"
            "                   (Merton, Kou, Bates, VG/CGMY/NIG), Hawkes/Cox/renewal/\n"
            "                   branching/semi-Markov processes, SDE solvers (Euler-Maruyama\n"
            "                   .. Kloeden-Platen)",
        "financial_stochastics":
            "quantitative finance: option pricing (Black-Scholes, trees,\n"
            "                   Monte Carlo, Longstaff-Schwartz, Fourier/COS) & Greeks,\n"
            "                   stochastic/local vol (Heston, SABR, rough Heston/Bergomi,\n"
            "                   Dupire, LVSV, variance swaps), short-rate models (Vasicek,\n"
            "                   CIR, Hull-White, Ho-Lee, G2++, Black-Karasinski, LMM, HJM),\n"
            "                   risk (VaR/ES/stress/scenario), credit (CDS, Merton, rating\n"
            "                   migration, copula portfolio loss), portfolio construction\n"
            "                   (mean-variance, Black-Litterman, risk parity)",
        "statistics":
            "classical statistics: descriptive stats, MLE/MOM/Bayesian\n"
            "                   conjugate/bootstrap/jackknife/delta-method/profile-likelihood\n"
            "                   estimation, z/t/chi2/F/ANOVA/MANOVA/rank/normality/multiple-\n"
            "                   comparison tests, OLS/GLM/ridge/lasso/elastic-net/quantile\n"
            "                   regression, PCA/factor analysis/canonical correlation/\n"
            "                   discriminant analysis/clustering/MDS",
        "random_matrix":
            "random matrix theory: GOE/GUE/GSE, Wigner, Wishart/inverse-\n"
            "                   Wishart, CUE, Ginibre-type ensembles; semicircle, Marchenko-\n"
            "                   Pastur and Tracy-Widom laws as full distributions; beta-\n"
            "                   Hermite/Laguerre and Jacobi ensembles; Haar O(n)/U(n)/Sp(n);\n"
            "                   spacing ratios, level repulsion, empirical spectra, edge\n"
            "                   (Tracy-Widom / Edelman) statistics",
        "advanced_mcmc":
            "MCMC & variational inference: Metropolis/Gibbs/adaptive\n"
            "                   (AM, RAM) samplers, HMC/NUTS/MALA/manifold MALA/Riemannian\n"
            "                   HMC/NeuTra, slice samplers (stepping, doubling, elliptical,\n"
            "                   polar), replica exchange & parallel tempering, SMC, particle\n"
            "                   MCMC, reversible-jump & product-space transdimensional\n"
            "                   samplers, R-hat/ESS/Geweke/Raftery-Lewis diagnostics,\n"
            "                   mean-field/ADVI/black-box VI, planar flows, SVGD",
        "numerical_methods":
            "numerical analysis backbone: Gauss quadrature (Legendre,\n"
            "                   Hermite, Chebyshev) via Golub-Welsch, adaptive Gauss-Kronrod/\n"
            "                   Simpson, Romberg, tensor/Smolyak cubature; ODE solvers Euler\n"
            "                   .. RK4 .. embedded Dormand-Prince .. Adams-Bashforth-Moulton ..\n"
            "                   implicit BDF, Euler-Maruyama/Milstein SDE paths; native linear\n"
            "                   algebra (Pade expm/logm, Cholesky, Jacobi/QR eigendecomposition,\n"
            "                   one-sided-Jacobi SVD, Householder/Givens QR, Francis-shift real\n"
            "                   & complex Schur); Bisection/Brent/Secant/Newton/fixed-point root\n"
            "                   finding; splines/PCHIP/barycentric/Chebyshev/NURBS interpolation;\n"
            "                   finite-difference/finite-element/boundary-element/spectral PDE\n"
            "                   solvers plus a FEniCS-style adapter with a native fallback",
        "bayesian":
            "Bayesian inference: priors/likelihoods/posteriors (conjugate,\n"
            "                   grid, Laplace, VI, importance sampling, SMC, MCMC via\n"
            "                   advanced_mcmc), ten conjugate families with predictives &\n"
            "                   evidence, Bayesian linear/logistic regression, naive Bayes,\n"
            "                   hierarchical normal model, finite mixtures, discrete Bayesian\n"
            "                   networks, Dirichlet-process mixtures, AIC/BIC/DIC/WAIC/\n"
            "                   PSIS-LOO/TIC & Bayes factors, Laplace/EP/VI/importance\n"
            "                   posterior approximations",
        "robust_statistics":
            "robust statistics: trimmed/winsorized means, median\n"
            "                   (Maritz-Jarrett SE), Hodges-Lehmann, L/M/R-estimators,\n"
            "                   MAD/Qn/Sn/IQR/biweight/tau/Huber scales, Theil-Sen/Siegel/\n"
            "                   RANSAC/FAST-LTS/FAST-S+MM/Huber regression, FAST-MCD/MVE/\n"
            "                   OGK covariance, robust correlation (Spearman/Kendall/\n"
            "                   Gaussian-rank/quadrant), Ledoit-Wolf/OAS/constant-\n"
            "                   correlation shrinkage, robust/wild/block/stationary\n"
            "                   bootstraps",
        "nonparametric":
            "distribution-free methods: kernel/adaptive/kNN/orthogonal-\n"
            "                   series/log-spline density estimation, empirical\n"
            "                   distribution/CDF/characteristic-function estimators,\n"
            "                   Glivenko-Cantelli & empirical likelihood, permutation/\n"
            "                   bootstrap/Mood/Kruskal-Wallis/Friedman/sign/runs/\n"
            "                   Anderson-Darling/Cramer-von Mises tests, Spearman/Kendall/\n"
            "                   distance/Hoeffding dependence measures, local-polynomial/\n"
            "                   isotonic/spline/quantile regression",
        "optimization":
            "stochastic & numerical optimization: gradient descent and the\n"
            "                   adaptive-step family (AdaGrad/RMSProp/Adadelta/Adam/\n"
            "                   NADAM/AMSGrad), Newton/BFGS/L-BFGS/conjugate-gradient/\n"
            "                   trust-region/Levenberg-Marquardt, simulated annealing,\n"
            "                   genetic algorithms, particle swarm, differential\n"
            "                   evolution, ant colony, CMA-ES, GP-surrogate Bayesian\n"
            "                   optimization, Robbins-Monro/Kiefer-Wolfowitz/SPSA\n"
            "                   stochastic approximation, cross-entropy method,\n"
            "                   sample-average approximation, and penalty/augmented-\n"
            "                   Lagrangian/active-set/interior-point constrained solvers",
        "experimental_design":
            "design of experiments: full/fractional factorials (resolution,\n"
            "                   aliases, fold-over), Plackett-Burman, central composite,\n"
            "                   Box-Behnken, Latin and Graeco-Latin squares, D/A/G/I/T-\n"
            "                   and Bayesian optimal designs, Latin hypercube/maximin/\n"
            "                   minimax/uniform/orthogonal-array space-filling designs,\n"
            "                   response surfaces with canonical analysis and ANOVA,\n"
            "                   polynomial chaos, kriging surrogates, DOE ANOVA, main\n"
            "                   effects, Lenth normal plots, Morris and Sobol sensitivity",
        "spatial_statistics":
            "geostatistics: variogram models and fitting, simple/ordinary/\n"
            "                   universal/co-/indicator/disjunctive kriging, covariance-\n"
            "                   driven Gaussian random fields (Cholesky/circulant),\n"
            "                   Brownian/fractional-Brownian sheets, Poisson/Thomas/\n"
            "                   Matern-cluster/log-Gaussian-Cox point processes, Ripley's\n"
            "                   K and pair correlation, Moran's I/Geary's C/Getis-Ord and\n"
            "                   nearest-neighbour spatial autocorrelation tests",
        "viz":
            "statistical visualization: pdf/pmf/cdf/survival/hazard, QQ/PP-\n"
            "                   plots, histograms, KDE; ACF/PACF, periodogram/\n"
            "                   spectrogram/wavelet scalograms, trajectories; MCMC\n"
            "                   trace/posterior/pair plots, regression residual/\n"
            "                   leverage/influence, funnel plots; heatmaps,\n"
            "                   correlation matrices, copula views, PCA biplots,\n"
            "                   dendrograms; Markov-chain diagrams, Brownian fans, GP\n"
            "                   bands, Kaplan-Meier curves, variograms, eigenvalue\n"
            "                   spectra -- native SVG rendering, matplotlib optional",
        "utils":
            "infrastructure & utilities: seeding/reproducible streams,\n"
            "                   benchmarking/profiling, parallel/GPU/JIT backends,\n"
            "                   reproducibility (version locks, environment capture,\n"
            "                   experiment logging), distribution fitting & goodness-\n"
            "                   of-fit, outlier detection, missing-data imputation,\n"
            "                   serialization (JSON/pickle/npz), and interop with\n"
            "                   numpy/scipy/pandas/torch/jax -- the last four lazily\n"
            "                   imported, never a hard dependency",
    }

    blocks = []
    total_names = 0
    for module_name in stochpylib.__all__:
        if not hasattr(stochpylib, module_name):
            continue
        names = _module_public_names(module_name)
        total_names += len(names)
        label = module_name
        # >= not >: a label of exactly 17 chars would leave no separator before the summary.
        pad = "\n                   " if len(label) >= 17 else " " * (17 - len(label))
        summary = summaries.get(module_name, "see the module README")
        block = f"  {label}{pad}{summary}\n                   [{len(names)} public names]"
        if module_name == "distributions":
            class_names = [n for n in names
                           if n not in ("Distribution", "MultivariateDistribution")]
            name_block = textwrap.fill(
                ", ".join(sorted(class_names)),
                width=88,
                initial_indent="                   ",
                subsequent_indent="                   ",
            )
            block = f"  {label}{pad}{summary}\n{name_block}\n" \
                    f"                   [{len(names)} public names]"
        blocks.append(block)
    header = (f"  implemented modules: {len(stochpylib.__all__)} of 23 planned, "
              f"{total_names} public names total\n")
    return header + "\n".join(blocks)


def cmd_version(list_versions=False, _meta=None):
    """Print installed version + PyPI latest (and optionally all releases)."""
    installed = get_version()
    print(installed)
    meta = _meta if _meta is not None else fetch_pypi_meta()
    if meta is None or not meta.get("latest"):
        print("PyPI check unavailable (offline, or disabled via "
              "STOCHPYLIB_SKIP_UPDATE_CHECK).")
        meta = None
    else:
        status = update_available(installed, meta)
        latest = meta.get("latest", "")
        if status == "update":
            print(f"latest on PyPI: {latest}  (update available: run 'spl update')")
        elif status == "current":
            print(f"latest on PyPI: {latest}  (up to date)")
        else:
            print(f"latest on PyPI: {latest}  (installed version is newer / unreleased)")
    if list_versions:
        releases = (meta or {}).get("releases", [])
        if not releases:
            print("no published releases found on PyPI")
            return 0
        print(f"{len(releases)} published versions:")
        for rel in releases:
            marks = []
            if rel == installed:
                marks.append("* installed")
            if meta is not None and rel == meta.get("latest"):
                marks.append("latest")
            print(f"  {rel:<14}{'  '.join(marks)}")
    return 0


_UNSET = object()


def cmd_update(vers=None, yes=False, dry_run=False, force=False,
               _meta=_UNSET, _run=None, _input=None, _mode=None):
    """Switch the installed PyPI package to another published version.

    ``_meta`` is an injection point for tests: passing ``None`` simulates an
    unreachable PyPI; leaving it unset performs the real (forced) fetch.
    """
    installed = get_version()
    mode = _mode() if _mode is not None else install_mode()
    if mode in ("editable", "source", "local") and not force:
        print(f"stochpylib is installed from source ({mode}); 'spl update' manages")
        print("the pip-installed package and would not affect this checkout.")
        print("Re-install from source instead, or override with --force.")
        return 1
    meta = fetch_pypi_meta(force=True) if _meta is _UNSET else _meta
    if meta is None or not meta.get("releases"):
        print("Could not reach PyPI - nothing to compare against "
              "(check your connection, or set STOCHPYLIB_SKIP_UPDATE_CHECK=0).")
        return 1
    target = vers if vers is not None else meta["latest"]
    if target not in meta["releases"]:
        print(f"version {target} is not published on PyPI.")
        known = meta["releases"][-6:]
        print(f"recent published versions: {', '.join(known)}")
        return 1
    cmd = [sys.executable, "-m", "pip", "install", f"stochpylib=={target}"]
    print("Update plan:")
    print(f"  installed : {installed} ({mode})")
    print(f"  target    : {target}")
    print(f"  command   : {' '.join(cmd)}")
    if dry_run:
        print("Dry run - nothing executed.")
        return 0
    if not yes:
        ask = _input or input
        answer = ask("Proceed with the pip command above? [y/N] ")
        if str(answer).strip().lower() not in ("y", "yes"):
            print("Aborted - nothing changed.")
            return 1
    import subprocess

    runner = _run if _run is not None else subprocess.run
    result = runner(cmd)
    code = getattr(result, "returncode", 0)
    if code == 0:
        print(f"Done - stochpylib {target} installed. Re-run 'spl --version' to verify.")
    else:
        print(f"pip exited with code {code}; the installation was not changed by spl.")
    return code


def cmd_info():
    """Environment report: interpreter, dependencies, install mode, inventory."""
    import platform

    import numpy
    import scipy

    import stochpylib
    from stochpylib import _config
    from stochpylib.utils import _backends

    print(f"stochpylib {get_version()} ({install_mode()} install)")
    print(f"  python : {platform.python_version()} ({platform.system()} {platform.release()})")
    print(f"  numpy  : {numpy.__version__}")
    print(f"  scipy  : {scipy.__version__}")
    total = 0
    print("  modules:")
    for name in stochpylib.__all__:
        n = len(_module_public_names(name))
        total += n
        print(f"    {name:<20}{n:>4} public names")
    print(f"  total  : {total} public names across {len(stochpylib.__all__)} modules")
    backends = ", ".join(f"{k}={'yes' if _backends.is_installed(k) else 'no'}"
                         for k in sorted(_backends._EXTRAS))
    print(f"  optional backends: {backends}")
    from stochpylib.cli_machine import hardware_class, ram_gb

    ram = ram_gb()
    gpu_hint = "gpu-capable" if _backends.is_installed("cupy") else "cpu"
    ram_note = f"{ram} GB RAM" if ram else "RAM unknown"
    prof = _config.profile_path()
    state = ("applied (STOCHPYLIB_PROFILE set)" if _config.profile_opted_in() else
             ("saved, not applied (opt in with STOCHPYLIB_PROFILE=1)" if prof.is_file() else "none"))
    print(f"  machine: {ram_note}, {gpu_hint}; performance profile: {state}")
    print("  verify : spl --test (offline self-check suite, no pytest needed)")
    return 0


def _show_candidates():
    """``{name: [owning module paths, ...]}`` over every public name in the library.

    A handful of names are exported by more than one module (e.g. ``GaussianRandomField``
    by both ``levy_processes`` and ``spatial_statistics``); this keeps every owner instead
    of silently picking one.
    """
    import stochpylib

    candidates = {}
    for module_name in stochpylib.__all__:
        mod = getattr(stochpylib, module_name, None)
        if mod is None:
            continue
        for attr in getattr(mod, "__all__", []):
            candidates.setdefault(attr, []).append(f"stochpylib.{module_name}")
    return candidates


def _show_entry(module_path, name):
    import inspect

    module = __import__(module_path, fromlist=[name])
    obj = getattr(module, name)
    print(f"{module_path}.{name}")
    try:
        print(inspect.signature(obj))
    except (TypeError, ValueError):
        pass  # builtins / classes without clean signatures
    doc = inspect.getdoc(obj)
    if doc:
        print()
        print(doc)


def cmd_show(name):
    """Print the qualified path, signature and docstring of a public name.

    ``name`` may be unqualified (searches every module; an ambiguous name prints its
    first owner, then an ``also exported by:`` line listing the rest) or qualified as
    ``module.Name`` / ``stochpylib.module.Name`` to pick one owner directly.
    """
    candidates = _show_candidates()

    if "." in name:
        module_part, _, attr = name.rpartition(".")
        module_path = module_part if module_part == "stochpylib" \
            or module_part.startswith("stochpylib.") else f"stochpylib.{module_part}"
        owners = candidates.get(attr, [])
        if module_path in owners:
            _show_entry(module_path, attr)
            return 0
        print(f"unknown qualified name: {name!r}")
        if owners:
            print(f"{attr!r} is exported by: {', '.join(owners)}")
        return 1

    if name in candidates:
        owners = candidates[name]
        _show_entry(owners[0], name)
        if len(owners) > 1:
            print()
            print(f"also exported by: {', '.join(owners[1:])} "
                  f"(use '{owners[0]}.{name}' etc. to disambiguate)")
        return 0
    lower_map = {k.lower(): k for k in candidates}
    if name.lower() in lower_map:
        return cmd_show(lower_map[name.lower()])
    close = difflib.get_close_matches(name, list(candidates), n=5, cutoff=0.4)
    print(f"unknown public name: {name!r}")
    if close:
        print(f"did you mean: {', '.join(close)}?")
    return 1


def cmd_cite():
    """Print citation text (plain + BibTeX) for research use."""
    import stochpylib

    print("If stochpylib is useful in research, please cite it:")
    print()
    print("  Leon Schwarzkopf (2026). stochpylib: probability, distributions,")
    print("  stochastic processes, and statistical computing in one package.")
    print(f"  Version {get_version()}.")
    print("  https://github.com/leon1706-lol/Stochpylib")
    print()
    print("BibTeX:")
    print("@misc{stochpylib,")
    print("  author       = {Schwarzkopf, Leon},")
    print("  title        = {{stochpylib}: probability, distributions, stochastic")
    print("                 processes, and statistical computing in one package},")
    print("  year         = {2026},")
    print("  howpublished = {\\url{https://github.com/leon1706-lol/Stochpylib}},")
    print(f"  note         = {{Version {get_version()}}}")
    print("}")
    return 0


def _build_parser(with_overview=True):
    version = get_version()
    overview = _implemented_overview() if with_overview else "(run 'spl --help' for the module inventory)"
    description = f"""\
stochpylib {version} - probability, distributions, stochastic processes, and statistical
computing in one package (aiming to replace stitching together scipy.stats, statsmodels,
pymc, arch, lifelines, copulas).

What the installed copy offers:

{overview}

Quick start:

    from stochpylib.probability import bayes_theorem, total_probability
    p_pos = total_probability((0.99, 0.01), (0.05, 0.99))
    p_disease = bayes_theorem(0.01, 0.99, p_pos)

    from stochpylib.distributions import Normal
    d = Normal(0.0, 1.0)
    d.pdf(0.0); d.cdf(1.96); d.ppf(0.975); d.rvs(100, random_state=0)
    fitted = Normal.fit(data)

Try a live mini-example:  spl demo <module>   (bare 'spl demo' lists them)
"""

    parser = argparse.ArgumentParser(
        prog="spl",
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "subcommands: update, info, show, demo, cite, hardware, bench, migrate - run 'spl <command> --help'\n"
            "for details.\n\n"
            "status: all 23 planned modules are implemented (794/794 spec names) -\n"
            "see the repository README and development/Implementation-Checklist.md.\n\n"
            "docs: README.md - contributing: CONTRIBUTING.md - security: SECURITY.md"
        ),
    )
    parser.add_argument(
        "--version", action="store_true",
        help="print the installed stochpylib version, then the latest version on PyPI")
    parser.add_argument(
        "--list", action="store_true", dest="list_versions",
        help="with --version: list every version published on PyPI "
             "(installed marked with '*', newest marked 'latest')")
    parser.add_argument(
        "--test", action="store_true", dest="run_selftest",
        help="run the built-in self-check suite against this installation")

    sub = parser.add_subparsers(dest="command", metavar="<command>")
    p_update = sub.add_parser(
        "update", help="switch the installed PyPI package to another version")
    p_update.add_argument("--vers", default=None, metavar="VERSION",
                          help="target version (default: latest published)")
    p_update.add_argument("--yes", action="store_true",
                          help="skip the confirmation prompt")
    p_update.add_argument("--dry-run", action="store_true", dest="dry_run",
                          help="print the plan and the exact pip command, execute nothing")
    p_update.add_argument("--force", action="store_true",
                          help="proceed even for editable/source installs")
    sub.add_parser("info", help="environment report: python/numpy/scipy versions, "
                                "install mode, module inventory")
    p_show = sub.add_parser("show", help="signature + docstring of a public name")
    p_show.add_argument("name", help="e.g. Normal, GARCH, bayes_theorem")
    p_demo = sub.add_parser("demo", help="run a live mini-example (bare: list demos)")
    p_demo.add_argument("module", nargs="?", default=None,
                        help="one of the implemented modules, e.g. queueing")
    sub.add_parser("cite", help="citation text (plain + BibTeX)")
    from stochpylib import cli_bench, cli_machine, cli_migrate

    cli_machine.add_parsers(sub)
    cli_bench.add_parser(sub)
    cli_migrate.add_parser(sub)
    return parser


def main(argv=None):
    tokens = sys.argv[1:] if argv is None else list(argv)
    parser = _build_parser(with_overview=not tokens or any(t in ("-h", "--help") for t in tokens))
    args = parser.parse_args(argv)

    if args.version:
        return cmd_version(list_versions=args.list_versions)
    if args.run_selftest:
        from stochpylib.selftest import run

        failures = run(verbose=True)
        if failures:
            print(f"SELFTEST FAILED: {failures} failing check(s)", file=sys.stderr)
            return 1
        return 0
    if args.command == "update":
        return cmd_update(vers=args.vers, yes=args.yes, dry_run=args.dry_run,
                          force=args.force)
    if args.command == "info":
        return cmd_info()
    if args.command == "show":
        return cmd_show(args.name)
    if args.command == "demo":
        from stochpylib.cli_demo import run_demo

        return run_demo(args.module)
    if args.command == "cite":
        return cmd_cite()
    if args.command == "hardware":
        from stochpylib.cli_machine import run_hardware

        return run_hardware(args)
    if args.command == "bench":
        from stochpylib.cli_bench import cmd_bench

        return cmd_bench(args)
    if args.command == "migrate":
        from stochpylib.cli_migrate import run_migrate

        return run_migrate(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())

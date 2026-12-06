"""Library-level conformance and cross-module integration tests.

This suite is intentionally NOT one package module: it pins the public
surface of every implemented module against the design spec (so names can
never silently disappear again — see development/Probleme.md [21] for the
motivating incident) and exercises end-to-end workflows that cross module
boundaries.

The spec-name lists are generated from
development/Implementation-Checklist.md (the project's own tracking source)
via tests/library/_spec_names.json; regenerate with
tests/library/_extract_spec_names.py at the repo root if the checklist
changes.
"""

import json
import os

import numpy as np
import pytest
from scipy import stats

import stochpylib
from stochpylib import (
    advanced_mcmc,
    bayesian,
    copulas,
    distributions,
    experimental_design,
    financial_stochastics,
    gaussian_processes,
    information_theory,
    levy_processes,
    montecarlo,
    nonparametric,
    numerical_methods,
    optimization,
    probability,
    queueing,
    random_matrix,
    robust_statistics,
    spatial_statistics,
    statistics,
    survival,
    timeseries,
    utils,
    viz,
)

_SPEC = json.load(open(os.path.join(os.path.dirname(__file__),
                                    "_spec_names.json"), encoding="utf-8"))

_MODULES = {
    "probability": probability,
    "distributions": distributions,
    "montecarlo": montecarlo,
    "timeseries": timeseries,
    "gaussian_processes": gaussian_processes,
    "copulas": copulas,
    "survival": survival,
    "levy_processes": levy_processes,
    "financial_stochastics": financial_stochastics,
    "statistics": statistics,
    "random_matrix": random_matrix,
    "queueing": queueing,
    "information_theory": information_theory,
    "advanced_mcmc": advanced_mcmc,
    "numerical_methods": numerical_methods,
    "bayesian": bayesian,
    "robust_statistics": robust_statistics,
    "nonparametric": nonparametric,
    "optimization": optimization,
    "experimental_design": experimental_design,
    "spatial_statistics": spatial_statistics,
    "utils": utils,
    "viz": viz,
}

# Documented public extras beyond the 229 spec names (utilities and result objects), pinned so they
# can't silently disappear.
_EXTRAS = {
    "distributions": {"Distribution", "MultivariateDistribution"},
    "montecarlo": {"MCResult", "DigitalNetBase2"},
    "timeseries": {"ForecastResult", "TestResult", "ChangePointResult",
                   "BOCPDResult"},
    "gaussian_processes": {"BaseKernel", "StationaryKernel",
                           "NonStationaryKernel", "StationaryKernelOp",
                           "NonStationaryKernelOp", "cholesky_with_jitter"},
    "copulas": {"BaseCopula"},
    "survival": {"SurvivalFitter"},
    "queueing": {"BaseQueue", "QueueResult", "erlang_b_formula", "erlang_c_formula",
                 "engset_formula", "NetworkSimulation"},
    "information_theory": set(),
    "probability": set(),
    "levy_processes": set(),
    "financial_stochastics": set(),
    "statistics": {"TestResult", "EstimateResult", "DescribeResult", "RegressionResult",
                   "PCAResult", "FactorResult", "CanonicalCorrelationResult",
                   "DiscriminantResult", "ClusterResult", "MDSResult"},
    "random_matrix": {"MatrixEnsemble", "CircularLaw"},
    "advanced_mcmc": {"LogDensity", "MCMCSampler", "RafteryLewisResult"},
    "numerical_methods": {"QuadratureResult", "RootResult", "ODESolution",
                          "SDESolution", "Mesh"},
    "bayesian": {"Prior", "Likelihood", "ConjugateFamily", "Posterior",
                "PosteriorApproximation", "ICResult", "EmpiricalPredictive"},
    "robust_statistics": {"RobustEstimator", "RobustRegressor", "RobustCovarianceEstimator",
                          "Resampler", "SiegelRegression"},
    "nonparametric": {"NonparametricDensity", "NonparametricTest", "DependenceMeasure",
                      "NonparametricRegressor", "AndersonDarling"},
    "optimization": {"Objective", "Optimizer", "PopulationOptimizer",
                     "ConstrainedOptimizer", "OptimizeResult"},
    "experimental_design": {"Design", "DesignGenerator", "OptimalDesign"},
    "spatial_statistics": {"SpatialWeights", "SpatialFunction", "SARModel", "CARModel", "ObservationWindow",
                           "SpaceTimeVariogram", "SpaceTimeKriging"},
    "utils": {"FitResult", "OutlierResult", "from_pickle", "grad", "jacobian", "hessian", "value_and_grad"},
    "viz": {"Figure", "Axes", "plot_surface", "plot_scatter3d"},
}

DISTRIBUTION_METHODS_DOC = (".pdf()/.pmf()", ".cdf()", ".ppf()", ".rvs()",
                            ".mean()", ".var()", ".skewness()", ".kurtosis()",
                            ".entropy()", ".mgf()", ".cf()", ".fit()",
                            ".ks_test()")
_METHOD_NAMES = ("pdf", "cdf", "ppf", "rvs", "mean", "var", "skewness",
                 "kurtosis", "entropy", "mgf", "cf", "fit", "ks_test")


@pytest.mark.parametrize("name", sorted(_MODULES))
def test_spec_names_present(name):
    mod = _MODULES[name]
    missing = [n for n in _SPEC[name] if not hasattr(mod, n)]
    assert not missing, f"{name}: spec names missing from exports: {missing}"


@pytest.mark.parametrize("name", sorted(_EXTRAS))
def test_documented_extras_present(name):
    mod = _MODULES[name]
    missing = [n for n in _EXTRAS[name] if not hasattr(mod, n)]
    assert not missing, f"{name}: documented extras missing: {missing}"


def test_total_spec_name_count():
    implemented = ("probability", "montecarlo", "timeseries",
                   "gaussian_processes", "copulas", "survival", "queueing",
                   "information_theory", "levy_processes",
                   "financial_stochastics", "statistics", "random_matrix",
                   "advanced_mcmc", "numerical_methods", "bayesian",
                   "robust_statistics", "nonparametric", "optimization",
                   "experimental_design", "spatial_statistics", "viz", "utils")
    total = sum(len(_SPEC[k]) for k in implemented) + 60
    assert total == 794


# Multivariate: pdf instead of pmf; mgf/cf take a vector (or matrix) argument.
_MULTIVARIATE = {"Multinomial", "Dirichlet", "InverseWishart",
                 "MultivariateNormal", "MultivariatePareto", "MultivariateT",
                 "Wishart"}


def test_every_distribution_class_exposes_common_interface():
    classes = [n for n in distributions.__all__
               if n not in ("Distribution", "MultivariateDistribution")]
    assert len(classes) == 47
    for name in classes:
        cls = getattr(distributions, name)
        required = set(_METHOD_NAMES) | {"pmf"}
        if name in _MULTIVARIATE:
            required -= {"pmf"}
            required |= {"pdf"}
        for meth in sorted(required):
            assert hasattr(cls, meth), f"{name}.{meth} missing"


def test_top_level_package_wiring():
    assert set(stochpylib.__all__) == {
        "advanced_mcmc", "bayesian", "copulas", "distributions", "experimental_design",
        "financial_stochastics", "gaussian_processes", "information_theory", "levy_processes",
        "montecarlo", "nonparametric", "numerical_methods", "optimization",
        "probability", "queueing", "random_matrix", "robust_statistics", "spatial_statistics",
        "statistics", "survival", "timeseries", "utils", "viz"}
    # Version consistency, never a literal: the installed metadata and in-code __version__ must
    # agree.
    from importlib.metadata import version, PackageNotFoundError
    try:
        assert version("stochpylib") == stochpylib.__version__
    except PackageNotFoundError:  # running from source without install
        pass


def test_montecarlo_reliability_driven_by_library_weibull():
    """E2E: reliability_mc consumes library distribution objects and matches
    the closed-form failure probability of a stress-strength problem."""
    from stochpylib.distributions import Weibull
    p_true = 1 - np.exp(-0.25)
    res = montecarlo.reliability_mc(
        lambda X: X[:, 0], [Weibull(2.0, 10.0)], threshold=5.0, n=100_000,
        random_state=7)
    assert abs(res.estimate - p_true) < 4 * np.sqrt(
        p_true * (1 - p_true) / 100_000)


def test_t_copula_margins_follow_library_student_t():
    """E2E: copulas -> distributions. Mapping the t-copula sample through the
    library Student_t quantile function must produce t(4)-distributed margins
    (KS against scipy.stats.t as oracle), i.e. dependence + margins compose."""
    from stochpylib.copulas.elliptical import StudentTCopula
    rng = np.random.default_rng(31)
    R = np.array([[1.0, .5], [.5, 1.0]])
    z = rng.standard_normal((4000, 2)) @ np.linalg.cholesky(R).T
    w = rng.chisquare(4, 4000)
    t_draws = z * np.sqrt(4 / w)[:, None]
    data = stats.t.cdf(t_draws, 4)

    fitted = StudentTCopula().fit(data)
    assert 3.0 < fitted.df_ < 6.5
    lib = distributions.Student_t(4)
    x_t = np.asarray(lib.ppf(data[:, 0]), dtype=float)
    ks = stats.kstest(x_t, lambda q: stats.t.cdf(q, 4)).statistic
    assert ks < 0.05


def test_arima_and_gp_forecasts_agree_on_smooth_series():
    """E2E: timeseries <-> gaussian_processes. On a smooth low-noise series
    both forecasters must track the truth at short horizons (AR(2) and an RBF
    GP both revert to the mean beyond ~one period, so 10 steps is the fair
    horizon)."""
    rng = np.random.default_rng(91)
    t = np.arange(300)
    y = np.sin(2 * np.pi * t / 50) + 0.03 * rng.standard_normal(300)
    arima_fc = timeseries.ARIMA(2, 0, 0).fit(y[:260]).forecast(horizon=20)
    gp_fc = gaussian_processes.GPTimeSeriesModel(
        length_scale=12.0, noise=0.05).fit(y[:260]).forecast(horizon=20)
    truth = y[260:280]
    err_a = float(np.max(np.abs(np.asarray(arima_fc.mean)[:10] - truth[:10])))
    err_g = float(np.max(np.abs(np.asarray(gp_fc.mean)[:10] - truth[:10])))
    assert err_a < 0.35, err_a
    assert err_g < 0.25, err_g


def test_copulafit_sample_refit_round_trip():
    """E2E: copulas self-contained fit -> sample -> refit consistency."""
    data = copulas.ClaytonCopula(theta=3.0).sample(2500, random_state=5)
    fit1 = copulas.CopulaFit(families=("clayton", "gumbel", "gaussian")).fit(
        data)
    assert fit1.best_name_ == "clayton"
    s = fit1.best_.sample(8000, random_state=6)
    fit2 = copulas.ClaytonCopula().fit(s)
    tau_model = fit1.best_.kendall_tau()
    tau_refit = copulas.ClaytonCopula(theta=fit2.theta_).kendall_tau()
    assert abs(tau_model - tau_refit) < 0.04


def test_qmc_integral_agrees_between_apis():
    """E2E: montecarlo internal consistency — Sobol-driven QMC integral
    matches the crude estimator and dense quadrature on a smooth integrand."""
    f = lambda pts: (np.sin(2 * np.pi * pts[:, 0]) *
                     np.cos(np.pi * pts[:, 1]))
    qmc_res = montecarlo.MonteCarloIntegration(
        f, bounds=[(0, 1), (0, 1)], method="qmc", sequence="sobol",
        random_state=3).estimate(n=16384)
    qmc = float(qmc_res.estimate)
    crude = montecarlo.crude_mc(f, n=16384, dim=2, random_state=4)
    g = np.linspace(0, 1, 801)
    uu, vv = np.meshgrid(g, g)
    exact = float(np.trapezoid(
        np.trapezoid(f(np.column_stack([uu.ravel(), vv.ravel()])
                       ).reshape(801, 801), g, axis=1), g))
    assert abs(qmc - exact) < 5e-3
    assert abs(crude.estimate - exact) < 4 * crude.std_error


def test_survival_uses_library_weibull_for_parametric_fit():
    """E2E: survival -> distributions. WeibullSurvival recovers parameters
    from data generated by the library's own Weibull distribution."""
    from stochpylib.distributions import Weibull as LibWeibull
    rng = np.random.default_rng(50)
    dist = LibWeibull(1.5, 10.0)
    t_potential = np.asarray(dist.rvs(3000, random_state=51), dtype=float)
    c = rng.uniform(2, 30, 3000)
    dur = np.minimum(t_potential, c)
    ev = (t_potential <= c).astype(int)
    ws = survival.WeibullSurvival().fit(dur, ev)
    assert abs(ws.params_["shape"] - 1.5) < .15
    assert abs(ws.params_["scale"] - 10) < 1.2


def test_montecarlo_reliability_with_survival_km_cross_check():
    """E2E: montecarlo <-> survival. reliability MC failure probability is
    consistent with the Kaplan-Meier estimate at the same threshold."""
    rng = np.random.default_rng(52)
    t_true = rng.exponential(2, 5000)
    c = rng.uniform(.2, 8, 5000)
    dur = np.minimum(t_true, c)
    ev = (t_true <= c).astype(int)

    km = survival.KaplanMeier().fit(dur, ev)
    km_s_at_2 = float(km.predict([2.0])[0])

    from stochpylib.distributions import Exponential as DExp
    res = montecarlo.reliability_mc(
        lambda X: X[:, 0], [DExp(0.5)], threshold=2.0, n=100_000,
        random_state=53)
    mc_fail = res.estimate

    assert abs((1 - km_s_at_2) - mc_fail) < .06


def test_random_matrix_wishart_spectrum_flows_into_statistics_test_result():
    """E2E: random_matrix -> distributions -> statistics. A Wishart ensemble sampled
    through the library Wishart distribution has a Marchenko-Pastur bulk, and the
    comparison comes back as the shared statistics.TestResult object."""
    from stochpylib.statistics import TestResult
    W = random_matrix.WishartMatrix(p=150, n=600)
    res = W.limit_law().compare(W.normalized_eigenvalues(random_state=21))
    assert isinstance(res, TestResult) and not res.reject(0.01)
    assert res.extras["n"] == 150


def test_random_matrix_wigner_universality_with_library_entry_distribution():
    """E2E: random_matrix <- distributions. A Wigner matrix whose entries are drawn from
    the library Exponential distribution still has a semicircular bulk, and the limit
    law behaves as a full library distribution (ks_test contract)."""
    from stochpylib.distributions import Exponential
    W = random_matrix.WignerMatrix(600, entries=Exponential(2.0))
    e = W.normalized_eigenvalues(random_state=22)
    d, p = random_matrix.WignerSemicircle(2.0).ks_test(e)
    assert d < 0.04 and p > 0.01


def test_mcmc_samples_a_library_distribution_and_diagnostics_return_test_result():
    """E2E: advanced_mcmc -> distributions/statistics. A slice sampler driven by a
    library Gamma log-density reproduces its mean, and geweke_test returns a shared
    statistics.TestResult."""
    from stochpylib.advanced_mcmc import LogDensity, SliceSampling, geweke_test
    from stochpylib.distributions import Gamma
    from stochpylib.statistics import TestResult

    g = Gamma(3.0, 2.0)
    target = LogDensity.from_distribution(g)
    s = SliceSampling(target, n_samples=3000, n_warmup=500)
    s.sample(np.array([g.mean()]), random_state=5)
    x = s.get_samples()[:, 0]
    se = g.std() / np.sqrt(advanced_mcmc.ESS(x[None, :, None], method="mean"))
    assert abs(x.mean() - g.mean()) < 5 * se
    assert isinstance(geweke_test(x), TestResult)


def test_numerical_methods_pde_and_quadrature_agree_with_black_scholes():
    """E2E: numerical_methods -> financial_stochastics. A Crank-Nicolson finite-
    difference solve of the Black-Scholes PDE and a Gauss-Hermite risk-neutral
    expectation of the discounted payoff both match the closed-form price."""
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
    bs = financial_stochastics.BlackScholes(S=S, K=K, T=T, r=r, sigma=sigma)
    fd = numerical_methods.FiniteDifference()
    pde_price = fd.black_scholes(K, T, r, sigma, kind="call").price(S)
    assert abs(pde_price - bs.call_price()) < 1e-2

    gh = numerical_methods.GaussHermite(300, kind="probabilists")

    def discounted_payoff(z):
        ST = S * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * z)
        return np.maximum(ST - K, 0.0) * np.exp(-r * T)

    gh_price = gh.expectation(discounted_payoff, vectorized=True).value
    assert abs(gh_price - bs.call_price()) < 1e-2


def test_robust_statistics_agrees_with_statistics_copulas_and_distributions():
    """E2E: robust_statistics -> statistics/copulas/distributions. Huber regression on
    clean library-Normal errors agrees with statistics.linear_regression; MM regression
    stays close to the truth under y-outliers where OLS does not; robust_statistics'
    Kendall correlation matches copulas.kendall_tau exactly; MCD recovers a library
    MultivariateNormal's covariance; and RobustBootstrap returns the shared
    statistics.EstimateResult."""
    rng = np.random.default_rng(300)
    x = rng.standard_normal(200)
    err = np.asarray(distributions.Normal(0, 0.3).rvs(200, random_state=1), dtype=float)
    y = 1.0 + 2.0 * x + err
    hr = robust_statistics.HuberRegression().fit(x, y)
    ols = statistics.linear_regression(x, y)
    assert np.max(np.abs(hr.coef_ - ols.coef_)) < 3 * np.max(ols.std_errors_)

    y_out = y.copy()
    y_out[:60] += 15.0
    mm = robust_statistics.MMRegression(random_state=0).fit(x, y_out)
    ols_out = statistics.linear_regression(x, y_out)
    assert abs(mm.coef_[1] - 2.0) < 0.2
    assert abs(ols_out.coef_[1] - 2.0) > 0.3

    U = rng.uniform(size=(400, 2))
    rc = robust_statistics.RobustCorrelation(method="kendall").fit(U)
    assert rc.correlation_[0, 1] == pytest.approx(float(copulas.kendall_tau(U)), abs=1e-12)

    mu = np.array([1.0, -2.0])
    Sigma = np.array([[2.0, 0.6], [0.6, 1.0]])
    mvn = distributions.MultivariateNormal(mu, Sigma)
    X = np.asarray(mvn.rvs(1000, random_state=2), dtype=float)
    mcd = robust_statistics.MCD(random_state=0).fit(X)
    assert np.linalg.norm(mcd.covariance_ - Sigma) / np.linalg.norm(Sigma) < 0.15

    boot = robust_statistics.RobustBootstrap("median", n_boot=500, random_state=0).fit(x)
    from stochpylib.statistics import EstimateResult
    assert isinstance(boot.to_result(), EstimateResult)


def test_bayesian_conjugate_agrees_with_statistics_estimator_and_mcmc():
    """E2E: bayesian -> statistics/advanced_mcmc. The conjugate beta-bernoulli posterior
    exactly matches statistics.bayesian_estimator's own conjugate path, and an MCMC
    posterior (delegated to advanced_mcmc) recovers the same mean within its MCSE."""
    rng = np.random.default_rng(200)
    x = rng.binomial(1, 0.4, 300)
    post = bayesian.posterior(bayesian.prior(distributions.Beta(1, 1)),
                               bayesian.likelihood("bernoulli", data=x), method="conjugate")
    est = statistics.bayesian_estimator("bernoulli", x, prior=(1.0, 1.0))
    assert post.dist.a == pytest.approx(est.extras["posterior"].a)
    assert post.dist.b == pytest.approx(est.extras["posterior"].b)

    pm = bayesian.posterior(bayesian.prior(distributions.Beta(1, 1)),
                             bayesian.likelihood("bernoulli", data=x), method="mcmc",
                             sampler="slice", n_samples=2000, n_warmup=500,
                             theta0=np.array([0.4]), random_state=1)
    from stochpylib.advanced_mcmc import ESS, MCMCSampler
    assert isinstance(pm.extras["sampler"], MCMCSampler)
    ess = float(ESS(pm.samples_.T[:, :, None], method="mean"))
    se = pm.samples_.std() / np.sqrt(ess)
    assert abs(pm.samples_.mean() - post.mean()[0]) < 5 * se


def test_nonparametric_agrees_with_statistics_copulas_and_gaussian_processes():
    """E2E: nonparametric -> statistics/copulas/gaussian_processes. KendallTau matches
    copulas.kendall_tau exactly; KruskalWallis returns the shared statistics.TestResult;
    GPR_Nonparametric (optimize=False) reproduces gaussian_processes.GPRegression exactly
    on the same kernel; KernelDensityEstimate's ks_test recovers a library Normal sample."""
    rng = np.random.default_rng(400)
    x = rng.standard_normal(150)
    y = x + rng.normal(0, 0.5, 150)
    kt = nonparametric.KendallTau().fit(x, y)
    assert kt.estimate_ == pytest.approx(float(copulas.kendall_tau(np.column_stack([x, y]))),
                                          abs=1e-10)

    from stochpylib.statistics import TestResult
    g1, g2, g3 = rng.normal(0, 1, 30), rng.normal(0, 1, 30), rng.normal(2, 1, 30)
    kw = nonparametric.KruskalWallis().fit(g1, g2, g3)
    assert isinstance(kw.to_result(), TestResult)

    from stochpylib.gaussian_processes import GPRegression
    from stochpylib.gaussian_processes.kernels import RBFKernel, WhiteNoiseKernel
    t = np.sort(rng.uniform(0, 10, 60))
    z = np.sin(t) + rng.normal(0, 0.1, 60)
    kernel = RBFKernel(length_scale=float(np.std(t)), variance=float(np.var(z))) + \
        WhiteNoiseKernel(0.1)
    gpr_np = nonparametric.GPR_Nonparametric(kernel=kernel, noise=0.1, optimize=False).fit(t, z)
    gpr_ref = GPRegression(kernel=kernel, noise=0.1).fit(t[:, None], z)
    q = np.array([2.0, 5.0, 8.0])[:, None]
    assert np.allclose(gpr_np.predict(q), gpr_ref.predict(q)[0])

    x_lib = np.asarray(distributions.Normal(3, 1).rvs(500, random_state=1), dtype=float)
    kde = nonparametric.KernelDensityEstimate().fit(x_lib)
    d, p = kde.ks_test(x_lib)
    assert p > 0.01


def test_optimization_agrees_with_statistics_distributions_and_gaussian_processes():
    """E2E: optimization -> statistics/distributions/gaussian_processes/montecarlo. BFGS
    maximizes the logistic likelihood to statistics.logistic_regression's coefficients and
    its inverse-Hessian reproduces that fit's standard errors; NewtonMethod reproduces
    distributions.Gamma.fit; BayesianOptimization drives a gaussian_processes.GPRegression
    surrogate; SAA reports its optimality gap as a montecarlo.MCResult."""
    from scipy import special

    rng = np.random.default_rng(410)
    n, p = 400, 3
    X = rng.normal(size=(n, p))
    Xd = np.column_stack([np.ones(n), X])
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-Xd @ np.array([0.4, -1.0, 0.7, 0.2])))
         ).astype(float)
    nll = lambda b: float(np.sum(np.logaddexp(0.0, Xd @ b) - y * (Xd @ b)))
    nll_grad = lambda b: Xd.T @ (1.0 / (1.0 + np.exp(-Xd @ b)) - y)
    fit = optimization.BFGS().minimize(nll, np.zeros(p + 1), grad=nll_grad)
    ref = statistics.logistic_regression(X, y)
    assert np.max(np.abs(fit.x_ - ref.coef_)) < 1e-5
    se = np.sqrt(np.diag(fit.result_.hess_inv))
    assert np.max(np.abs(se - ref.std_errors_) / ref.std_errors_) < 0.05

    data = np.asarray(distributions.Gamma(3.0, 2.0).rvs(1500, random_state=41), dtype=float)
    gamma_nll = lambda th: float(-np.sum(
        (np.exp(th[0]) - 1) * np.log(data) - data / np.exp(th[1])
        - special.gammaln(np.exp(th[0])) - np.exp(th[0]) * th[1]))
    mle = optimization.NewtonMethod().minimize(gamma_nll, np.log([1.0, 1.0]))
    fitted = distributions.Gamma(1.0, 1.0).fit(data)
    assert float(np.exp(mle.x_[0])) == pytest.approx(fitted.shape, rel=1e-5)
    assert float(np.exp(mle.x_[1])) == pytest.approx(fitted.scale, rel=1e-5)

    bo = optimization.BayesianOptimization(n_init=6, n_iter=8, n_candidates=80,
                                           bounds=[(-2.0, 2.0)] * 2,
                                           random_state=0).minimize(
        lambda z: float(np.sum(z ** 2)), [1.5, 1.5])
    assert bo.result_.extras["X_observed"].shape == (14, 2)
    assert bo.fun_ <= float(np.sum(np.array([1.5, 1.5]) ** 2))

    cost = lambda q, d: float((q[0] - d) ** 2)
    saa = optimization.SAA(n_samples=2000, n_batches=4, batch_size=200,
                           random_state=0).minimize(
        cost, [0.0], sampler=lambda size, r: r.normal(4.0, 1.0, size=size))
    assert isinstance(saa.gap_, montecarlo.MCResult)
    lo, hi = saa.gap_.confidence_interval()
    assert lo <= float(saa.gap_) <= hi
    assert abs(float(saa.x_[0]) - 4.0) < 4 / np.sqrt(2000)


def test_experimental_design_agrees_with_statistics_gaussian_processes_montecarlo_and_optimization():
    """E2E: experimental_design -> statistics/gaussian_processes/montecarlo/optimization.
    ResponseSurface is statistics.linear_regression on the model matrix; KrigingSurrogate
    without a trend is gaussian_processes.GPRegression; LatinHypercubeDesign is
    montecarlo.LatinHypercubeSampling; Sobol indices are montecarlo.MCResults;
    ResponseSurface.optimize runs optimization.DifferentialEvolution to the grid optimum;
    and the DOE ANOVA of a balanced two-way layout is statistics.ANOVA's table."""
    rng = np.random.default_rng(420)
    ccd = experimental_design.CCD(2, center=5).generate()
    X = ccd.points
    y = 5 + X[:, 0] - 2 * X[:, 1] - X[:, 0] ** 2 - 0.5 * X[:, 1] ** 2 + rng.normal(0, 0.1,
                                                                                   len(X))
    rs = experimental_design.ResponseSurface(2).fit(X, y)
    F, _ = ccd.model_matrix("quadratic")
    ref = statistics.linear_regression(F[:, 1:], y)
    assert np.allclose(rs.coef_, ref.coef_, atol=1e-12)
    assert np.allclose(rs.regression_.std_errors_, ref.std_errors_)

    best = rs.optimize(bounds=[(-1, 1), (-1, 1)], maximize=True, random_state=0)
    g1, g2 = np.meshgrid(np.linspace(-1, 1, 401), np.linspace(-1, 1, 401))
    grid = np.column_stack([g1.ravel(), g2.ravel()])
    assert best["value"] == pytest.approx(float(np.max(rs.predict(grid))), abs=1e-4)

    Xk = experimental_design.LatinHypercubeDesign(15, 2, random_state=3).generate().points
    lhs = montecarlo.LatinHypercubeSampling(dim=2, n=15,
                                            random_state=np.random.default_rng(3)).generate()
    assert np.array_equal(Xk, lhs)
    yk = np.sin(4 * Xk[:, 0]) + Xk[:, 1]
    kern = gaussian_processes.MaternKernel(nu=2.5, length_scale=0.4)
    kr = experimental_design.KrigingSurrogate(kernel=kern, trend="none", optimize=False,
                                              normalize=False, noise=1e-6).fit(Xk, yk)
    gp = gaussian_processes.GPRegression(gaussian_processes.MaternKernel(nu=2.5,
                                                                         length_scale=0.4),
                                         noise=1e-6).fit(Xk, yk)
    Xt = rng.random((30, 2))
    assert np.allclose(kr.predict(Xt), gp.predict(Xt, return_std=False), atol=1e-10)

    so = experimental_design.SobolIndex(n_samples=1024, n_bootstrap=20, random_state=0).analyze(
        lambda Z: Z[:, 0] + 2 * Z[:, 1], bounds=[(0, 1), (0, 1)])
    assert all(isinstance(r, montecarlo.MCResult) for r in so.first_order_ + so.total_order_)
    assert np.allclose(so.S1_, [0.2, 0.8], atol=0.03)

    a = np.repeat([0.0, 1.0, 2.0], 8)
    b = np.tile([0.0, 1.0], 12)
    yy = a + 0.5 * b + rng.normal(0, 1, 24)
    mine = {r["source"]: r["ss"] for r in experimental_design.ANOVA_DOE(
        model="interaction").fit(np.column_stack([a, b]), yy).table_.table}
    theirs = {r["source"]: r["ss"] for r in statistics.ANOVA(yy, factors=[a, b]).table}
    assert mine["A"] == pytest.approx(theirs["A"]) and mine["AB"] == pytest.approx(theirs["A:B"])


def test_library_code_never_imports_scipy_stats():
    """AGENTS.md: scipy.stats is the test suite's independent oracle only, never a runtime
    import. Walks every stochpylib/*.py file with ast (not a text grep) so a docstring or
    comment mentioning scipy.stats can't trip a false positive."""
    import ast
    import pathlib

    pkg_dir = pathlib.Path(stochpylib.__file__).parent
    seen = 0
    for path in pkg_dir.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("scipy.stats"), path
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("scipy.stats"), path
        seen += 1
    assert seen >= 150  # 174 at the time of writing; a floor, not a pin


def test_spatial_statistics_agrees_with_gaussian_processes_experimental_design_and_levy():
    """E2E: spatial_statistics -> gaussian_processes/experimental_design/levy_processes/
    statistics/timeseries. Simple kriging with a known mean is exactly the GP posterior;
    ordinary kriging (constant drift, no hyperparameter optimization) is
    experimental_design.KrigingSurrogate; spatial_statistics.GaussianRandomField's
    spectral method delegates to levy_processes.GaussianRandomField; kriging predictions
    and spatial tests reuse timeseries.ForecastResult / statistics.TestResult."""
    rng = np.random.default_rng(77)
    coords = rng.uniform(0, 5, size=(40, 2))
    v = spatial_statistics.Semivariogram(model="exponential", nugget=0.0, sill=1.0, range=1.0)
    values = spatial_statistics.GaussianRandomField(covariance=v).sample(coords, random_state=1)

    sk = spatial_statistics.SimpleKriging(variogram=v, mean=0.0).fit(coords, values)
    gp = gaussian_processes.GPRegression(
        gaussian_processes.MaternKernel(nu=0.5, length_scale=1.0 / 3.0, variance=1.0),
        noise=1e-10).fit(coords, values)
    Xt = rng.uniform(0, 5, size=(15, 2))
    m1, s1 = sk.predict(Xt, return_std=True)
    m2, s2 = gp.predict(Xt, return_std=True)
    assert np.allclose(m1, m2, atol=1e-6) and np.allclose(s1, s2, atol=1e-6)

    ok = spatial_statistics.OrdinaryKriging(variogram=v).fit(coords, values)
    cov_kernel = spatial_statistics.SpatialCovariance(v).to_kernel()
    surrogate = experimental_design.KrigingSurrogate(
        kernel=cov_kernel, trend="constant", normalize=False, optimize=False, noise=1e-10
    ).fit(coords, values)
    assert np.allclose(ok.predict(Xt), surrogate.predict(Xt), atol=1e-4)

    spectrum = lambda k: 1.0 / (1.0 + k ** 2)
    mine = spatial_statistics.GaussianRandomField(method="spectral", spectrum=spectrum)
    theirs = levy_processes.GaussianRandomField(spectrum=spectrum, shape=(32,), length=1.0)
    assert np.allclose(mine.sample_grid((32,), spacing=1.0, random_state=5),
                       theirs.sample(random_state=5))

    r = ok.predict_result(Xt)
    assert isinstance(r, timeseries.ForecastResult)

    W = spatial_statistics.SpatialWeights.knn(coords, k=6)
    mi = spatial_statistics.MoransI(values, W)
    assert isinstance(mi, statistics.TestResult)


def test_library_code_never_imports_matplotlib_outside_viz_backend():
    """viz is SVG-native by default; matplotlib is an optional, lazily-imported backend
    confined to stochpylib/viz/_mpl.py, and only inside function bodies there (never at
    module import time, so `import stochpylib.viz` never requires matplotlib)."""
    import ast
    import pathlib

    pkg_dir = pathlib.Path(stochpylib.__file__).parent

    def _is_mpl_import(node):
        if isinstance(node, ast.ImportFrom) and node.module:
            return node.module.startswith("matplotlib")
        if isinstance(node, ast.Import):
            return any(alias.name.startswith("matplotlib") for alias in node.names)
        return False

    found_any = False
    for path in pkg_dir.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        module_level_nodes = set(tree.body)
        for node in ast.walk(tree):
            if not _is_mpl_import(node):
                continue
            assert path.name == "_mpl.py", f"matplotlib imported outside _mpl.py: {path}"
            assert node not in module_level_nodes, \
                "matplotlib must be imported inside a function, not at module level"
            found_any = True
    assert found_any, "expected at least one lazy matplotlib import in viz/_mpl.py"


def test_viz_renders_real_models_from_five_modules():
    """E2E: viz -> distributions/timeseries/survival/spatial_statistics/advanced_mcmc.
    Every plot function computes its numbers by calling straight into the owning
    module, never re-deriving them -- spot-check one plot per module here."""
    import xml.etree.ElementTree as ET

    from stochpylib import viz

    rng = np.random.default_rng(9)

    g = distributions.Gamma(shape=3.0, scale=2.0)
    data = g.rvs(300, random_state=0)
    fig = viz.plot_qqplot(data, dist=g)
    assert fig.data["r"] > 0.9
    ET.fromstring(fig.to_svg())

    x = np.zeros(200)
    for i in range(1, 200):
        x[i] = 0.6 * x[i - 1] + rng.standard_normal()
    fig = viz.plot_acf(x, nlags=5)
    assert abs(fig.data["acf"][1] - 0.6) < 0.2

    durations = rng.exponential(10, 40)
    events = np.ones(40)
    from stochpylib.survival import KaplanMeier

    km = KaplanMeier().fit(durations, events)
    fig = viz.plot_survival_km(km)
    assert np.all(np.diff(fig.data["KM"]["survival"]) <= 1e-12)

    coords = rng.uniform(0, 10, size=(60, 2))
    values = rng.standard_normal(60)
    fig = viz.plot_variogram(None, coords=coords, values=values, bins=6)
    ev = spatial_statistics.ExperimentalVariogram(bins=6).fit(coords, values)
    assert np.allclose(fig.data["gamma"], ev.gamma_)

    def logp(theta):
        return -0.5 * np.sum(theta ** 2)

    sampler = advanced_mcmc.HamiltonianMonteCarlo(logp, n_samples=100, n_warmup=50,
                                                  n_chains=2, step_size=0.5, n_leapfrog=8)
    sampler.sample(np.zeros(2), random_state=1)
    fig = viz.trace_plot(sampler)
    assert np.allclose(fig.data["rhat"], advanced_mcmc.Rhat(sampler.get_chains()))


_OPTIONAL_BACKEND_MODULES = ("pandas", "torch", "jax", "jaxlib", "numba", "cupy")


def test_library_code_never_imports_optional_backends_outside_utils_backends():
    """pandas/torch/jax/jaxlib/numba/cupy are optional, lazily-imported backends
    confined to stochpylib/utils/_backends.py, and only inside function bodies there
    -- mirroring viz/_mpl.py's matplotlib discipline (AGENTS.md)."""
    import ast
    import pathlib

    pkg_dir = pathlib.Path(stochpylib.__file__).parent

    def _is_backend_import(node):
        if isinstance(node, ast.ImportFrom) and node.module:
            return node.module.split(".")[0] in _OPTIONAL_BACKEND_MODULES
        if isinstance(node, ast.Import):
            return any(alias.name.split(".")[0] in _OPTIONAL_BACKEND_MODULES
                      for alias in node.names)
        return False

    found_any = False
    for path in pkg_dir.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        parents = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent
        for node in ast.walk(tree):
            if not _is_backend_import(node):
                continue
            rel = path.relative_to(pkg_dir).as_posix()
            assert rel == "utils/_backends.py", f"optional backend imported outside utils/_backends.py: {path}"
            # Walk up to the nearest enclosing scope; it must be a function, not module level.
            n = node
            while n in parents:
                n = parents[n]
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    break
            else:
                raise AssertionError(
                    "optional backend import must be inside a function body, not at "
                    f"module level: {path}")
            found_any = True
    assert found_any, "expected at least one lazy optional-backend import in utils/_backends.py"


def test_importing_stochpylib_never_loads_optional_backends():
    """`import stochpylib` (any module) must not pull pandas/torch/jax/numba/cupy into
    sys.modules -- a subprocess check so this test's own imports can't contaminate it."""
    import subprocess
    import sys

    code = (
        "import sys, stochpylib, stochpylib.utils\n"
        "loaded = [m for m in ('pandas','torch','jax','jaxlib','numba','cupy') "
        "if m in sys.modules]\n"
        "print(','.join(loaded))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    loaded = [m for m in out.stdout.strip().split(",") if m]
    assert loaded == [], f"optional backends loaded just by importing stochpylib: {loaded}"


_RNG_EXEMPT_FILES = {"_rng.py", "selftest.py", "cli_demo.py", "random.py"}


def test_rng_goes_through_the_shared_helper():
    """Every module resolves ``random_state=`` through the shared
    ``stochpylib._rng.as_generator`` rather than calling
    ``np.random.default_rng``/``np.random.seed``/``RandomState(`` directly -- the one
    canonical seed-resolution path (AGENTS.md's seeding convention). A literal-constant
    seed (a deterministic internal table/multi-start, never a user's ``random_state``)
    is allowed anywhere; a call with a variable argument or no argument at all is not,
    outside the exempt files (the helper itself, the CLI demo/self-check suites, and
    ``utils/random.py``'s own ``numpy_global=`` implementation)."""
    import ast
    import pathlib

    pkg_dir = pathlib.Path(stochpylib.__file__).parent

    def _attr_chain_name(node):
        """'np.random.default_rng' style dotted name for an Attribute/Call func."""
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name):
            parts.append(node.id)
        return ".".join(reversed(parts))

    violations = []
    for path in pkg_dir.rglob("*.py"):
        if path.name in _RNG_EXEMPT_FILES:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            name = _attr_chain_name(node.func)
            # Only numpy's own RNG is in scope; e.g. cupy.random.default_rng is an intentional
            # native-device RNG (GPUBackend native_rng=True), not a missed random_state= spot.
            if name not in ("np.random.RandomState", "numpy.random.RandomState",
                           "np.random.seed", "numpy.random.seed",
                           "np.random.default_rng", "numpy.random.default_rng"):
                continue
            if name.endswith("RandomState"):
                violations.append(f"{path}: RandomState(...) construction")
            elif name.endswith("seed"):
                violations.append(f"{path}: np.random.seed(...) global-state call")
            else:
                args = node.args
                if len(args) == 0:
                    violations.append(f"{path}: default_rng() with no argument")
                elif not isinstance(args[0], ast.Constant):
                    violations.append(f"{path}: default_rng(<non-constant>) -- "
                                      "route through the shared _rng helper instead")
    assert not violations, "\n".join(violations)


def test_utils_integrates_with_distributions_montecarlo_and_timeseries():
    """E2E: utils -> distributions/statistics/nonparametric/robust_statistics/
    montecarlo/timeseries. fit()/goodness_of_fit()/ecdf()/outlier_detection() reuse the
    owning module's own objects; set_seed() makes an unseeded pipeline reproducible;
    to_json()/from_json() round-trips a fitted ARIMA; a ParallelSimulation-pooled
    estimate is a montecarlo.MCResult."""
    from stochpylib import utils

    rng = np.random.default_rng(500)
    data = rng.gamma(3.0, 2.0, 2000)
    fitted = utils.fit(data)
    assert fitted.best_name_ == "Gamma"

    gof = utils.goodness_of_fit(data, "Gamma")
    assert all(isinstance(v, statistics.TestResult) for v in gof.values())

    e = utils.ecdf(data)
    from stochpylib.nonparametric import EmpiricalCDF
    assert isinstance(e, EmpiricalCDF)

    contaminated = np.concatenate([rng.standard_normal(200), [40.0, -40.0]])
    out = utils.outlier_detection(contaminated, method="mad")
    assert out.mask[-1] and out.mask[-2]

    X = rng.multivariate_normal([0, 0], [[1, 0.3], [0.3, 1]], 100)
    X[0] += 15
    from stochpylib.robust_statistics import MCD
    mine = utils.outlier_detection(X, method="mcd", random_state=1)
    theirs = MCD(random_state=1).fit(X)
    assert np.array_equal(mine.mask, theirs.outliers())

    utils.set_seed(2026)
    a = distributions.Normal(0, 1).rvs(5, random_state=None)
    utils.set_seed(2026)
    b = distributions.Normal(0, 1).rvs(5, random_state=None)
    assert np.array_equal(a, b)
    utils.set_seed(None)

    y = rng.standard_normal(150).cumsum()
    model = timeseries.ARIMA(1, 0, 0).fit(y)
    text = utils.to_json(model)
    restored = utils.from_json(text)
    fc1 = model.forecast(horizon=10)
    fc2 = restored.forecast(horizon=10)
    assert np.allclose(fc1.mean, fc2.mean)

    def sim(n, r):
        x = r.standard_normal(n)
        return montecarlo.MCResult(float(x.mean()), float(x.std(ddof=1) / np.sqrt(n)), n, "e2e")

    pooled = utils.ParallelSimulation(n_jobs=2, chunk_size=1000).estimate(sim, 4000, random_state=3)
    assert isinstance(pooled, montecarlo.MCResult)


def test_no_banner_or_label_comments_in_library():
    """AGENTS.md section 3: no ``# ---- foo ----`` / ``# ==== foo`` section banners anywhere in the package."""
    import pathlib
    import re

    banner = re.compile(r"^\s*#\s*(-{3,}|={3,}|\*{3,}|#{3,})|#.*\s(-{4,}|={4,})\s*$")
    pkg_dir = pathlib.Path(stochpylib.__file__).parent
    offenders = []
    for path in pkg_dir.rglob("*.py"):
        for no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if banner.search(line):
                offenders.append(f"{path.relative_to(pkg_dir)}:{no}: {line.strip()}")
    assert not offenders, "\n".join(offenders)


def _imports_of(path, top_level_only=False):
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out = []
    for node in (tree.body if top_level_only else ast.walk(tree)):
        if isinstance(node, ast.ImportFrom) and node.module:
            out.append((node.module, [a.name for a in node.names]))
        elif isinstance(node, ast.Import):
            out.extend((a.name, []) for a in node.names)
    return out


def test_autodiff_engine_imports_only_numpy_and_scipy_special():
    import pathlib

    path = pathlib.Path(stochpylib.__file__).parent / "_autodiff.py"
    for module, names in _imports_of(path):
        root = module.split(".")[0]
        if root == "scipy":
            assert module == "scipy.special" or (module == "scipy" and names == ["special"]), module
        else:
            assert root in ("numpy", "functools", "itertools", "math", "numbers", "operator",
                            "typing", "warnings"), module


def test_private_infrastructure_never_imports_public_modules():
    """The shared infrastructure (_rng, _parallel, _autodiff, _neighbors, _config, _kernels, _lazy) sits below every public module: no
    module-level import of one (``_parallel`` imports ``montecarlo`` lazily, inside a function, on purpose)."""
    import pathlib

    pkg_dir = pathlib.Path(stochpylib.__file__).parent
    for name in ("_rng.py", "_parallel.py", "_autodiff.py", "_neighbors.py", "_config.py", "_kernels.py",
                 "_lazy.py"):
        for module, names in _imports_of(pkg_dir / name, top_level_only=True):
            if module.split(".")[0] != "stochpylib":
                continue
            parts = module.split(".")
            sub = parts[1] if len(parts) > 1 else None
            if sub is None:
                assert all(n.startswith("_") for n in names), (name, module, names)
            else:
                assert sub.startswith("_"), f"{name} imports public module {module}"


def test_library_code_never_imports_scipy_spatial():
    import ast
    import pathlib

    pkg_dir = pathlib.Path(stochpylib.__file__).parent
    for path in pkg_dir.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("scipy.spatial"), path
                assert not (node.module == "scipy" and any(a.name == "spatial" for a in node.names)), path
            if isinstance(node, ast.Import):
                assert not any(a.name.startswith("scipy.spatial") for a in node.names), path


def test_autodiff_gradients_flow_through_mcmc_optimization_and_bayesian():
    """One target, three consumers: the sampler's LogDensity, the optimizer's Objective and the Bayesian Laplace
    posterior all differentiate it natively (``gradient_method == "autodiff"``) and agree with closed forms."""
    from stochpylib.advanced_mcmc import LogDensity, NoUTurnSampler
    from stochpylib.bayesian import likelihood, posterior
    from stochpylib.distributions import Normal
    from stochpylib.optimization import BFGS
    from stochpylib.utils import grad

    rng = np.random.default_rng(0)
    A = rng.standard_normal((4, 4))
    P = A @ A.T + 4 * np.eye(4)
    mu = np.array([1.0, -1.0, 0.5, 2.0])
    logp = lambda x: -0.5 * (x - mu) @ P @ (x - mu)
    x0 = np.zeros(4)

    ld = LogDensity(logp)
    assert np.allclose(ld.grad(x0), -P @ (x0 - mu), atol=1e-9) and ld.gradient_method_ == "autodiff"
    assert np.allclose(grad(logp, x0), -P @ (x0 - mu), atol=1e-9)

    opt = BFGS()
    opt.minimize(lambda x: -logp(x), x0=x0)
    res = opt.to_result()
    assert np.allclose(res.x, mu, atol=1e-6) and res.extras["gradient_method"] == "autodiff"

    nuts = NoUTurnSampler(logp, n_samples=500, n_warmup=300, n_chains=2)
    nuts.sample(x0, random_state=1)
    draws = np.asarray(nuts.chains_).reshape(-1, 4)
    cov = np.linalg.inv(P)
    assert np.all(np.abs(draws.mean(0) - mu) < 5 * np.sqrt(np.diag(cov) / 200))

    y = rng.normal(1.0, 1.0, 50)
    post = posterior(Normal(0, 10), likelihood("normal", y, sigma=1.0), method="laplace")
    assert float(np.asarray(post.mean_).ravel()[0]) == pytest.approx(
        50 * y.mean() / (50 + 1 / 100), rel=1e-5)


def test_import_is_lazy_and_light():
    """`import stochpylib` loads no subpackage and no scipy; a module loads on first attribute use."""
    import subprocess
    import sys

    code = (
        "import sys, time\n"
        "t = time.perf_counter()\n"
        "import stochpylib\n"
        "subs = sorted(m for m in sys.modules if m.startswith('stochpylib.') and m.count('.') == 1)\n"
        "print(repr(subs), 'scipy' in sys.modules, 'stochpylib.distributions' in sys.modules)\n"
        "stochpylib.distributions.Normal\n"
        "print('stochpylib.distributions' in sys.modules, 'distributions' in dir(stochpylib), "
        "'options' in dir(stochpylib), callable(stochpylib.options))\n"
        "ns = {}\n"
        "exec('from stochpylib import *', ns)\n"
        "print(sorted(set(stochpylib.__all__) - set(ns)))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    first, second, third = out.stdout.strip().splitlines()
    subs, scipy_loaded, dist_loaded = first.rsplit(" ", 2)
    allowed = {"_config", "_lazy", "_rng", "_parallel"}
    loaded = {s.split(".")[1] for s in eval(subs)}
    assert loaded <= allowed, f"subpackages imported eagerly: {loaded - allowed}"
    assert scipy_loaded == "False" and dist_loaded == "False"
    assert second == "True True True True" and third == "[]"


def test_cheap_cli_commands_import_no_subpackage():
    import subprocess
    import sys

    code = (
        "import sys\n"
        "import stochpylib.cli as c\n"
        "c.main(['cite'])\n"
        "print(sorted(m for m in sys.modules if m.startswith('stochpylib.') and m.count('.') == 1 "
        "and not m.split('.')[1].startswith('_') and not m.split('.')[1].startswith('cli')))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "[]", out.stdout


def test_lazy_scipy_modules_import_on_first_use():
    import subprocess
    import sys

    code = (
        "import sys\n"
        "from stochpylib._lazy import optimize\n"
        "before = 'scipy.optimize' in sys.modules\n"
        "optimize.brentq(lambda x: x - 1.0, 0.0, 2.0)\n"
        "print(before, 'scipy.optimize' in sys.modules)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False True"

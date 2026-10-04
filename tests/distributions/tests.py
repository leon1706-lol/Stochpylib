"""Tests for stochpylib.distributions.

Structure:
- export surface == spec (47 classes + 2 base classes)
- interface-contract matrix: every univariate class exposes the full method set
- scipy.stats cross-checks for every class with a closed-form reference mapping
- discrete ppf semantics, mass checks, fit() round-trips, ks_test sanity
- StableDistribution special-case delegation + CML sampler vs closed-form cf
- multivariate conventions (NotImplementedError set, shapes, MC cdf)
- CLI: spl --version / spl --test plumbing

Deterministic: all randomness via fixed seeds.
"""

import doctest
import io
import contextlib

import numpy as np
import pytest
from scipy import stats as st

import stochpylib
from stochpylib import cli as cli_mod
from stochpylib import selftest as selftest_mod
from stochpylib import distributions as D

SPEC_CLASSES = [
    "Bernoulli", "Binomial", "Poisson", "Geometric", "NegBinomial", "Hypergeometric",
    "DiscreteUniform", "Multinomial", "ZipfDistribution", "BetaBinomial",
    "ConwayMaxwellPoisson",
    "Normal", "Exponential", "Uniform", "Beta", "Gamma", "Chi2", "Student_t", "F",
    "Cauchy", "Laplace", "Weibull", "Pareto", "LogNormal", "Gumbel", "Frechet", "GEV",
    "GPareto", "InvGamma", "InvGaussian", "Rayleigh", "Maxwell", "Nakagami", "Rice",
    "VonMises", "Kumaraswamy",
    "MultivariateNormal", "Dirichlet", "Wishart", "InverseWishart", "MultivariateT",
    "MultivariatePareto",
    "AlphaStable", "LevyDistribution", "StableDistribution", "SubGaussian",
    "SubExponential",
]


def test_module_exports_match_spec():
    for name in SPEC_CLASSES:
        assert hasattr(D, name), f"missing export: {name}"
    assert set(D.__all__) >= set(SPEC_CLASSES)
    assert stochpylib.distributions is D


# name -> (factory, is_discrete, moments_finite)
UNIVARIATE = {
    "Bernoulli": (lambda: D.Bernoulli(0.3), True, True),
    "Binomial": (lambda: D.Binomial(10, 0.4), True, True),
    "Poisson": (lambda: D.Poisson(3.0), True, True),
    "Geometric": (lambda: D.Geometric(0.3), True, True),
    "NegBinomial": (lambda: D.NegBinomial(3.0, 0.4), True, True),
    "Hypergeometric": (lambda: D.Hypergeometric(50, 20, 10), True, True),
    "DiscreteUniform": (lambda: D.DiscreteUniform(0, 9), True, True),
    "ZipfDistribution": (lambda: D.ZipfDistribution(4.0), True, False),
    "BetaBinomial": (lambda: D.BetaBinomial(10, 2.0, 3.0), True, True),
    "ConwayMaxwellPoisson": (lambda: D.ConwayMaxwellPoisson(3.0, 1.2), True, True),
    "Normal": (lambda: D.Normal(0.5, 1.5), False, True),
    "Exponential": (lambda: D.Exponential(1.5), False, True),
    "Uniform": (lambda: D.Uniform(-1.0, 2.0), False, True),
    "Beta": (lambda: D.Beta(2.0, 3.0), False, True),
    "Gamma": (lambda: D.Gamma(2.0, 1.5), False, True),
    "Chi2": (lambda: D.Chi2(4), False, True),
    "Student_t": (lambda: D.Student_t(6), False, True),
    "F": (lambda: D.F(6, 12), False, True),
    "Cauchy": (lambda: D.Cauchy(0.5, 1.2), False, False),
    "Laplace": (lambda: D.Laplace(0.0, 1.0), False, True),
    "Weibull": (lambda: D.Weibull(2.0, 1.5), False, True),
    "Pareto": (lambda: D.Pareto(5.0, 1.0), False, True),
    "LogNormal": (lambda: D.LogNormal(0.2, 0.5), False, True),
    "Gumbel": (lambda: D.Gumbel(0.5, 2.0), False, True),
    "Frechet": (lambda: D.Frechet(4.0, 1.0), False, True),
    "GEV": (lambda: D.GEV(0.0, 1.0, -0.1), False, True),
    "GPareto": (lambda: D.GPareto(0.0, 1.0, 0.2), False, True),
    "InvGamma": (lambda: D.InvGamma(5.0, 3.0), False, True),
    "InvGaussian": (lambda: D.InvGaussian(1.5, 2.0), False, True),
    "Rayleigh": (lambda: D.Rayleigh(1.5), False, True),
    "Maxwell": (lambda: D.Maxwell(2.0), False, True),
    "Nakagami": (lambda: D.Nakagami(2.0, 1.0), False, True),
    "Rice": (lambda: D.Rice(1.0, 1.0), False, True),
    "VonMises": (lambda: D.VonMises(0.3, 2.0), False, True),
    "Kumaraswamy": (lambda: D.Kumaraswamy(2.0, 3.0), False, True),
    "LevyDistribution": (lambda: D.LevyDistribution(0.5, 1.0), False, False),
    "SubGaussian": (lambda: D.SubGaussian(0.2, 1.0, 3.0), False, True),
    "SubExponential": (lambda: D.SubExponential(0.9, 1.5), False, True),
}

INTERFACE_METHODS = [
    "pdf", "pmf", "cdf", "ppf", "rvs", "mean", "var", "std",
    "skewness", "kurtosis", "entropy", "mgf", "cf", "ks_test",
]


@pytest.mark.parametrize("name", sorted(UNIVARIATE))
def test_interface_contract(name):
    make, discrete, moments = UNIVARIATE[name]
    d = make()
    for m in INTERFACE_METHODS:
        assert callable(getattr(d, m)), f"{name}.{m} missing"
    lo, hi = d.support()
    assert lo < hi
    x = float(d.ppf(0.4))
    p = float(np.atleast_1d(np.asarray(d.pdf(x), dtype=float))[0])
    assert np.isfinite(p) and p >= 0.0
    c = float(d.cdf(x))
    assert 0.0 <= c <= 1.0
    if not discrete:
        assert abs(float(d.cdf(float(d.ppf(0.37)))) - 0.37) < 1e-4
    else:
        k = float(d.ppf(0.37))
        assert float(d.cdf(k)) >= 0.37
        below = float(d.cdf(k - 1)) if k > lo else 0.0
        assert below < 0.37
    smp = np.asarray(d.rvs(100, random_state=123), dtype=float)
    assert smp.shape == (100,)
    assert np.all(np.isfinite(smp) | (smp == np.inf))
    m_, v_ = d.mean(), d.var()
    std = d.std()
    if np.isfinite(v_):
        assert abs(std - np.sqrt(v_)) < 1e-10 * (1 + std)
    if moments:
        assert np.isfinite(m_) and v_ > 0
        assert abs(float(d.skewness())) < 50.0
        assert float(d.kurtosis()) > -7.0
        ent = float(d.entropy())
        assert np.isnan(ent) or ent < 100.0
    mg = float(d.mgf(0.05))
    assert np.isnan(mg) or mg >= 1.0 or mg == float("inf") or mg != mg
    cfv = complex(d.cf(0.5))
    assert abs(cfv) <= 1.0 + 1e-9
    data = np.asarray(d.rvs(200, random_state=7), dtype=float)
    stat, pval = d.ks_test(data)
    assert 0.0 <= pval <= 1.0


def test_multivariate_exports_and_conventions():
    I2 = [[1.0, 0.0], [0.0, 1.0]]
    mv = {
        "MultivariateNormal": lambda: D.MultivariateNormal([0, 0], I2),
        "Dirichlet": lambda: D.Dirichlet([1.0, 2.0, 3.0]),
        "Wishart": lambda: D.Wishart(5, I2),
        "InverseWishart": lambda: D.InverseWishart(6, [[2.0, 0.5], [0.5, 1.0]]),
        "MultivariateT": lambda: D.MultivariateT(5, [0, 0], I2),
        "MultivariatePareto": lambda: D.MultivariatePareto(4, [0, 0], [1, 1]),
        "Multinomial": lambda: D.Multinomial(20, [0.2, 0.3, 0.5]),
    }
    matrix_variates = {"Wishart", "InverseWishart"}
    for name, make in mv.items():
        d = make()
        x = np.atleast_1d(d.mean()) * 1.0 + (np.zeros_like(np.atleast_1d(d.mean())))
        pdf_val = d.pdf(x if x.ndim > 0 else x.reshape(1))
        assert np.isfinite(pdf_val) and pdf_val >= 0, name
        cov = np.asarray(d.var())
        k = len(np.atleast_1d(d.mean()))
        assert cov.shape == (k, k), name
        smp = np.asarray(d.rvs(30, random_state=5))
        assert smp.shape[0] == 30, name
        with pytest.raises(NotImplementedError):
            d.ppf(0.5)
        assert np.isfinite(d.entropy()) if name in ("Wishart", "InverseWishart") else True
        if name in matrix_variates:
            with pytest.raises(NotImplementedError):
                d.skewness()
            with pytest.raises(NotImplementedError):
                d.ks_test(np.zeros((3, k)))
        else:
            assert np.asarray(d.skewness()).shape == (k,), name
            assert np.asarray(d.kurtosis()).shape == (k,), name
    with pytest.raises(ValueError):
        D.InverseWishart(6, I2).mgf(np.eye(2))
    with pytest.raises(NotImplementedError):
        D.InverseWishart(6, I2).cf(np.eye(2))
    with pytest.raises(NotImplementedError):
        D.Multinomial(5, [0.5, 0.5]).ks_test(np.zeros((3, 2)))


def _mc_transform(d, t, n=200_000, seed=1, matrix=False):
    x = d.rvs(n, random_state=seed)
    z = np.einsum("ij,nji->n", t, x) if matrix else x @ t
    e, c = np.exp(z), np.exp(1j * z)
    return (e.mean(), e.std() / np.sqrt(n)), (c.mean(), max(c.real.std(), c.imag.std()) / np.sqrt(n))


@pytest.mark.parametrize("make,t", [
    (lambda: D.MultivariateNormal([0.5, -1.0], [[1.0, 0.3], [0.3, 0.5]]), [0.4, -0.3]),
    (lambda: D.Dirichlet([1.5, 2.0, 3.0]), [0.7, -1.2, 0.5]),
    (lambda: D.Multinomial(12, [0.2, 0.3, 0.5]), [0.3, -0.4, 0.2]),
    (lambda: D.MultivariatePareto(4.0, [0.0, 1.0], [1.0, 2.0]), [-0.4, -0.2]),
])
def test_multivariate_mgf_and_cf_match_monte_carlo_within_four_standard_errors(make, t):
    d, t = make(), np.array(t)
    (m, se_m), (c, se_c) = _mc_transform(d, t)
    assert abs(d.mgf(t) - m) < 4 * se_m
    assert abs(d.cf(t).real - c.real) < 4 * se_c and abs(d.cf(t).imag - c.imag) < 4 * se_c
    stacked = d.mgf(np.stack([t, 0.5 * t]))
    assert stacked.shape == (2,) and stacked[0] == pytest.approx(d.mgf(t))
    assert d.mgf(np.zeros_like(t)) == pytest.approx(1.0)
    assert d.cf(np.zeros_like(t)) == pytest.approx(1.0)


def test_multivariate_t_cf_matches_monte_carlo_and_mgf_follows_the_student_t_convention():
    d = D.MultivariateT(5.0, [0.2, -0.1], [[1.0, 0.2], [0.2, 0.6]])
    t = np.array([0.5, -0.8])
    _, (c, se_c) = _mc_transform(d, t)
    assert abs(d.cf(t) - c) < 4 * se_c * np.sqrt(2)
    assert d.cf(np.zeros(2)) == pytest.approx(1.0)
    assert d.mgf(np.zeros(2)) == 1.0 and d.mgf(t) == np.inf
    assert D.Student_t(5.0).mgf(0.5) == np.inf


def test_dirichlet_mgf_with_two_components_equals_the_beta_mgf_exactly():
    b = D.Beta(1.5, 2.0)
    d2 = D.Dirichlet([1.5, 2.0])
    for t1 in (-2.0, 0.0, 1.3, 3.0):
        assert d2.mgf(np.array([t1, 0.0])) == pytest.approx(b.mgf(t1), rel=1e-9)
    c = D.Dirichlet([1.5, 2.0]).cf(np.array([0.9, 0.0]))
    assert c == pytest.approx(b.cf(0.9), abs=1e-8)


@pytest.mark.slow


def test_wishart_mgf_cf_and_entropies_match_closed_forms_and_scipy():
    from scipy import stats
    S = np.array([[1.0, 0.3], [0.3, 0.8]])
    W = D.Wishart(6, S)
    T = np.array([[0.1, 0.05], [0.05, -0.1]])
    (m, se_m), (c, se_c) = _mc_transform(W, T, matrix=True)
    assert abs(W.mgf(T) - m) < 4 * se_m
    assert abs(W.cf(T) - c) < 4 * se_c * np.sqrt(2)
    assert W.mgf(np.eye(2)) == np.inf
    assert W.mgf(np.stack([T, 0.5 * T])).shape == (2,)
    assert W.entropy() == pytest.approx(stats.wishart(6, S).entropy(), rel=1e-10)
    # scipy's invwishart.entropy() disagrees with -E log f; the oracle here is Monte Carlo on scipy's
    # (correct) logpdf
    Psi = np.array([[2.0, 0.5], [0.5, 1.0]])
    ref = stats.invwishart(7, Psi)
    draws = ref.rvs(200_000, random_state=3)
    nll = -ref.logpdf(np.transpose(draws, (1, 2, 0)))
    assert abs(D.InverseWishart(7, Psi).entropy() - nll.mean()) < 4 * nll.std() / np.sqrt(len(nll))


def test_multivariate_marginal_skewness_and_kurtosis_match_scipy_marginals():
    from scipy import stats
    dr = D.Dirichlet([1.5, 2.0, 3.0])
    a0 = 6.5
    ref = [stats.beta(a, a0 - a) for a in (1.5, 2.0, 3.0)]
    np.testing.assert_allclose(dr.skewness(), [r.stats("s") for r in ref], rtol=1e-6)
    np.testing.assert_allclose(dr.kurtosis(), [r.stats("k") for r in ref], rtol=1e-6)
    mn = D.Multinomial(20, [0.2, 0.3, 0.5])
    bn = [stats.binom(20, p) for p in (0.2, 0.3, 0.5)]
    np.testing.assert_allclose(mn.skewness(), [b.stats("s") for b in bn], rtol=1e-9)
    np.testing.assert_allclose(mn.kurtosis(), [b.stats("k") for b in bn], rtol=1e-9)
    mt = D.MultivariateT(7.0, [0, 0], np.eye(2))
    np.testing.assert_allclose(mt.kurtosis(), [stats.t(7).stats("k")] * 2, rtol=1e-9)
    mp = D.MultivariatePareto(6.0, [0, 0], [1.0, 2.0])
    lomax = stats.lomax(6.0)
    np.testing.assert_allclose(mp.skewness(), [lomax.stats("s")] * 2, rtol=1e-9)
    np.testing.assert_allclose(mp.kurtosis(), [lomax.stats("k")] * 2, rtol=1e-9)
    assert np.all(D.MultivariateNormal([0, 0, 0], np.eye(3)).skewness() == 0)


@pytest.mark.parametrize("make", [
    lambda: D.MultivariateNormal([0.5, -1.0], [[1.0, 0.3], [0.3, 0.5]]),
    lambda: D.MultivariateT(5.0, [0.2, -0.1], [[1.0, 0.2], [0.2, 0.6]]),
    lambda: D.Dirichlet([1.5, 2.0, 3.0]),
    lambda: D.MultivariatePareto(4.0, [0.0, 1.0], [1.0, 2.0]),
])
def test_multivariate_ks_test_is_calibrated_under_the_null_and_rejects_a_shift(make):
    d = make()
    pvals = np.array([d.ks_test(d.rvs(150, random_state=300 + i))[1] for i in range(60)])
    assert np.mean(pvals < 0.05) <= 0.12
    shift = 0.1 if isinstance(d, D.Dirichlet) else 0.9
    shifted = np.array([d.ks_test(np.asarray(d.rvs(150, random_state=400 + i)) + shift)[1]
                        for i in range(4)])
    assert np.all(shifted < 0.01)


def test_mvn_pdf_matches_closed_form():
    mean = [1.0, -1.0]
    cov = [[2.0, 0.3], [0.3, 1.0]]
    d = D.MultivariateNormal(mean, cov)
    ref = st.multivariate_normal(mean, cov)
    for x in ([1.0, -1.0], [0.0, 0.0], [2.5, 1.0]):
        assert np.isclose(d.pdf(x), ref.pdf(x), rtol=1e-10)


SCIPY_REF = {
    "Bernoulli": lambda: st.bernoulli(0.3),
    "Binomial": lambda: st.binom(10, 0.4),
    "Poisson": lambda: st.poisson(3.0),
    "Geometric": lambda: st.geom(0.3),
    "NegBinomial": lambda: st.nbinom(3.0, 0.4),
    "Hypergeometric": lambda: st.hypergeom(50, 20, 10),
    "DiscreteUniform": lambda: st.randint(0, 10),
    "ZipfDistribution": lambda: st.zipf(4.0),
    "BetaBinomial": lambda: st.betabinom(10, 2.0, 3.0),
    # ConwayMaxwellPoisson: exact nu==1 reduction to Poisson is covered by its dedicated test
    "Normal": lambda: st.norm(0.5, 1.5),
    "Exponential": lambda: st.expon(scale=1 / 1.5),
    "Uniform": lambda: st.uniform(-1.0, 3.0),
    "Beta": lambda: st.beta(2.0, 3.0),
    "Gamma": lambda: st.gamma(2.0, scale=1.5),
    "Chi2": lambda: st.chi2(4),
    "Student_t": lambda: st.t(6),
    "F": lambda: st.f(6, 12),
    "Cauchy": lambda: st.cauchy(0.5, 1.2),
    "Laplace": lambda: st.laplace(0.0, 1.0),
    "Weibull": lambda: st.weibull_min(2.0, scale=1.5),
    "Pareto": lambda: st.pareto(5.0, scale=1.0),
    "LogNormal": lambda: st.lognorm(0.5, scale=np.exp(0.2)),
    "Gumbel": lambda: st.gumbel_r(0.5, 2.0),
    "Frechet": lambda: st.invweibull(4.0),
    "GEV": lambda: st.genextreme(0.1),  # scipy negates the shape convention
    "GPareto": lambda: st.genpareto(0.2),
    "InvGamma": lambda: st.invgamma(5.0, scale=3.0),
    "InvGaussian": lambda: st.invgauss(1.5 / 2.0, scale=2.0),
    "Rayleigh": lambda: st.rayleigh(scale=1.5),
    "Maxwell": lambda: st.maxwell(scale=2.0),
    "Nakagami": lambda: st.nakagami(2.0, scale=1.0),
    "Rice": lambda: st.rice(1.0, scale=1.0),
    "VonMises": None,  # circular conventions differ; covered by dedicated checks
    "Kumaraswamy": None,
    "LevyDistribution": lambda: st.levy(loc=0.5, scale=1.0),
    "SubGaussian": lambda: st.gennorm(3.0, loc=0.2, scale=1.0),
    "SubExponential": lambda: st.weibull_min(0.9, scale=1.5),
}

REF_XS = {
    "Bernoulli": [0, 1], "Binomial": [2, 5], "Poisson": [1, 4], "Geometric": [1, 3],
    "NegBinomial": [2, 5], "Hypergeometric": [3, 5], "DiscreteUniform": [2, 7],
    "ZipfDistribution": [1, 4], "BetaBinomial": [3, 7], "ConwayMaxwellPoisson": [2, 6],
}


@pytest.mark.parametrize("name", sorted(SCIPY_REF))
def test_matches_scipy(name):
    factory = SCIPY_REF[name]
    if factory is None:
        pytest.skip(f"{name}: different convention, no direct scipy mapping")
    make, _, _ = UNIVARIATE[name]
    d = make()
    ref = factory()
    xs = REF_XS.get(name, [-0.8, 0.3, 1.1])
    ours_pmf = getattr(ref, "pmf" if getattr(d, "is_discrete", False) else "pdf")
    assert np.allclose(
        np.atleast_1d(np.asarray(d.pdf(xs), dtype=float)),
        np.atleast_1d(ours_pmf(xs)),
        rtol=1e-6, atol=1e-12,
    ), f"{name}: pdf mismatch"
    assert np.allclose(
        np.atleast_1d(np.asarray(d.cdf(xs), dtype=float)),
        np.atleast_1d(ref.cdf(xs)),
        rtol=1e-6, atol=1e-9,
    ), f"{name}: cdf mismatch"
    for q in (0.2, 0.55, 0.9):
        assert np.isclose(float(d.ppf(q)), float(ref.ppf(q)), rtol=1e-6, atol=1e-9), \
            f"{name}: ppf({q}) mismatch"
    rm, rv = ref.stats()
    om, ov = d.mean(), d.var()
    if np.isfinite(rm):
        assert np.isclose(om, rm, rtol=1e-8, atol=1e-10), f"{name}: mean {om} vs {rm}"
    if np.isfinite(rv):
        assert np.isclose(ov, rv, rtol=1e-8, atol=1e-10), f"{name}: var {ov} vs {rv}"


def test_conway_maxwell_poisson_nu_one_is_poisson():
    d = D.ConwayMaxwellPoisson(3.0, nu=1.0)
    ref = st.poisson(3.0)
    ks = np.arange(0, 25)
    assert np.allclose(d.pmf(ks), ref.pmf(ks), rtol=1e-8)
    assert np.isclose(d.mean(), ref.mean(), rtol=1e-8)


def test_kumaraswamy_mass_via_quadrature():
    d = D.Kumaraswamy(2.0, 3.0)
    xs = np.linspace(0, 1, 200001)
    mass = np.trapezoid(d.pdf(xs), xs)
    assert abs(mass - 1.0) < 1e-6


def test_von_mises_circular_variance_convention():
    from scipy import special

    d = D.VonMises(0.3, 2.0)
    expected = 1 - special.i1(2.0) / special.i0(2.0)
    assert np.isclose(d.var(), expected, rtol=1e-12)


@pytest.mark.parametrize("kappa", [0.5, 2.0, 20.0])
def test_von_mises_fit_recovers_parameters(kappa):
    # Regression: fit used i1/i0, whose inf/inf = NaN at the 1e4 bracket end made brentq abort on
    # every dataset.
    x = np.asarray(D.VonMises(0.3, kappa).rvs(5000, random_state=0))
    fitted = D.VonMises.fit(x)
    assert abs(fitted.mu - 0.3) < 0.1
    assert abs(fitted.kappa - kappa) < 0.05 * kappa + 0.05


def test_gpareto_support_mask():
    d = D.GPareto(0.0, 1.0, 0.3)
    assert float(d.pdf(-0.5)) == 0.0
    assert float(d.pdf(0.0)) > 0.0


CONTINUOUS_FOR_MASS = ["Normal", "Exponential", "Uniform", "Beta", "Gamma", "Chi2",
                       "Laplace", "Weibull", "Rayleigh", "Maxwell"]


@pytest.mark.parametrize("name", CONTINUOUS_FOR_MASS)
def test_pdf_integrates_to_one(name):
    from scipy import integrate as si

    d = UNIVARIATE[name][0]()
    lo, hi = d.support()
    a = lo if np.isfinite(lo) else float(d.ppf(1e-15))
    b = hi if np.isfinite(hi) else float(d.ppf(1 - 1e-15))
    mass, _ = si.quad(lambda t: float(d.pdf(t)), a, b, limit=400)
    assert abs(mass - 1.0) < 1e-4


@pytest.mark.parametrize("name", ["Bernoulli", "Binomial", "Poisson", "Geometric",
                                  "NegBinomial", "DiscreteUniform", "BetaBinomial"])
def test_discrete_pmf_sums_to_one(name):
    d = UNIVARIATE[name][0]()
    grid = d._support_grid(n=4000)
    assert abs(float(np.sum(d.pmf(grid))) - 1.0) < 1e-6


def test_tail_cdf_identities():
    cases = [
        (D.Cauchy(0, 1), 1e-6),
        (D.LevyDistribution(0.0, 1.0), 1e-6),
        (D.Pareto(5.0, 1.0), 1e-8),
    ]
    for d, tol in cases:
        q = 1e-9
        x_hi = float(d.ppf(1 - q))
        assert abs(float(d.cdf(x_hi)) - (1 - q)) < tol, type(d).__name__


FIT_CASES = [
    (D.Normal, lambda n: np.random.default_rng(1).normal(2.0, 3.0, n),
     lambda d: np.isclose(d.mu, 2.0, atol=0.4) and np.isclose(d.sigma, 3.0, atol=0.4)),
    (D.Exponential, lambda n: np.random.default_rng(2).exponential(2.0, n),
     lambda d: np.isclose(d.rate, 0.5, atol=0.15)),
    (D.LogNormal, lambda n: np.random.default_rng(3).lognormal(0.5, 0.5, n),
     lambda d: np.isclose(d.mu, 0.5, atol=0.2) and np.isclose(d.sigma, 0.5, atol=0.15)),
    (D.Rayleigh, lambda n: np.random.default_rng(4).rayleigh(2.0, n),
     lambda d: np.isclose(d.scale, 2.0, atol=0.3)),
    (D.Poisson, lambda n: np.random.default_rng(5).poisson(4.0, n),
     lambda d: np.isclose(d.lam, 4.0, atol=0.5)),
    (D.Geometric, lambda n: np.random.default_rng(6).geometric(0.25, n),
     lambda d: np.isclose(d.p, 0.25, atol=0.05)),
    (D.Gamma, lambda n: np.random.default_rng(7).gamma(3.0, 2.0, n),
     lambda d: np.isclose(d.shape, 3.0, atol=0.8) and np.isclose(d.scale, 2.0, atol=0.5)),
]


@pytest.mark.parametrize("cls,gen,verify", FIT_CASES, ids=[c.__name__ for c, *_ in FIT_CASES])
def test_fit_recovers_parameters(cls, gen, verify):
    fitted = cls.fit(gen(500))
    assert verify(fitted), f"{cls.__name__}.fit params off: {vars(fitted)}"


def test_generic_fit_weibull_roundtrip():
    rng = np.random.default_rng(42)
    data = 2.0 * rng.weibull(2.5, 600)
    fitted = D.Weibull.fit(data)
    assert np.isclose(fitted.shape, 2.5, atol=0.35)
    assert np.isclose(fitted.scale, 2.0, atol=0.35)


def test_ks_test_on_fitted_normal():
    rng = np.random.default_rng(99)
    data = rng.normal(1.0, 2.0, 300)
    fitted = D.Normal.fit(data)
    _, pval = fitted.ks_test(rng.normal(1.0, 2.0, 300))
    assert pval > 0.01


def test_stable_alpha_two_delegates_to_gaussian():
    d = D.StableDistribution(2.0, 0.7, 1.0, 2.0)
    ref = st.norm(1.0, np.sqrt(8))
    for x in (-1.0, 0.0, 2.5):
        assert float(d.pdf(x)) == pytest.approx(float(ref.pdf(x)), rel=1e-12)
        assert float(d.cdf(x)) == pytest.approx(float(ref.cdf(x)), rel=1e-12)
    for q in (0.1, 0.5, 0.95):
        assert float(d.ppf(q)) == pytest.approx(float(ref.ppf(q)), rel=1e-12)
        assert d.mean() == pytest.approx(ref.mean())
        assert d.var() == pytest.approx(ref.var())
        t = 0.8
        expected_cf = np.exp(1j * ref.mean() * t - 0.5 * ref.var() * t**2)
        assert complex(d.cf(t)) == pytest.approx(complex(expected_cf), rel=1e-12)


def test_stable_cauchy_special_case():
    d = D.StableDistribution(1.0, 0.0, -0.5, 1.5)
    ref = st.cauchy(-0.5, 1.5)
    for x in (-2.0, 0.0, 3.0):
        assert float(d.pdf(x)) == pytest.approx(float(ref.pdf(x)), rel=1e-12)
        assert float(d.cdf(x)) == pytest.approx(float(ref.cdf(x)), rel=1e-12)


@pytest.mark.parametrize("alpha,beta", [(1.5, 0.0), (1.5, 0.6), (0.8, -0.4)])
def test_stable_cml_sampler_matches_characteristic_function(alpha, beta):
    d = D.StableDistribution(alpha, beta, 0.5, 2.0)
    x = np.asarray(d.rvs(150_000, random_state=11), dtype=float)
    ts = np.linspace(-2.0, 2.0, 13)
    emp = np.array([np.mean(np.exp(1j * t * x)) for t in ts])
    theo = np.array([d.cf(t) for t in ts])
    assert float(np.max(np.abs(emp - theo))) < 0.02


def test_stable_numeric_inversion_pdf_reasonable():
    d = D.StableDistribution(1.5, 0.0, 0.0, 1.0)
    x = np.sort(np.asarray(d.rvs(40_000, random_state=5), dtype=float))
    probs = np.array([0.25, 0.5, 0.75])
    sample_q = np.interp(probs, (np.arange(1, len(x) + 1) - 0.5) / len(x), x)
    for p, sq in zip(probs, sample_q):
        assert float(d.cdf(sq)) == pytest.approx(float(p), abs=0.02)


@pytest.mark.parametrize("beta", [0.5, -0.7])
def test_stable_alpha_one_skewed_sampler_matches_cf(beta):
    """Numerical-quantile sampler: draws must reproduce the closed-form cf."""
    d = D.StableDistribution(1.0, beta, 0.4 * (1 if beta > 0 else 0), 2.0)
    x = np.asarray(d.rvs(20_000, random_state=31), dtype=float)
    ts = np.linspace(-3.0, 3.0, 25)
    emp = np.array([np.mean(np.exp(1j * t * x)) for t in ts])
    theo = np.array([d.cf(t) for t in ts])
    assert float(np.max(np.abs(emp - theo))) < 0.03
    assert np.array_equal(d.rvs(100, random_state=32), d.rvs(100, random_state=32))


@pytest.mark.parametrize("beta,loc,scale", [(0.7, 0.3, 1.0), (-0.5, -1.0, 2.0), (1.0, 0.0, 0.5)])
def test_stable_alpha_one_weron_sampler_matches_cf_within_four_standard_errors(beta, loc, scale):
    d = D.StableDistribution(1.0, beta, loc, scale)
    x = np.asarray(d.rvs(300_000, random_state=34), dtype=float)
    for u in (0.3, 0.7, 1.5):
        e = np.exp(1j * u * x)
        assert abs(e.mean() - d.cf(u)) < 4 * np.std(e) / np.sqrt(len(x))


def test_stable_alpha_one_has_no_warmup_and_matches_the_numerical_cdf():
    import time
    d = D.StableDistribution(1.0, 0.6, 0.2, 1.5)
    t0 = time.perf_counter()
    x = np.asarray(d.rvs(50_000, random_state=35), dtype=float)
    assert time.perf_counter() - t0 < 1.0
    for q in (-2.0, 0.0, 1.5, 4.0):
        p = float(np.mean(x <= q))
        assert abs(p - d.cdf(q)) < 4 * np.sqrt(p * (1 - p) / len(x)) + 1e-3


def test_stable_rvs_respects_a_tuple_size_in_every_branch():
    for alpha, beta in ((1.5, 0.3), (1.0, 0.4), (1.0, 0.0), (2.0, 0.0)):
        d = D.StableDistribution(alpha, beta, 0.0, 1.0)
        assert np.asarray(d.rvs((10, 3), random_state=36)).shape == (10, 3)
        assert np.asarray(d.rvs(7, random_state=36)).shape == (7,)


def test_von_mises_skewness_and_kurtosis_are_the_circular_measures():
    from scipy import integrate, special
    for kappa in (0.0, 0.5, 2.0, 8.0):
        d = D.VonMises(0.4, kappa)
        assert d.skewness() == 0.0
        r1 = special.iv(1, kappa) / special.iv(0, kappa)
        r2 = special.iv(2, kappa) / special.iv(0, kappa)
        direct2 = integrate.quad(lambda t: np.cos(2 * (t - 0.4)) * d.pdf(t), -np.pi + 0.4, np.pi + 0.4)[0]
        assert direct2 == pytest.approx(r2, abs=1e-9)
        expect = (r2 - r1 ** 4) / (1 - r1) ** 2
        assert d.kurtosis() == pytest.approx(expect, abs=1e-9)


def test_cli_version_flag(capsys, monkeypatch):
    import stochpylib.cli as cli

    monkeypatch.setattr(cli, "fetch_pypi_meta", lambda **kw: None)
    rc = cli_mod.main(["--version"])
    out = capsys.readouterr().out.strip().splitlines()
    assert rc == 0
    assert out[0] == stochpylib.__version__
    assert "PyPI check unavailable" in out[1]


def test_cli_help_shows_library_overview(capsys):
    with pytest.raises(SystemExit) as excinfo:
        cli_mod.main(["--help"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    for token in (
        "probability",
        "distributions",
        "47 distribution classes",
        "Normal",
        "StableDistribution",
        ".ks_test()",
        "montecarlo",
        "Sobol",
        "timeseries",
        "GARCH",
        "gaussian_processes",
        "GP regression & classification",
        "Quick start",
        "--version",
        "--test",
    ):
        assert token in out, f"help output missing {token!r}"
    # nothing is left on the roadmap -- the epilog states this, not a per-module list
    assert "status:" in out
    status = out[out.index("status:"):]
    for planned_away in ("timeseries,", "gaussian_processes,", "montecarlo,"):
        assert planned_away not in status


@pytest.mark.slow


def test_cli_selftest_flag_green(capsys):
    rc = cli_mod.main(["--test"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "101 checks" in out or "checks, OK" in out


@pytest.mark.slow


def test_selftest_run_returns_zero():
    assert selftest_mod.run() == 0


def test_doctests_pass():
    import stochpylib.distributions._base as _base
    import stochpylib.probability as probability_pkg

    total_failed = 0
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for mod in (_base, probability_pkg.basics, probability_pkg.combinatorics,
                    probability_pkg.independence):
            total_failed += doctest.testmod(mod, verbose=False).failed
    assert total_failed == 0, buf.getvalue()


def test_set_seed_makes_unseeded_rvs_reproducible():
    """Every distribution now resolves random_state= through the shared
    stochpylib._rng helper, so utils.set_seed() makes random_state=None calls
    reproducible library-wide (AGENTS.md's seeding convention)."""
    from stochpylib.utils import set_seed
    from stochpylib.distributions import Normal, Gamma, Poisson

    set_seed(2024)
    a = (Normal(0, 1).rvs(5, random_state=None), Gamma(3, 2).rvs(5, random_state=None),
        Poisson(4).rvs(5, random_state=None))
    set_seed(2024)
    b = (Normal(0, 1).rvs(5, random_state=None), Gamma(3, 2).rvs(5, random_state=None),
        Poisson(4).rvs(5, random_state=None))
    set_seed(None)
    for x, y in zip(a, b):
        assert np.array_equal(np.asarray(x), np.asarray(y))

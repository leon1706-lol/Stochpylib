"""Tests for stochpylib.gaussian_processes.

Covers: kernel zoo (PSD/symmetry, operator identities, gradient FD checks),
exact GP regression (zero-noise interpolation, Bayesian-ridge equivalence),
hyperparameter optimization (lengthscale recovery), sparse approximations
(FITC/VFE vs exact incl. the M=T identity), classification via the engines and
the spec-facing ``GPClassification`` facade, and DeepGP smoke.

All randomness is seeded.
"""

import math

import numpy as np
import pytest

import stochpylib
from stochpylib import gaussian_processes as gp
from stochpylib.gaussian_processes import (
    DeepGP, GPClassification, LaplacePropagation, RBFKernel, VariationalInference,
)

SPEC_NAMES = {
    "RBFKernel", "MaternKernel", "PeriodicKernel", "LinearKernel",
    "PolynomialKernel", "RationalQuadraticKernel", "WhiteNoiseKernel",
    "SpectralMixtureKernel", "NeuralNetworkKernel", "ArcCosineKernel",
    "KernelSum", "KernelProduct", "KernelPower", "KernelComposition",
    "StationaryKernelOp", "NonStationaryKernelOp", "kernel_matrix", "kernel_grad",
    "GaussianProcess", "GPRegression", "GPClassification",
    "GPTimeSeriesModel", "SparseGaussianProcess",
    "InducingPointGP", "DeepGP",
    "LaplacePropagation", "ExpectationPropagation", "VariationalInference",
    "FITC", "VFE", "SparseVFE",
    "ARD", "MarginalLikelihood", "optimize_hyperparams", "cross_validate_gp",
}


def test_module_has_core_exports():
    core = {"RBFKernel", "MaternKernel", "GPRegression", "DeepGP",
            "LaplacePropagation", "FITC", "VFE", "optimize_hyperparams"}
    for name in core:
        assert hasattr(gp, name), f"missing: {name}"


def test_all_spec_names_exported():
    for name in SPEC_NAMES:
        assert hasattr(gp, name), f"spec name missing from package: {name}"


def test_gaussian_processes_wired_into_top_level_package():
    assert "gaussian_processes" in stochpylib.__all__
    assert hasattr(stochpylib, "gaussian_processes")
    assert "GPClassification" in stochpylib.gaussian_processes.__all__


def test_inference_module_is_classification_only():
    import stochpylib.gaussian_processes.inference as inf

    for name in ("FITC", "VFE", "SparseVFE"):
        assert not hasattr(inf, name), f"{name} must live in sparse.py only"
    for name in ("LaplacePropagation", "ExpectationPropagation", "VariationalInference"):
        assert hasattr(inf, name)


def _sample_X(n=30, d=2, seed=5):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d))


KERNEL_ZOO = [
    ("RBF", lambda: gp.RBFKernel(1.0)),
    ("Matern", lambda: gp.MaternKernel(1.5, 1.0)),
    ("Periodic", lambda: gp.PeriodicKernel(1.0, 1.0)),
    ("Linear", lambda: gp.LinearKernel()),
    ("Poly", lambda: gp.PolynomialKernel()),
    ("RQ", lambda: gp.RationalQuadraticKernel(1.0)),
    ("WN", lambda: gp.WhiteNoiseKernel(0.5)),
    ("SM", lambda: gp.SpectralMixtureKernel(q=3)),
    ("NN", lambda: gp.NeuralNetworkKernel()),
    ("ArcCosine", lambda: gp.ArcCosineKernel()),
]


@pytest.mark.parametrize("name,make", KERNEL_ZOO, ids=[k[0] for k in KERNEL_ZOO])
def test_kernel_symmetry_and_psd(name, make):
    k = make()
    X = _sample_X()
    K = k(X)
    assert np.max(np.abs(K - K.T)) < 1e-12, f"{name}: not symmetric"
    min_eig = np.linalg.eigvalsh((K + K.T) / 2).min()
    assert min_eig > -1e-8, f"{name}: min eig {min_eig}"


def test_ard_rbf():
    X = _sample_X()
    k = gp.RBFKernel(length_scale=np.array([1.0, 2.0]))
    K = k(X)
    assert np.linalg.eigvalsh((K + K.T) / 2).min() > -1e-8
    assert k.length_scale.shape == (2,)


def test_operator_identities():
    X = _sample_X()
    k_rbf = gp.RBFKernel(1.0)
    k_mat = gp.MaternKernel(1.5, 2.0)
    k_wn = gp.WhiteNoiseKernel(0.3)

    k_sum = k_rbf + k_wn
    expected_sum = k_rbf(X) + np.eye(30) * 0.3
    assert np.allclose(k_sum(X), expected_sum)

    k_prod = k_rbf * k_mat
    expected_prod = k_rbf(X) * k_mat(X)
    assert np.allclose(k_prod(X), expected_prod)

    k_pow = k_rbf ** 2
    expected_pow = k_rbf(X) ** 2
    assert np.allclose(k_pow(X), expected_pow)

    comp = k_sum * k_mat
    assert np.linalg.eigvalsh(comp(X).T @ comp(X)).min() >= -1e-10


def test_kernel_grad_matches_finite_difference():
    X = _sample_X()
    k = gp.RBFKernel(1.0)
    g_analytic = gp.kernel_grad(k, X, "length_scale")
    eps = 1e-6
    k_up = gp.RBFKernel(1.0 + eps)
    k_dn = gp.RBFKernel(1.0 - eps)
    g_fd = (k_up(X) - k_dn(X)) / (2 * eps)
    assert np.allclose(g_analytic, g_fd, rtol=1e-4, atol=1e-8)


def test_matern_kernel_nu_validation():
    with pytest.raises(ValueError):
        gp.MaternKernel(nu=1.0)


def test_diag_matches_full_matrix_all_kernels():
    # Every kernel must expose a working diag() equal to diag(k(X, X)).
    X = np.linspace(-1.5, 1.5, 21)[:, None]
    makes = dict(KERNEL_ZOO)
    makes["RBF_ARD"] = lambda: gp.RBFKernel(length_scale=np.array([1.0]))
    for name, make in makes.items():
        k = make()
        d = k.diag(X)
        K = k(X)
        assert d.shape == (len(X),), name
        assert np.allclose(d, np.diag(K)), f"{name}: diag != diag(K)"


def test_composite_diag_and_predict_with_product_kernel():
    # KernelProduct/KernelPower used to inherit the broken diag() and crashed exact-GP prediction on
    # composed kernels.
    rng = np.random.default_rng(965)
    X = np.linspace(0, 4, 100)[:, None]
    y = np.sin(2 * np.pi * X[:, 0]) + 0.05 * rng.standard_normal(100)
    kern = gp.RBFKernel(0.6) * gp.PeriodicKernel(1.0, length_scale=3.0)
    model = gp.GPRegression(kernel=kern, noise=0.05).fit(X, y)
    mu, sd = model.predict(X, return_std=True)
    assert mu.shape == (100,) and sd.shape == (100,)
    assert np.all(sd > 0) and np.all(np.isfinite(mu))
    assert np.max(np.abs(mu - y)) < 0.2

    kpow = gp.RBFKernel(0.8) ** 2
    assert np.allclose(kpow.diag(X), np.diag(kpow(X)))
    k_prod = gp.RBFKernel(0.8) * gp.WhiteNoiseKernel(0.2)
    assert np.allclose(k_prod.diag(X), np.diag(k_prod(X)))
    assert np.allclose(k_prod.diag(X), gp.RBFKernel(0.8).diag(X) * 0.2)


def test_gp_regression_zero_noise_interpolation():
    rng = np.random.default_rng(91)
    X = np.linspace(-3, 3, 40)[:, None]
    y_true = 2.0 * np.sin(1.5 * X.ravel())
    gp_model = gp.GPRegression(kernel=gp.RBFKernel(0.8), noise=1e-12).fit(X, y_true)
    mu, std = gp_model.predict(X, return_std=True)
    assert np.max(np.abs(mu - y_true)) < 5e-6
    assert np.all(std >= 0)


def test_linear_kernel_gp_equals_bayesian_ridge():
    rng = np.random.default_rng(92)
    X = rng.standard_normal((60, 2))
    y = 1.5 * X[:, 0] - 0.5 * X[:, 1] + 0.5 * rng.standard_normal(60)
    lin_gp = gp.GPRegression(kernel=gp.LinearKernel(variance=1.0), noise=0.25)
    lin_gp.fit(X, y)
    mu_gp = lin_gp.predict(X[:20], return_std=False)
    w_map = np.linalg.solve(np.eye(2) + (X.T @ X) / 0.25, X.T @ y / 0.25)
    mu_ridge = X[:20] @ w_map
    assert np.max(np.abs(mu_gp - mu_ridge)) < 1e-6


def test_gp_predict_shapes_and_forecast_result():
    rng = np.random.default_rng(93)
    X_train = rng.uniform(-2, 2, (50, 1))
    y_train = np.sin(3 * X_train.ravel()) + 0.05 * rng.standard_normal(50)
    model = gp.GPRegression(kernel=gp.RBFKernel(1.0), noise=0.01).fit(X_train, y_train)
    X_test = np.linspace(-3, 3, 20)[:, None]
    mu, std = model.predict(X_test, return_std=True)
    assert mu.shape == (20,) and std.shape == (20,)
    assert np.all(std > 0)
    fc = ForecastResult_check(mu, std)
    lo, hi = fc.confidence_interval(0.95)
    assert np.all(lo <= mu) and np.all(hi >= mu)


def ForecastResult_check(mean, std):
    from stochpylib.timeseries._result import ForecastResult

    return ForecastResult(mean=mean, std=std)


def test_optimize_hyperparams_recovers_lengthscale():
    rng = np.random.default_rng(94)
    ls_true = 1.0
    X = rng.uniform(-2, 2, 200)[:, None]
    y = np.sin(2.0 * X.ravel()) + 0.02 * rng.standard_normal(200)

    inference = gp.ExactInference(kernel=gp.RBFKernel(length_scale=0.3), noise=0.01)
    inference.fit(X, y)
    lml_before = inference.log_marginal_likelihood_

    result = gp.optimize_hyperparams(inference, maxiter=300)
    ls_fit = float(result["params"]["length_scale"])
    assert 0.4 < ls_fit < 3.0, f"recovered ls={ls_fit}"
    assert result["log_marginal_likelihood"] > lml_before - 1e-9


@pytest.mark.parametrize("nu", [0.5, 1.5, 2.5])
def test_optimize_hyperparams_moves_matern_and_keeps_nu_fixed(nu):
    # Regression: nu was log-packed with the continuous parameters, so every trial step set an
    # invalid nu and the start point came back as "success".
    rng = np.random.default_rng(96)
    X = rng.uniform(0, 1, (25, 2))
    y = np.sin(6 * X[:, 0]) + X[:, 1]
    inference = gp.GPRegression(gp.MaternKernel(nu=nu, length_scale=np.array([0.5, 0.5])),
                                noise=1e-6).fit(X, y)
    lml_before = inference.log_marginal_likelihood_
    result = gp.optimize_hyperparams(inference)
    assert result["params"]["nu"] == nu
    assert result["n_iterations"] > 0
    assert result["log_marginal_likelihood"] > lml_before + 1.0
    assert not np.allclose(result["params"]["length_scale"], [0.5, 0.5])


def test_cross_validate_gp_returns_valid_structure():
    rng = np.random.default_rng(95)
    X = rng.uniform(-2, 2, 100)[:, None]
    y = np.sin(2 * X.ravel()) + 0.1 * rng.standard_normal(100)

    def factory():
        return gp.GPRegression(kernel=gp.RBFKernel(0.7), noise=0.05)

    cv = gp.cross_validate_gp(X, y, factory, k=4)
    assert len(cv["folds"]) == 4
    assert all(np.isfinite(f["rmse"]) for f in cv["folds"])
    assert np.isfinite(cv["mean_rmse"])


def test_kernel_composition_supports_scalar_weights():
    # Regression: non-unit weights built KernelProduct([k, w]), which the composite base rejected as
    # "part 1 is not a kernel".
    X = np.array([[0.0], [0.5], [1.5]])
    k = gp.KernelComposition([gp.RBFKernel(1.0), gp.LinearKernel()], weights=[0.5, 2.0])
    expected = 0.5 * gp.kernel_matrix(gp.RBFKernel(1.0), X) + 2.0 * gp.kernel_matrix(gp.LinearKernel(), X)
    assert np.allclose(gp.kernel_matrix(k, X), expected)
    assert np.allclose(k.diag(X), np.diag(expected))
    k.set_params({"part0__part0__length_scale": 2.0})
    assert k.get_params()["part0__part0__length_scale"] == 2.0
    scaled = 3.0 * gp.RBFKernel(1.0)
    assert np.allclose(gp.kernel_matrix(scaled, X), 3.0 * gp.kernel_matrix(gp.RBFKernel(1.0), X))
    with pytest.raises(TypeError):
        gp.KernelSum([gp.RBFKernel(1.0), 2.0])


def test_spectral_mixture_dimension_keeps_components():
    # Regression: dimension=d overwrote the q component vectors with d-vectors and failed its own
    # length check for d != q.
    k = gp.SpectralMixtureKernel(q=3, dimension=2)
    assert len(k.weights) == len(k.means) == len(k.scales) == 3 and k.dimension == 2
    X = np.random.default_rng(0).normal(size=(10, 2))
    K = k(X)
    assert K.shape == (10, 10) and np.allclose(K, K.T)


def test_ard_initializer():
    v = gp.ARD(3)
    assert isinstance(v, np.ndarray) and np.allclose(v, 1.0)


def test_sparse_vfe_approximates_exact_gp():
    rng = np.random.default_rng(96)
    X = rng.uniform(-3, 3, 200)[:, None]
    y = np.sin(2 * X.ravel()) + 0.1 * rng.standard_normal(200)
    Z = rng.uniform(-3, 3, 30)[:, None]

    exact = gp.GPRegression(kernel=RBFKernel(1.0), noise=0.01).fit(X, y)
    sparse = gp.VFE(kernel=RBFKernel(1.0), inducing_points=Z, noise=0.01).fit(X, y)

    mu_exact = exact.predict(X, return_std=False)
    mu_sparse = sparse.predict(X, return_std=False)
    # With the whitened posterior the pseudo-point approximation tracks the exact GP closely at
    # M=30, T=200.
    corr = np.corrcoef(mu_exact, mu_sparse)[0, 1]
    assert corr > 0.999
    assert np.max(np.abs(mu_exact - mu_sparse)) < 0.05


def test_sparse_equals_exact_gp_when_inducing_points_are_training_points():
    # M = T: the low-rank prior spans the full covariance, so VFE/FITC must reproduce the exact GP
    # posterior.
    rng = np.random.default_rng(961)
    X = np.linspace(-2, 2, 40)[:, None]
    y = np.sin(2 * X.ravel()) + 0.05 * rng.standard_normal(40)
    kern = RBFKernel(1.0)
    exact = gp.GPRegression(kernel=kern, noise=0.05).fit(X, y)
    mu_e, sd_e = exact.predict(X, return_std=True)

    for cls in (gp.VFE, gp.FITC):
        sparse = cls(kernel=kern, inducing_points=X.copy(), noise=0.05).fit(X, y)
        mu_s, sd_s = sparse.predict(X, return_std=True)
        assert np.max(np.abs(mu_s - mu_e)) < 1e-8, cls.__name__
        assert np.max(np.abs(sd_s - sd_e)) < 1e-7, cls.__name__


def test_sparse_stable_for_many_inducing_points():
    # Growing M must converge to the exact posterior instead of blowing up as Kuu becomes
    # near-singular.
    rng = np.random.default_rng(962)
    X = np.linspace(-3, 3, 120)[:, None]
    y = np.sin(2 * X.ravel()) + 0.05 * rng.standard_normal(120)
    kern = RBFKernel(1.5)
    mu_e = gp.GPRegression(kernel=kern, noise=0.05).fit(X, y).predict(
        X, return_std=False)
    devs = []
    for m in (20, 60, 120):
        Z = np.linspace(-3, 3, m)[:, None]
        sgp = gp.SparseGaussianProcess(kernel=kern, inducing_points=Z,
                                       noise=0.05).fit(X, y)
        devs.append(float(np.max(np.abs(sgp.predict(X, return_std=False) - mu_e))))
    assert devs[0] < 0.1 and devs[-1] < 1e-6


def test_sparse_lml_method_and_finite_values():
    X = np.linspace(-1, 1, 50)[:, None]
    y = X.ravel() ** 2 + 0.01 * np.sin(9 * X.ravel())
    Z = np.linspace(-0.9, 0.9, 12)[:, None]
    model = gp.VFE(kernel=RBFKernel(0.8), inducing_points=Z, noise=0.02).fit(X, y)
    assert callable(model.log_marginal_likelihood)
    assert np.isfinite(model.log_marginal_likelihood())
    assert np.isfinite(model.log_marginal_likelihood_)


def test_fitc_runs_on_small_data():
    X = np.linspace(-1, 1, 50)[:, None]
    y = X.ravel() ** 2
    Z = np.linspace(-0.8, 0.8, 10)[:, None]
    model = gp.FITC(kernel=gp.RBFKernel(1.0), inducing_points=Z, noise=0.01)
    model.fit(X, y)
    preds = model.predict(X, return_std=False)
    assert len(preds) == 50


def test_spec_aliases_subclass_engines():
    assert issubclass(gp.SparseVFE, gp.VFE)
    assert issubclass(gp.SparseGaussianProcess, gp.VFE)
    assert issubclass(gp.InducingPointGP, gp.FITC)


def test_inducing_point_gp_tracks_data():
    rng = np.random.default_rng(963)
    X = np.linspace(0, 4, 80)[:, None]
    y = np.sin(X.ravel()) + 0.03 * rng.standard_normal(80)
    Z = np.linspace(0, 4, 20)[:, None]
    model = gp.InducingPointGP(kernel=RBFKernel(1.0), inducing_points=Z,
                               noise=0.03).fit(X, y)
    mu = model.predict(X, return_std=False)
    assert np.max(np.abs(mu - y)) < 0.15


class TestClassification:
    @staticmethod
    def _make_data(rng):
        n = 120
        X0 = rng.normal([0, 0], 0.7, size=(n // 2, 2))
        X1 = rng.normal([2, 2], 0.7, size=(n // 2, 2))
        X = np.vstack([X0, X1])
        y = np.concatenate([np.zeros(n // 2), np.ones(n // 2)])
        perm = rng.permutation(n)
        return X[perm], y[perm]

    def test_laplace_accuracy(self):
        rng = np.random.default_rng(97)
        X, y = self._make_data(rng)
        kern = RBFKernel(0.8)
        lap = LaplacePropagation(kernel=kern).fit(X, y)
        probs = lap.predict(X)
        acc = float(np.mean((probs > 0.5) == y))
        assert acc > 0.90

    def test_vi_accuracy(self):
        rng = np.random.default_rng(98)
        X, y = self._make_data(rng)
        vi = VariationalInference(kernel=RBFKernel(0.8)).fit(X, y)
        probs = vi.predict_proba(X)
        acc = float(np.mean((probs > 0.5) == y))
        assert acc > 0.78  # JJ-bound is looser than Laplace (documented)


class TestGPClassificationFacade:
    @staticmethod
    def _make_data(rng):
        n = 120
        X0 = rng.normal([0, 0], 0.7, size=(n // 2, 2))
        X1 = rng.normal([2, 2], 0.7, size=(n // 2, 2))
        X = np.vstack([X0, X1])
        y = np.concatenate([np.zeros(n // 2), np.ones(n // 2)])
        perm = rng.permutation(n)
        return X[perm], y[perm]

    def test_laplace_default_accuracy_and_labels(self):
        rng = np.random.default_rng(971)
        X, y = self._make_data(rng)
        clf = GPClassification(kernel=RBFKernel(0.8)).fit(X, y)
        probs = clf.predict_proba(X)
        assert np.all((probs >= 0.0) & (probs <= 1.0))
        acc = float(np.mean((probs > 0.5) == y))
        assert acc > 0.90
        labels = clf.predict(X)
        assert set(np.unique(labels)) <= {0, 1}
        assert np.array_equal(labels, (probs >= 0.5).astype(int))
        assert np.isfinite(clf.log_marginal_likelihood_)

    def test_vi_method_selection(self):
        rng = np.random.default_rng(972)
        X, y = self._make_data(rng)
        clf = GPClassification(kernel=RBFKernel(0.8), method="vi").fit(X, y)
        probs = clf.predict_proba(X)
        acc = float(np.mean((probs > 0.5) == y))
        assert acc > 0.75

    def test_ep_method_runs(self):
        rng = np.random.default_rng(973)
        X, y = self._make_data(rng)
        clf = GPClassification(kernel=RBFKernel(0.8), method="ep").fit(X, y)
        probs = clf.predict_proba(X)
        assert probs.shape == (len(y),)

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError):
            GPClassification(kernel=RBFKernel(0.8), method="nope")

    def test_predict_proba_before_fit_raises(self):
        clf = GPClassification(kernel=RBFKernel(0.8))
        with pytest.raises(RuntimeError):
            clf.predict_proba(np.zeros((3, 2)))


def test_deep_gp_smoke():
    rng = np.random.default_rng(99)
    Xr = rng.uniform(-3, 3, 200)[:, None]
    yr = np.sin(1.5 * Xr.ravel()) + 0.1 * rng.standard_normal(200)

    deep = DeepGP(
        kernel_latent=gp.RBFKernel(1.0),
        kernel_observed=gp.RBFKernel(0.8),
        n_inducing=20, noise_obs=0.05, noise_latent=0.01,
        random_state=42,
    )
    deep.fit(Xr, yr)
    mu, std = deep.predict(Xr[:50], return_std=True)
    assert len(mu) == 50 and len(std) == 50
    assert np.all(np.isfinite(mu)) and np.all(np.isfinite(std)) and np.all(std > 0)


def test_determinism_same_seed_bitwise():
    rng = np.random.default_rng(100)
    X = rng.uniform(-2, 2, 80)[:, None]
    y = np.sin(3 * X.ravel())
    m1 = gp.GPRegression(kernel=gp.RBFKernel(1.0), noise=0.01).fit(X, y)
    m2 = gp.GPRegression(kernel=gp.RBFKernel(1.0), noise=0.01).fit(X, y)
    f1 = m1.predict(X[:5], return_std=False)
    f2 = m2.predict(X[:5], return_std=False)
    assert np.array_equal(f1, f2)


def _blobs(seed, n=60):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal([0, 0], 0.7, (n, 2)), rng.normal([2, 2], 0.7, (n, 2))])
    y = np.concatenate([np.zeros(n), np.ones(n)])
    perm = rng.permutation(2 * n)
    return X[perm], y[perm]


class TestExpectationPropagation:
    def test_ep_is_informative_and_converges(self):
        from stochpylib.gaussian_processes import ExpectationPropagation
        X, y = _blobs(973)
        ep = ExpectationPropagation(RBFKernel(0.8)).fit(X, y)
        probs = ep.predict_proba(X)
        assert ep.converged_ and ep.n_iter_ < 20
        assert np.mean((probs > 0.5) == y) > 0.95
        assert probs.min() < 0.1 and probs.max() > 0.9

    def test_single_site_is_exact(self):
        from stochpylib.gaussian_processes import ExpectationPropagation
        ep = ExpectationPropagation(RBFKernel(1.0)).fit(np.array([[0.0]]), np.array([1.0]))
        assert ep.log_marginal_likelihood() == pytest.approx(math.log(0.5), abs=1e-9)

    def test_two_site_evidence_matches_numerical_integral(self):
        from scipy import integrate, special
        from scipy.stats import multivariate_normal
        from stochpylib.gaussian_processes import ExpectationPropagation
        Xs, ys = np.array([[0.0], [0.7]]), np.array([1.0, 0.0])
        k = RBFKernel(1.0)
        K = k(Xs) + 1e-10 * np.eye(2)
        s = 2 * ys - 1
        mvn = multivariate_normal(np.zeros(2), K)
        z = integrate.dblquad(
            lambda f2, f1: special.ndtr(s[0] * f1) * special.ndtr(s[1] * f2) * mvn.pdf([f1, f2]),
            -8, 8, -8, 8, epsabs=1e-10)[0]
        ep = ExpectationPropagation(k).fit(Xs, ys)
        assert ep.log_marginal_likelihood() == pytest.approx(math.log(z), abs=5e-3)

    def test_matches_bayesian_ep_posterior_on_the_same_model(self):
        from scipy import special
        from stochpylib.bayesian import EP_Posterior
        from stochpylib.gaussian_processes import ExpectationPropagation
        X, y = _blobs(1601, n=8)
        k = RBFKernel(0.9)
        ep = ExpectationPropagation(k, max_iter=300, tol=1e-10).fit(X, y)
        K = k(X) + 1e-10 * np.eye(len(y))
        s = 2 * y - 1
        ref = EP_Posterior(np.zeros(len(y)), K, np.eye(len(y)),
                           lambda f, i: special.log_ndtr(s[i] * f), n_iter=300, tol=1e-10,
                           damping=0.8, quad_points=60)
        np.testing.assert_allclose(ep.f_post_mean_, ref.mean_, atol=1e-4)
        assert ep.log_marginal_likelihood() == pytest.approx(ref.log_evidence_, rel=1e-3)

    def test_facade_exposes_the_ep_evidence_and_it_beats_a_blind_model(self):
        X, y = _blobs(974)
        clf = GPClassification(RBFKernel(0.8), method="ep").fit(X, y)
        assert np.isfinite(clf.log_marginal_likelihood())
        assert clf.log_marginal_likelihood() > len(y) * math.log(0.5)
        assert np.mean(clf.predict(X) == y) > 0.95

    def test_damped_run_reaches_the_same_fixed_point(self):
        from stochpylib.gaussian_processes import ExpectationPropagation
        X, y = _blobs(975, n=15)
        a = ExpectationPropagation(RBFKernel(0.8), damping=1.0, tol=1e-9).fit(X, y)
        b = ExpectationPropagation(RBFKernel(0.8), damping=0.6, tol=1e-9, max_iter=400).fit(X, y)
        np.testing.assert_allclose(a.f_post_mean_, b.f_post_mean_, atol=1e-5)
        with pytest.raises(ValueError):
            ExpectationPropagation(RBFKernel(0.8), damping=0.0)


class TestVariationalAndLaplaceClassifiers:
    def test_vi_accuracy_and_agreement_with_ep(self):
        from stochpylib.gaussian_processes import ExpectationPropagation
        X, y = _blobs(976)
        vi = VariationalInference(RBFKernel(0.8)).fit(X, y)
        pv = vi.predict_proba(X)
        assert np.mean((pv > 0.5) == y) > 0.95
        pe = ExpectationPropagation(RBFKernel(0.8)).fit(X, y).predict_proba(X)
        assert np.mean(np.abs(pv - pe)) < 0.08

    def test_vi_elbo_is_monotone_and_below_the_exact_logistic_evidence(self):
        from scipy import integrate, special
        from scipy.stats import multivariate_normal
        Xs, ys = np.array([[0.0], [0.7]]), np.array([1.0, 0.0])
        k = RBFKernel(1.0)
        K = k(Xs) + 1e-10 * np.eye(2)
        s = 2 * ys - 1
        mvn = multivariate_normal(np.zeros(2), K)
        z = integrate.dblquad(
            lambda f2, f1: special.expit(s[0] * f1) * special.expit(s[1] * f2) * mvn.pdf([f1, f2]),
            -8, 8, -8, 8, epsabs=1e-10)[0]
        vi = VariationalInference(k).fit(Xs, ys)
        assert np.all(np.diff(vi.elbo_history_) >= -1e-10)
        assert vi.log_marginal_likelihood() <= math.log(z) + 1e-8
        assert vi.log_marginal_likelihood() > math.log(z) - 0.1

    def test_laplace_probit_predictive_uses_the_variance_correction(self):
        from scipy import special
        X, y = _blobs(977, n=20)
        lap = LaplacePropagation(RBFKernel(0.8), link="probit").fit(X, y)
        probs, std = lap.predict(X[:7], return_std=True)
        Ksx = lap.kernel(X[:7], lap.X_train)
        _, d_ll, _ = lap._lik_terms(lap.y_train, lap.f_mode_)
        mean = Ksx @ d_ll
        np.testing.assert_allclose(probs, special.ndtr(mean / np.sqrt(1.0 + std ** 2)),
                                   rtol=1e-10)

    @pytest.mark.parametrize("engine", ["laplace", "ep", "vi"])
    def test_hyperparameter_optimisation_works_on_every_classifier(self, engine):
        from stochpylib.gaussian_processes import optimize_hyperparams
        X, y = _blobs(978, n=30)
        clf = GPClassification(RBFKernel(length_scale=6.0), method=engine).fit(X, y)
        before = clf.log_marginal_likelihood()
        out = optimize_hyperparams(clf, maxiter=30)
        assert out["log_marginal_likelihood"] >= before - 1e-9


class TestExactGPExtensions:
    def test_analytic_lml_gradient_gives_a_stationary_optimum(self):
        from stochpylib.gaussian_processes import GPRegression, optimize_hyperparams
        rng = np.random.default_rng(1610)
        X = np.sort(rng.uniform(-3, 3, 60))[:, None]
        y = np.sin(1.5 * X[:, 0]) + 0.2 * rng.normal(size=60)
        kern = RBFKernel(length_scale=3.0, variance=2.0)
        m = GPRegression(kern, noise=0.05).fit(X, y)
        before = m.log_marginal_likelihood()
        optimize_hyperparams(m)
        assert m.log_marginal_likelihood() > before

        def lml(log_ls, log_var):
            kern.set_params({"length_scale": math.exp(log_ls), "variance": math.exp(log_var)})
            return m.fit(X, y).log_marginal_likelihood()

        p = kern.get_params()
        ls, var = math.log(float(p["length_scale"])), math.log(float(p["variance"]))
        h = 1e-5
        g = [(lml(ls + h, var) - lml(ls - h, var)) / (2 * h),
             (lml(ls, var + h) - lml(ls, var - h)) / (2 * h)]
        assert max(abs(v) for v in g) < 5e-3

    def test_noise_optimisation_recovers_the_noise_level(self):
        from stochpylib.gaussian_processes import GPRegression, optimize_hyperparams
        rng = np.random.default_rng(1611)
        X = np.sort(rng.uniform(0, 10, 200))[:, None]
        y = np.sin(X[:, 0]) + rng.normal(0, 0.3, 200)
        m = GPRegression(RBFKernel(1.0), noise=0.5).fit(X, y)
        optimize_hyperparams(m, optimize_noise=True)
        assert abs(math.sqrt(m.noise) - 0.3) < 0.05
        kept = GPRegression(RBFKernel(1.0), noise=0.5).fit(X, y)
        optimize_hyperparams(kept)
        assert kept.noise == 0.5

    def test_linear_mean_function_follows_a_trend_when_extrapolating(self):
        from stochpylib.gaussian_processes import GPRegression
        rng = np.random.default_rng(1612)
        X = np.linspace(0, 5, 50)[:, None]
        y = 2.0 + 1.5 * X[:, 0] + 0.3 * np.sin(3 * X[:, 0]) + 0.05 * rng.normal(size=50)
        Xt = np.array([[8.0]])
        zero = GPRegression(RBFKernel(0.5), noise=0.01).fit(X, y)
        lin = GPRegression(RBFKernel(0.5), noise=0.01, mean_function="linear").fit(X, y)
        mu, sd = lin.predict(Xt, return_std=True)
        assert abs(mu[0] - (2.0 + 1.5 * 8.0)) < 3 * sd[0] + 0.1
        assert abs(zero.predict(Xt, return_std=False)[0]) < 1.0
        np.testing.assert_allclose(lin.beta_, [2.0, 1.5], atol=0.15)

    def test_constant_mean_equals_centred_zero_mean_gp_in_the_mean(self):
        from stochpylib.gaussian_processes import GPRegression
        rng = np.random.default_rng(1613)
        X = np.sort(rng.uniform(0, 4, 40))[:, None]
        y = 5.0 + np.sin(2 * X[:, 0]) + 0.1 * rng.normal(size=40)
        const = GPRegression(RBFKernel(0.7), noise=0.02, mean_function="constant").fit(X, y)
        beta = float(const.beta_[0])
        centred = GPRegression(RBFKernel(0.7), noise=0.02).fit(X, y - beta)
        Xt = np.linspace(0, 4, 17)[:, None]
        np.testing.assert_allclose(const.predict(Xt, return_std=False),
                                   centred.predict(Xt, return_std=False) + beta, atol=1e-8)

    def test_gls_predictive_variance_matches_the_augmented_kernel(self):
        from stochpylib.gaussian_processes import GPRegression
        rng = np.random.default_rng(1614)
        X = np.sort(rng.uniform(0, 3, 25))[:, None]
        y = 1.0 + 0.7 * X[:, 0] + 0.2 * rng.normal(size=25)
        Xt = np.array([[1.3], [5.0]])
        m = GPRegression(RBFKernel(0.6), noise=0.04, mean_function="linear").fit(X, y)
        mu, sd = m.predict(Xt, return_std=True)
        big = 1e6
        H, Ht = np.hstack([np.ones((25, 1)), X]), np.hstack([np.ones((2, 1)), Xt])
        Kt = RBFKernel(0.6)(X) + big * H @ H.T + 0.04 * np.eye(25)
        Ks = RBFKernel(0.6)(Xt, X) + big * Ht @ H.T
        mu_ref = Ks @ np.linalg.solve(Kt, y)
        var_ref = (RBFKernel(0.6).diag(Xt) + big * np.sum(Ht ** 2, axis=1)
                   - np.sum(Ks * np.linalg.solve(Kt, Ks.T).T, axis=1))
        np.testing.assert_allclose(mu, mu_ref, rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(sd ** 2, var_ref, rtol=2e-3)
        _, cov = m.predict(Xt, full_cov=True)
        np.testing.assert_allclose(np.diag(cov), sd ** 2, rtol=1e-9)
        with pytest.raises(ValueError):
            GPRegression(RBFKernel(0.6), mean_function="bogus").fit(X, y)


class TestSparseGPs:
    @staticmethod
    def _dense_reference(kern, X, y, Z, noise, fitc):
        Kff, Kuf = kern(X), kern(Z, X)
        Kuu = kern(Z) + 1e-10 * np.eye(len(Z))
        Q = Kuf.T @ np.linalg.solve(Kuu, Kuf)
        resid = np.diag(Kff - Q)
        C = Q + noise * np.eye(len(y)) + (np.diag(resid) if fitc else 0.0)
        sign, ld = np.linalg.slogdet(C)
        ll = -0.5 * (len(y) * math.log(2 * math.pi) + ld + y @ np.linalg.solve(C, y))
        return ll if fitc else ll - 0.5 * resid.sum() / noise

    @pytest.mark.parametrize("cls,fitc", [("VFE", False), ("FITC", True)])
    def test_log_marginal_likelihood_matches_the_dense_formulas(self, cls, fitc):
        rng = np.random.default_rng(1620)
        X = np.sort(rng.uniform(-3, 3, 60))[:, None]
        y = np.sin(X[:, 0]) + 0.1 * rng.normal(size=60)
        Z = np.linspace(-3, 3, 10)[:, None]
        kern = RBFKernel(1.0)
        model = getattr(gp, cls)(kern, Z, noise=0.05).fit(X, y)
        ref = self._dense_reference(kern, X, y, Z, 0.05, fitc)
        assert model.log_marginal_likelihood() == pytest.approx(ref, abs=1e-6)

    def test_vfe_bound_never_exceeds_the_exact_marginal_likelihood(self):
        rng = np.random.default_rng(1621)
        X = np.sort(rng.uniform(-3, 3, 50))[:, None]
        y = np.sin(X[:, 0]) + 0.1 * rng.normal(size=50)
        exact = gp.GPRegression(RBFKernel(1.0), noise=0.05).fit(X, y).log_marginal_likelihood()
        for m in (3, 6, 12, 30):
            Z = np.linspace(-3, 3, m)[:, None]
            bound = gp.VFE(RBFKernel(1.0), Z, noise=0.05).fit(X, y).log_marginal_likelihood()
            assert bound <= exact + 1e-8

    def test_auto_inducing_points_reach_the_trace_tolerance_and_track_the_exact_gp(self):
        rng = np.random.default_rng(1622)
        X = np.sort(rng.uniform(-3, 3, 400))[:, None]
        y = np.sin(2 * X[:, 0]) + 0.1 * rng.normal(size=400)
        auto = gp.VFE(RBFKernel(0.8), noise=0.05).fit(X, y)
        exact = gp.GPRegression(RBFKernel(0.8), noise=0.05).fit(X, y)
        assert auto.trace_residual_ < 1e-3
        assert len(auto.inducing_points_) < 100
        dev = np.max(np.abs(auto.predict(X, return_std=False) - exact.predict(X, return_std=False)))
        assert dev < 5e-3

    def test_too_few_user_inducing_points_warn(self):
        rng = np.random.default_rng(1623)
        X = np.sort(rng.uniform(-3, 3, 80))[:, None]
        y = np.sin(2 * X[:, 0])
        with pytest.warns(RuntimeWarning, match="inducing points"):
            gp.VFE(RBFKernel(0.5), np.array([[0.0], [1.0], [2.0]]), noise=0.05).fit(X, y)
        m = gp.VFE(RBFKernel(0.5), np.linspace(-3, 3, 40)[:, None], noise=0.05).fit(X, y)
        assert m.trace_residual_ < 0.05


class TestDeepGP:
    def test_single_layer_is_an_ordinary_gp_with_the_fitted_hyperparameters(self):
        rng = np.random.default_rng(1630)
        X = np.sort(rng.uniform(-3, 3, 50))[:, None]
        y = np.sin(X[:, 0]) + 0.1 * rng.normal(size=50)
        d = DeepGP(n_layers=1, noise=0.01, random_state=0).fit(X, y)
        ref = gp.GPRegression(d.kernels_[0], noise=d.noise / d.y_std_ ** 2).fit(
            (X - d.x_mean_) / d.x_std_, (y - d.y_mean_) / d.y_std_)
        Xt = np.linspace(-3, 3, 25)[:, None]
        mu = d.predict(Xt)
        mu_ref = ref.predict((Xt - d.x_mean_) / d.x_std_, return_std=False) * d.y_std_ + d.y_mean_
        np.testing.assert_allclose(mu, mu_ref, atol=1e-8)

    @pytest.mark.parametrize("kinds", [("rbf", "rbf"), ("m52", "m32", "rbf")])
    def test_analytic_gradient_matches_finite_differences(self, kinds):
        from scipy import optimize
        from stochpylib.gaussian_processes import MaternKernel
        from stochpylib.gaussian_processes.deep_gp import _spec
        make = {"rbf": lambda: RBFKernel(1.0), "m52": lambda: MaternKernel(2.5, 1.0),
                "m32": lambda: MaternKernel(1.5, 0.7)}
        kernels = [make[k]() for k in kinds]
        rng = np.random.default_rng(1631)
        n, hd = 20, 2
        Xs = np.sort(rng.normal(size=(n, 1)), 0)
        Y = np.sign(Xs) + 0.1 * rng.normal(size=(n, 1))
        d = DeepGP(kernels=kernels, hidden_dim=hd, noise=0.05)
        specs = [_spec(k) for k in kernels]
        L = len(kernels)
        noises = [0.01] * (L - 1) + [0.05]
        theta = np.concatenate([rng.normal(size=(L - 1) * n * hd), rng.normal(0, 0.3, 2 * L)])
        f = lambda t: d._objective(t, Xs, Y, specs, noises)[0]
        g = d._objective(theta, Xs, Y, specs, noises)[1]
        fd = optimize.approx_fprime(theta, f, 1e-6)
        assert np.max(np.abs(g - fd)) / np.max(np.abs(fd)) < 1e-4

    def test_fit_improves_the_objective_learns_per_layer_hyperparameters_and_is_reproducible(self):
        rng = np.random.default_rng(1632)
        X = np.sort(rng.uniform(0, 3, 60))[:, None]
        y = np.sin(X[:, 0] ** 2) + 0.1 * rng.normal(size=60)
        d = DeepGP(n_layers=2, random_state=3, n_restarts=2, max_iter=150).fit(X, y)
        d_again = DeepGP(n_layers=2, random_state=3, n_restarts=2, max_iter=150).fit(X, y)
        Xt = np.linspace(0, 3, 40)[:, None]
        np.testing.assert_allclose(d.predict(Xt), d_again.predict(Xt))
        p0, p1 = d.kernels_[0].get_params(), d.kernels_[1].get_params()
        assert p0["length_scale"] != p1["length_scale"]
        assert len(d.hidden_) == 1 and d.hidden_[0].shape == (60, 1)
        assert np.allclose(d.hidden_[0].std(axis=0), 1.0)
        yt = np.sin(Xt[:, 0] ** 2)
        rmse = float(np.sqrt(np.mean((d.predict(Xt) - yt) ** 2)))
        assert rmse < 0.5 * float(np.std(yt))
        mu, sd = d.predict(Xt, return_std=True)
        assert np.all(sd > 0) and mu.shape == (40,)
        assert d.objective_ > -1e6 and d.n_iter_ > 0

    def test_two_layer_spelling_and_validation(self):
        d = DeepGP(kernel_latent=RBFKernel(1.0), kernel_observed=gp.MaternKernel(2.5, 0.8),
                   noise_obs=0.02, noise_latent=0.005)
        assert d.n_layers == 2 and d.noise == 0.02 and d.layer_noise == 0.005
        with pytest.raises(ValueError):
            DeepGP(n_layers=0)
        with pytest.raises(ValueError):
            DeepGP(kernels=[gp.PeriodicKernel(1.0, 1.0, 1.0), RBFKernel(1.0)]).fit(
                np.linspace(0, 1, 10), np.zeros(10))

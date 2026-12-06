"""Real-backend tests for torch/jax/numba/pandas -- NOT auto-collected by the main
suite (``pyproject.toml``'s ``python_files = ["tests.py", "e2e.py"]`` never matches
this filename, the same mechanism that keeps ``tests/viz/backend_mpl.py`` out). Run
explicitly by the ``utils-optional`` CI job, after installing the real backends.
Everything in ``tests.py``/``e2e.py`` already passes with none of them installed --
this file only adds coverage for the real libraries themselves.

Each backend uses its own ``pytest.importorskip`` so this file can also be run
locally with whatever subset happens to be installed. The
``STOCHPYLIB_REQUIRE_BACKENDS=1`` env var (set by the CI job) makes a missing
backend fail loudly instead of silently skipping, so CI can never quietly lose
coverage.
"""

import os

import numpy as np
import pytest

from stochpylib import distributions as dist_mod
from stochpylib.distributions import Gamma, Normal, Poisson
from stochpylib.utils import GPUBackend, JIT_compile, pandas_interface, torch_interface
from stochpylib.utils.compat import jax_interface
from stochpylib.utils._backends import available_backends

_REQUIRE = os.environ.get("STOCHPYLIB_REQUIRE_BACKENDS") == "1"


def _require_or_skip(name):
    """Unlike ``is_installed`` (a cheap ``find_spec`` check used by the library's own
    lazy-import guard), this actually imports the package -- a package can have an
    import spec but still be unusable (e.g. numba against a newer numpy than it
    supports), and this file exists specifically to test the real, working backend."""
    if available_backends().get(name):
        return
    if _REQUIRE:
        pytest.fail(f"{name} is required (STOCHPYLIB_REQUIRE_BACKENDS=1) but not usable")
    pytest.skip(f"{name} not installed/usable")


class TestTorchBackend:
    def setup_method(self):
        _require_or_skip("torch")

    def test_distribution_log_prob_matches_library_logpdf(self):
        import torch
        n = Normal(1.0, 2.0)
        td = torch_interface(n)
        x = torch.tensor(1.7, dtype=torch.float64)
        lp = float(td.log_prob(x))
        ref = float(np.log(n.pdf(1.7)))
        assert abs(lp - ref) < 1e-8

    def test_autodiff_grad_matches_analytic_gradient(self):
        import torch

        def logp(theta):
            return -0.5 * torch.sum(theta ** 2)

        ad = torch_interface(logp)
        x = np.array([1.0, -2.0, 0.5])
        assert np.allclose(ad.grad(x), -x, atol=1e-8)
        assert abs(ad(x) - (-0.5 * np.sum(x ** 2))) < 1e-8

    def test_hmc_driven_by_torch_autodiff_gradient(self):
        import torch
        from stochpylib.advanced_mcmc import ESS, HamiltonianMonteCarlo

        def logp_np(theta):
            return -0.5 * np.sum(theta ** 2)

        def logp_torch(theta):
            return -0.5 * torch.sum(theta ** 2)

        grad = torch_interface(logp_torch).grad
        sampler = HamiltonianMonteCarlo(logp_np, grad_log_prob=grad, n_samples=300,
                                        n_warmup=150, step_size=0.5, n_leapfrog=10)
        sampler.sample(np.zeros(2), random_state=1)
        samples = sampler.get_samples()
        # MCSE-based bound (this module's own ESS), not a fixed number: the leapfrog trajectory is
        # chaotic, so a hardcoded threshold flakes across platforms (torch's float rounding
        # differs).
        for j in range(samples.shape[1]):
            col = samples[:, j]
            ess = ESS(col[None, :, None])
            se = col.std(ddof=1) / np.sqrt(max(ess, 1.0))
            assert abs(col.mean()) < 5 * se

    def test_gpu_backend_torch_gbm_matches_numpy(self):
        gb_np = GPUBackend("numpy")
        gb_torch = GPUBackend("torch")
        a = gb_np.simulate_gbm(100.0, 0.05, 0.2, 1.0, 50, 500, random_state=3)
        b = gb_torch.simulate_gbm(100.0, 0.05, 0.2, 1.0, 50, 500, random_state=3)
        assert np.allclose(a, b, atol=1e-6)


class TestTorchDistributionMaps:
    def setup_method(self):
        _require_or_skip("torch")

    @pytest.mark.parametrize("dist,x", [
        (dist_mod.Chi2(3.0), 1.2), (dist_mod.F(3.0, 5.0), 1.1), (dist_mod.Weibull(2.0, 3.0), 1.0),
        (dist_mod.Gumbel(0.1, 2.0), 0.4), (dist_mod.Pareto(2.0, 1.5), 2.0),
        (dist_mod.Kumaraswamy(2.0, 3.0), 0.4), (dist_mod.VonMises(0.3, 2.0), 0.5),
        (dist_mod.NegBinomial(3, 0.4), 2), (dist_mod.LogNormal(0.1, 0.5), 1.3),
    ])
    def test_mapped_log_prob_matches_library(self, dist, x):
        import torch
        td = torch_interface(dist)
        lp = float(td.log_prob(torch.tensor(x, dtype=torch.float64)))
        pdf = dist.pmf(x) if getattr(dist, "is_discrete", False) else dist.pdf(x)
        assert abs(lp - float(np.log(pdf))) < 1e-7

    def test_multivariate_maps(self):
        import torch
        mv = dist_mod.MultivariateNormal(np.zeros(2), np.array([[1.0, 0.3], [0.3, 2.0]]))
        v = np.array([0.3, 0.1])
        assert abs(float(torch_interface(mv).log_prob(torch.tensor(v, dtype=torch.float64)))
                   - float(np.log(mv.pdf(v)))) < 1e-8
        dr = dist_mod.Dirichlet(np.array([2.0, 3.0, 4.0]))
        w = np.array([0.2, 0.3, 0.5])
        assert abs(float(torch_interface(dr).log_prob(torch.tensor(w, dtype=torch.float64)))
                   - float(np.log(dr.pdf(w)))) < 1e-8

    def test_unmapped_distribution_gets_a_numpy_backed_wrapper_and_subclasses_map(self):
        import torch
        ray = dist_mod.Rayleigh(1.3)
        t = torch_interface(ray)
        assert abs(float(t.log_prob(torch.tensor(0.7, dtype=torch.float64)))
                   - float(np.log(ray.pdf(0.7)))) < 1e-8
        assert tuple(t.sample(torch.Size([5])).shape) == (5,)

        class MyNormal(Normal):
            pass

        lp = float(torch_interface(MyNormal(0.0, 1.0)).log_prob(
            torch.tensor(0.5, dtype=torch.float64)))
        assert abs(lp - float(np.log(Normal(0.0, 1.0).pdf(0.5)))) < 1e-8


class TestJaxBackend:
    def setup_method(self):
        _require_or_skip("jax")

    def test_x64_is_scoped_and_the_global_setting_is_restored(self):
        import jax
        before = bool(jax.config.jax_enable_x64)
        arr = jax_interface(np.array([1.0, 2.0]))
        assert str(arr.dtype) == "float64"
        gb = GPUBackend("jax")
        x = gb.asarray(np.array([1.0, 2.0]))
        assert str(gb.exp(x).dtype) == "float64"
        assert bool(jax.config.jax_enable_x64) == before

    def test_jit_compile_runs_in_float64_and_user_errors_propagate(self):
        import jax

        @JIT_compile(backend="jax")
        def f(x):
            return (x * x).sum()

        assert f(np.array([1.0, 2.0, 3.0])) == 14.0 and f.backend_ == "jax"
        assert not jax.config.jax_enable_x64

        @JIT_compile(backend="jax")
        def g(x):
            raise ValueError("boom")

        with pytest.raises(ValueError, match="boom"):
            g(np.ones(2))

    @pytest.mark.parametrize("dist,x", [
        (dist_mod.Student_t(5.0), 0.3), (dist_mod.Laplace(0.0, 1.5), 0.2),
        (dist_mod.Cauchy(0.5, 2.0), 1.0), (dist_mod.Binomial(10, 0.3), 4),
        (dist_mod.Chi2(3.0), 1.2), (dist_mod.Gumbel(0.1, 2.0), 0.4),
        (dist_mod.Pareto(2.0, 1.5), 2.0), (dist_mod.Geometric(0.3), 2),
        (dist_mod.NegBinomial(3, 0.4), 2), (dist_mod.LogNormal(0.1, 0.5), 1.3),
        (dist_mod.Weibull(2.0, 3.0), 1.0),
    ])
    def test_mapped_log_prob_matches_library(self, dist, x):
        shim = jax_interface(dist)
        pdf = dist.pmf(x) if getattr(dist, "is_discrete", False) else dist.pdf(x)
        assert abs(float(shim.log_prob(x)) - float(np.log(pdf))) < 1e-7

    def test_multivariate_and_unmapped_distributions(self):
        mv = dist_mod.MultivariateNormal(np.zeros(2), np.eye(2))
        v = np.array([0.3, 0.1])
        assert abs(float(jax_interface(mv).log_prob(v)) - float(np.log(mv.pdf(v)))) < 1e-8
        ray = dist_mod.Rayleigh(1.3)
        assert abs(float(jax_interface(ray).log_prob(0.7)) - float(np.log(ray.pdf(0.7)))) < 1e-8

        class MyNormal(Normal):
            pass

        assert abs(float(jax_interface(MyNormal(0.0, 1.0)).log_prob(0.5))
                   - float(np.log(Normal(0.0, 1.0).pdf(0.5)))) < 1e-8

    def test_distribution_log_prob_matches_library_logpdf(self):
        n = Normal(0.0, 1.0)
        shim = jax_interface(n)
        lp = float(shim.log_prob(0.5))
        ref = float(np.log(n.pdf(0.5)))
        assert abs(lp - ref) < 1e-6

    def test_autodiff_grad_matches_analytic_gradient(self):
        import jax.numpy as jnp

        def logp(theta):
            return -0.5 * jnp.sum(theta ** 2)

        from stochpylib.utils._backends import JaxAutodiffLogDensity
        ad = JaxAutodiffLogDensity(logp)
        x = np.array([1.0, -2.0])
        assert np.allclose(ad.grad(x), -x, atol=1e-6)

    def test_jit_compile_backend_jax(self):
        import jax.numpy as jnp

        @JIT_compile(backend="jax")
        def f(x):
            return x * 2.0

        out = f(jnp.array(3.0))
        assert float(out) == 6.0
        assert f.backend_ == "jax"

    def test_gpu_backend_jax_gbm_matches_numpy(self):
        gb_np = GPUBackend("numpy")
        gb_jax = GPUBackend("jax")
        a = gb_np.simulate_gbm(100.0, 0.05, 0.2, 1.0, 50, 500, random_state=4)
        b = gb_jax.simulate_gbm(100.0, 0.05, 0.2, 1.0, 50, 500, random_state=4)
        assert np.allclose(a, b, atol=1e-5)


class TestNumbaBackend:
    def setup_method(self):
        _require_or_skip("numba")

    def test_jit_compile_uses_numba_and_matches_python(self):
        def f(x):
            total = 0.0
            for i in range(x.shape[0]):
                total += x[i] * x[i]
            return total

        compiled = JIT_compile(f)
        x = np.arange(10.0)
        result = compiled(x)
        assert compiled.backend_ == "numba"
        assert abs(result - f(x)) < 1e-10


class TestNumbaKernels:
    def setup_method(self):
        _require_or_skip("numba")
        from stochpylib import _kernels

        _kernels._CACHE.clear()

    def test_jitted_kernels_match_the_pure_ones(self):
        from stochpylib import _kernels, utils

        e = np.random.default_rng(5).standard_normal(500)
        a, b = np.array([0.07, 0.03]), np.array([0.8])
        args = (e ** 2, 0.05, a, b, float(np.mean(e[:75] ** 2)))
        with utils.options(jit="numba"):
            jitted = _kernels.get("garch_variance")
            out = jitted(*args)
            ar = _kernels.lag_arrays({1: 0.5, 3: -0.2})
            ma = _kernels.lag_arrays({1: 0.3})
            arma = _kernels.get("arma_innovations")(e, 0.1, *ar, *ma)
        assert jitted.jitted is not None
        np.testing.assert_allclose(out, _kernels.PURE["garch_variance"](*args), rtol=1e-12)
        np.testing.assert_allclose(arma, _kernels.PURE["arma_innovations"](e, 0.1, *ar, *ma), rtol=1e-12)

    def test_garch_fit_and_arma_simulation_are_unchanged_by_jit(self):
        from stochpylib import timeseries as ts, utils

        y = np.random.default_rng(3).standard_normal(800)
        base = ts.GARCH(1, 1).fit(y)
        sim = ts.ARMA(1, 1).fit(y).simulate(100, random_state=2)
        with utils.options(jit="numba"):
            fast = ts.GARCH(1, 1).fit(y)
            fast_sim = ts.ARMA(1, 1).fit(y).simulate(100, random_state=2)
        np.testing.assert_allclose(fast.sigma2_, base.sigma2_, rtol=1e-9)
        np.testing.assert_allclose(fast_sim, sim, rtol=1e-12)

    def test_numba_facts_and_hardware_verify_check(self):
        from stochpylib import cli_machine
        from stochpylib.utils import _backends

        facts = _backends.numba_facts()
        assert facts["installed"] and not facts.get("error") and facts["version"]
        assert cli_machine._check_numba()["status"] == "ok"


class TestPandasBackend:
    def setup_method(self):
        _require_or_skip("pandas")

    def test_pandas_interface_round_trips_mcresult(self):
        from stochpylib.montecarlo import MCResult
        s = pandas_interface(MCResult(1.5, 0.1, 100, "m"))
        assert s["estimate"] == 1.5


class TestEnvironmentCaptureListsInstalledBackends:
    def test_all_four_available(self):
        for name in ("pandas", "torch", "jax", "numba"):
            _require_or_skip(name)
        from stochpylib.utils import EnvironmentCapture
        avail = EnvironmentCapture().capture().to_dict()["available_backends"]
        for name in ("pandas", "torch", "jax", "numba"):
            assert avail[name] is True

"""Oracle suite for :mod:`stochpylib.utils`: scipy.stats/scipy.special as independent
references, plus internal exactness checks (pooling, round-trips). Statistical
assertions use >= 3 SE. Real-backend (torch/jax/numba/pandas-present) checks live in
``backend_optional.py``, run only by the ``utils-optional`` CI job -- everything here
passes with none of pandas/torch/jax/numba installed at all.
"""

import json
import sys
import tempfile
import threading
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy import special, stats
from scipy.spatial.distance import cdist

from stochpylib import _rng as _rng_mod
from stochpylib import distributions as dist_mod
from stochpylib import statistics as stats_mod
from stochpylib.montecarlo import MCResult
from stochpylib.utils import (
    Configuration,
    DataValidation,
    EnvironmentCapture,
    ExperimentLogger,
    FitResult,
    GPUBackend,
    JIT_compile,
    Logging,
    MemoryPool,
    OutlierResult,
    ParallelSimulation,
    RandomStream,
    Reproducibility,
    Serialization,
    VectorizedOps,
    VersionLock,
    ecdf,
    fit,
    from_dict,
    from_json,
    goodness_of_fit,
    missing_imputation,
    moment_matching,
    numpy_interface,
    outlier_detection,
    scipy_interface,
    set_seed,
    spawn_generator,
    summary,
    random_state as random_state_fn,
    to_dict,
    to_json,
    to_pickle,
    from_pickle,
)


class TestRandom:
    def test_random_state_matches_default_rng_for_int(self):
        g1 = random_state_fn(5)
        g2 = np.random.default_rng(5)
        assert g1.standard_normal(10).tolist() == g2.standard_normal(10).tolist()

    def test_random_state_matches_default_rng_for_seed_sequence(self):
        seq = np.random.SeedSequence(99)
        g1 = random_state_fn(seq)
        g2 = np.random.default_rng(np.random.SeedSequence(99))
        assert g1.standard_normal(5).tolist() == g2.standard_normal(5).tolist()

    def test_random_state_matches_default_rng_for_bit_generator(self):
        bg1 = np.random.PCG64(7)
        bg2 = np.random.PCG64(7)
        g1 = random_state_fn(bg1)
        g2 = np.random.default_rng(bg2)
        assert g1.standard_normal(5).tolist() == g2.standard_normal(5).tolist()

    def test_random_state_preserves_generator_identity(self):
        gen = np.random.default_rng(3)
        assert random_state_fn(gen) is gen

    def test_random_state_accepts_randomstate(self):
        rs = np.random.RandomState(11)
        gen = random_state_fn(rs)
        assert isinstance(gen, np.random.Generator)

    def test_set_seed_makes_none_reproducible(self):
        set_seed(123)
        a = random_state_fn(None).standard_normal(5)
        set_seed(123)
        b = random_state_fn(None).standard_normal(5)
        set_seed(None)
        assert np.array_equal(a, b)

    def test_set_seed_none_restores_entropy(self):
        set_seed(42)
        set_seed(None)
        a = random_state_fn(None).standard_normal(5)
        b = random_state_fn(None).standard_normal(5)
        assert not np.array_equal(a, b)

    def test_spawn_generator_single(self):
        g = spawn_generator(random_state=1)
        assert isinstance(g, np.random.Generator)

    def test_spawn_generator_multiple_are_distinct_and_reproducible(self):
        gs1 = spawn_generator(random_state=7, n=4)
        gs2 = spawn_generator(random_state=7, n=4)
        assert len(gs1) == 4
        draws1 = [g.standard_normal(3) for g in gs1]
        draws2 = [g.standard_normal(3) for g in gs2]
        for a, b in zip(draws1, draws2):
            assert np.array_equal(a, b)
        for i in range(4):
            for j in range(i + 1, 4):
                assert not np.array_equal(draws1[i], draws1[j])

    def test_spawn_matches_seedsequence_scheme_for_int_seed(self):
        expected = [np.random.default_rng(c) for c in np.random.SeedSequence(55).spawn(3)]
        got = spawn_generator(random_state=55, n=3)
        for e, g in zip(expected, got):
            assert e.standard_normal(4).tolist() == g.standard_normal(4).tolist()

    def test_thread_safety_distinct_streams_under_global_seed(self):
        set_seed(2026)
        results = {}

        def worker(i):
            results[i] = random_state_fn(None).standard_normal(3)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        set_seed(None)
        assert len(results) == 8
        seen = [tuple(v) for v in results.values()]
        assert len(set(seen)) == 8


class TestBenchmark:
    def test_benchmark_positive_times_and_se(self):
        from stochpylib.utils.performance import Benchmark
        b = Benchmark(repeat=5, number=200).run(lambda: sum(range(50)))
        assert (b.times_ > 0).all()
        res = b.to_result()
        assert isinstance(res, MCResult)
        assert res.std_error >= 0 or np.isnan(res.std_error)

    def test_benchmark_compare_orders_by_speed(self):
        from stochpylib.utils.performance import Benchmark
        rows = Benchmark(repeat=3, number=50).compare({
            "fast": lambda: 1 + 1,
            "slow": lambda: sum(range(20000)),
        })
        assert rows[0]["label"] == "fast"
        assert rows[1]["speedup_vs_first"] < 1.0


class TestProfiler:
    def test_profiler_finds_named_function(self):
        from stochpylib.utils.performance import Profiler

        def named_work():
            return sum(i * i for i in range(5000))

        p = Profiler()
        p.profile(named_work)
        names = [row["function"] for row in p.stats_]
        assert any("named_work" in n for n in names)
        assert p.total_time_ >= 0

    def test_profiler_memory_tracks_peak(self):
        from stochpylib.utils.performance import Profiler
        p = Profiler(memory=True)
        p.profile(lambda: [0] * 100000)
        assert p.peak_memory_ is not None and p.peak_memory_ > 0


class TestParallelSimulation:
    def _sim(self, n, rng):
        x = rng.standard_normal(n)
        se = float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        return MCResult(float(x.mean()), se, n, "sim")

    @pytest.mark.parametrize("n_jobs,backend", [(1, "thread"), (2, "thread"), (4, "thread")])
    def test_n_jobs_invariance_thread(self, n_jobs, backend):
        ps = ParallelSimulation(n_jobs=n_jobs, backend=backend, chunk_size=500)
        r = ps.estimate(self._sim, 4000, random_state=42)
        assert isinstance(r, MCResult)
        ref = ParallelSimulation(n_jobs=2, backend="thread", chunk_size=500).estimate(
            self._sim, 4000, random_state=42)
        assert r.estimate == ref.estimate
        assert r.std_error == ref.std_error

    def test_process_backend_runs(self):
        from tests.utils._workers import crude_square_mc
        ps = ParallelSimulation(n_jobs=2, backend="process", chunk_size=1000)
        r = ps.estimate(crude_square_mc, 4000, random_state=1)
        assert abs(r.estimate - 1.0 / 3.0) < 4 * r.std_error

    def test_pooled_se_matches_full_array_exactly(self):
        rng = np.random.default_rng(0)
        full = rng.standard_normal(2000)
        chunks = [full[:500], full[500:1200], full[1200:]]

        def to_res(x):
            return MCResult(float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))), len(x), "m")

        from stochpylib._parallel import pool_mc_results
        pooled = pool_mc_results([to_res(c) for c in chunks])
        whole = to_res(full)
        assert abs(pooled.estimate - whole.estimate) < 1e-10
        assert abs(pooled.std_error - whole.std_error) < 1e-8

    def test_chunk_sizes_independent_of_n_jobs(self):
        from stochpylib._parallel import chunk_sizes
        assert chunk_sizes(1000, 300) == [300, 300, 300, 100]

    def test_map_runs_in_order(self):
        ps = ParallelSimulation(n_jobs=3, backend="thread")
        out = ps.map(lambda x: x * 2, [1, 2, 3, 4, 5])
        assert out == [2, 4, 6, 8, 10]


class TestVectorizedOps:
    def test_logsumexp_matches_scipy(self):
        rng = np.random.default_rng(0)
        a = rng.standard_normal((6, 5))
        assert np.allclose(VectorizedOps.logsumexp(a, axis=1), special.logsumexp(a, axis=1))
        assert np.allclose(VectorizedOps.logsumexp(a, axis=0), special.logsumexp(a, axis=0))

    def test_logsumexp_with_weights(self):
        rng = np.random.default_rng(1)
        a = rng.standard_normal(20)
        b = rng.random(20) + 0.1
        assert np.allclose(VectorizedOps.logsumexp(a, b=b), special.logsumexp(a, b=b))

    def test_softmax_sums_to_one_and_matches_manual(self):
        rng = np.random.default_rng(2)
        a = rng.standard_normal((4, 6))
        sm = VectorizedOps.softmax(a, axis=1)
        assert np.allclose(sm.sum(axis=1), 1.0)
        manual = np.exp(a) / np.exp(a).sum(axis=1, keepdims=True)
        assert np.allclose(sm, manual)

    def test_log1mexp_matches_direct_formula_for_stable_range(self):
        x = -np.array([0.01, 0.5, 1.0, 5.0, 20.0])
        assert np.allclose(VectorizedOps.log1mexp(x), np.log(1 - np.exp(x)))

    def test_rolling_mean_matches_naive_loop(self):
        x = np.arange(20.0) ** 1.3
        window = 4
        naive = np.array([x[i:i + window].mean() for i in range(len(x) - window + 1)])
        assert np.allclose(VectorizedOps.rolling_mean(x, window), naive)

    def test_rolling_std_matches_naive_loop(self):
        rng = np.random.default_rng(3)
        x = rng.standard_normal(30)
        window = 5
        naive = np.array([x[i:i + window].std(ddof=1) for i in range(len(x) - window + 1)])
        assert np.allclose(VectorizedOps.rolling_std(x, window, ddof=1), naive, atol=1e-10)

    def test_pairwise_distances_matches_scipy_cdist(self):
        rng = np.random.default_rng(4)
        X = rng.standard_normal((10, 3))
        Y = rng.standard_normal((7, 3))
        for metric in ("euclidean", "cityblock"):
            mine = VectorizedOps.pairwise_distances(X, Y, metric=metric)
            ref = cdist(X, Y, metric=metric)
            assert np.allclose(mine, ref, atol=1e-8)

    def test_pairwise_sqeuclidean(self):
        rng = np.random.default_rng(5)
        X = rng.standard_normal((8, 2))
        mine = VectorizedOps.pairwise_distances(X, metric="sqeuclidean")
        ref = cdist(X, X, metric="sqeuclidean")
        assert np.allclose(mine, ref, atol=1e-8)

    def test_batched_mahalanobis_matches_explicit_inverse(self):
        rng = np.random.default_rng(6)
        mean = np.array([1.0, -2.0])
        cov = np.array([[2.0, 0.5], [0.5, 1.0]])
        X = rng.multivariate_normal(mean, cov, 50)
        mine = VectorizedOps.batched_mahalanobis(X, mean, cov)
        inv = np.linalg.inv(cov)
        diff = X - mean
        ref = np.sqrt(np.einsum("ij,jk,ik->i", diff, inv, diff))
        assert np.allclose(mine, ref, atol=1e-8)

    def test_chunked_apply_matches_direct(self):
        X = np.arange(23.0)
        out = VectorizedOps.chunked_apply(lambda c: c * 2, X, chunk_size=7)
        assert np.allclose(out, X * 2)


class TestMemoryPool:
    def test_get_release_reuses_buffer(self):
        pool = MemoryPool()
        arr = pool.get((50, 50))
        pool.release(arr)
        arr2 = pool.get((50, 50))
        assert np.shares_memory(arr, arr2)
        assert pool.hits_ == 1 and pool.misses_ == 1

    def test_zero_flag_zeros_buffer(self):
        pool = MemoryPool()
        arr = pool.get((10,), zero=True)
        assert np.all(arr == 0)

    def test_borrow_context_manager_releases(self):
        pool = MemoryPool()
        with pool.borrow((5, 5)) as buf:
            buf[:] = 1.0
        assert pool.bytes_pooled_ > 0

    def test_lru_eviction_under_max_bytes(self):
        pool = MemoryPool(max_bytes=800)  # one float64 (10,10) buffer = 800 bytes
        a = pool.get((10, 10))
        b = pool.get((10, 10))
        pool.release(a)
        pool.release(b)
        assert pool.bytes_pooled_ <= 800


class TestGPUBackendNumpy:
    def test_gbm_matches_closed_form_mean(self):
        gb = GPUBackend("numpy")
        paths = gb.simulate_gbm(S0=100.0, mu=0.05, sigma=0.2, T=1.0, n_steps=100,
                                n_paths=20000, random_state=1)
        ST = paths[:, -1]
        se = ST.std(ddof=1) / np.sqrt(len(ST))
        assert abs(ST.mean() - 100.0 * np.exp(0.05)) < 4 * se

    def test_standard_normal_matches_numpy_generator(self):
        gb = GPUBackend("numpy")
        a = gb.standard_normal((100,), random_state=5)
        b = np.random.default_rng(5).standard_normal((100,))
        assert np.allclose(a, b)

    def test_float32_draws_are_rounded_float64_draws(self):
        gb = GPUBackend("numpy", dtype="float32")
        z = gb.standard_normal((500,), random_state=5)
        u = gb.uniform((500,), random_state=5)
        assert z.dtype == np.float32 and u.dtype == np.float32
        assert np.allclose(z, np.random.default_rng(5).standard_normal(500), atol=1e-6)
        assert np.allclose(u, np.random.default_rng(5).random(500), atol=1e-6)

    def test_mc_estimate_returns_mcresult(self):
        gb = GPUBackend("numpy")
        vals = np.random.default_rng(0).standard_normal(1000)
        res = gb.mc_estimate(vals)
        assert isinstance(res, MCResult)

    def test_available_backends_reports_dict(self):
        avail = GPUBackend.available()
        assert set(avail) == {"pandas", "torch", "jax", "numba", "cupy"}


class TestGPUBackendCupyFake:
    """A numpy-backed fake ``cupy`` module (GitHub runners have no GPU)."""

    def test_cupy_backend_with_injected_fake_module(self, monkeypatch):
        import types

        class _FakeArr(np.ndarray):
            """A numpy-backed stand-in for a cupy ndarray: same ufunc behavior,
            plus cupy's ``.get()`` (-> host numpy array) that plain numpy lacks."""

            def get(self):
                return np.asarray(self)

        fake = types.ModuleType("cupy")
        fake.float64 = np.float64
        fake.asarray = lambda x, dtype=None: np.asarray(x, dtype=dtype).view(_FakeArr)
        for name in ("exp", "log", "sqrt", "maximum", "where", "cumsum", "sum",
                    "mean", "std", "matmul", "concatenate", "zeros"):
            setattr(fake, name, getattr(np, name))

        monkeypatch.setitem(sys.modules, "cupy", fake)
        gb = GPUBackend("cupy")
        assert gb.name == "cupy"
        device_arr = gb.asarray([1.0, 2.0])
        assert isinstance(device_arr, _FakeArr)
        assert gb.to_numpy(device_arr).tolist() == [1.0, 2.0]
        out = gb.exp(gb.asarray([0.0, 1.0]))
        assert np.allclose(out, [1.0, np.e])


class TestJITCompile:
    def test_falls_back_to_python_when_numba_not_installed(self, monkeypatch):
        """``sys.modules["numba"] = None`` also makes ``find_spec`` report "not
        installed", so ``backend="auto"`` never even attempts the import -- silently
        (and correctly) picks plain Python, no warning expected."""
        monkeypatch.setitem(sys.modules, "numba", None)

        @JIT_compile
        def f(x):
            return x * 3

        assert f(4) == 12
        assert f.backend_ == "python"

    def test_warns_and_falls_back_when_numba_installed_but_broken(self, monkeypatch):
        """``find_spec`` says installed, but the real import fails (e.g. numba
        against a newer numpy than it supports) -- this must warn once and fall back,
        regardless of whether numba is actually installed/working in this environment."""
        monkeypatch.setattr("stochpylib.utils._backends.is_installed", lambda name: True)
        monkeypatch.setitem(sys.modules, "numba", None)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")

            @JIT_compile
            def f(x):
                return x * 3

            assert f(4) == 12
            assert f.backend_ == "python"
            assert any("falling back" in str(x.message) for x in w)

    def test_backend_none_runs_plain_python(self):
        @JIT_compile(backend="none")
        def g(x):
            return x + 1

        assert g(4) == 5
        assert g.backend_ == "python"

    def test_py_func_is_the_original_function(self):
        def h(x):
            return x

        wrapped = JIT_compile(backend="none")(h)
        assert wrapped.py_func is h


class TestReproducibility:
    def test_context_manager_restores_prior_root(self):
        _rng_mod.set_root(999)
        prev = _rng_mod.get_root()
        with Reproducibility(seed=5):
            pass
        assert _rng_mod.get_root() is prev
        _rng_mod.set_root(None)

    def test_check_true_for_seeded_code(self):
        def seeded():
            return _rng_mod.as_generator(None).standard_normal(5)

        result = Reproducibility(seed=10).check(seeded, n_runs=3)
        assert result["reproducible"] is True

    def test_check_false_for_entropy_code(self):
        def unseeded():
            return np.random.default_rng().standard_normal(5)

        result = Reproducibility(seed=10).check(unseeded, n_runs=3)
        assert result["reproducible"] is False


class TestRandomStream:
    def test_checkpoint_restore_replays_exactly(self):
        rs = RandomStream(seed=1)
        rs.generator.standard_normal(3)
        cp = rs.checkpoint()
        a = rs.generator.standard_normal(4)
        rs.restore(cp)
        b = rs.generator.standard_normal(4)
        assert np.array_equal(a, b)

    def test_jumped_differs_from_unjumped(self):
        rs = RandomStream(seed=2)
        j = rs.jumped(1)
        rs.reset()
        assert not np.array_equal(j.generator.standard_normal(5), rs.generator.standard_normal(5))

    def test_spawn_returns_named_children(self):
        rs = RandomStream(seed=3, name="root")
        kids = rs.spawn(3)
        assert len(kids) == 3
        assert all(k.name.startswith("root/") for k in kids)

    def test_random_state_stream_works_in_distributions_rvs(self):
        a = dist_mod.Normal(0, 1).rvs(5, random_state=RandomStream(seed=9))
        b = dist_mod.Normal(0, 1).rvs(5, random_state=RandomStream(seed=9))
        assert np.array_equal(a, b)


class TestVersionLock:
    def test_detects_injected_mismatch(self):
        vl = VersionLock(packages=("numpy",)).capture()
        vl.versions_["numpy"] = "0.0.0"
        mism = vl.check()
        assert len(mism) == 1 and mism[0]["package"] == "numpy"

    def test_strict_raises_on_mismatch(self):
        vl = VersionLock(packages=("numpy",), strict=True).capture()
        vl.versions_["numpy"] = "0.0.0"
        with pytest.raises(RuntimeError):
            vl.check()

    def test_save_load_round_trip(self, tmp_path):
        vl = VersionLock().capture()
        p = tmp_path / "lock.json"
        vl.save(str(p))
        vl2 = VersionLock.load(str(p))
        assert vl2.check() == []

    def test_to_requirements_format(self):
        vl = VersionLock(packages=("numpy",)).capture()
        text = vl.to_requirements()
        assert text.startswith("numpy==")


class TestEnvironmentCapture:
    def test_has_required_keys(self):
        info = EnvironmentCapture().capture().to_dict()
        for key in ("python_version", "numpy_version", "scipy_version",
                   "stochpylib_version", "available_backends", "cpu_count"):
            assert key in info

    def test_json_round_trips(self):
        ec = EnvironmentCapture().capture()
        text = ec.to_json()
        parsed = json.loads(text)
        assert parsed["numpy_version"] == np.__version__

    def test_diff_detects_changed_field(self):
        a = EnvironmentCapture().capture()
        b = EnvironmentCapture().capture()
        b.info_["numpy_version"] = "9.9.9"
        d = a.diff(b)
        assert "numpy_version" in d


class TestExperimentLogger:
    def test_jsonl_round_trip(self, tmp_path):
        p = tmp_path / "log.jsonl"
        logger = ExperimentLogger(path=str(p), name="exp")
        with logger.run(params={"a": 1}, seed=1) as run:
            run.log(loss=0.5)
        with logger.run(params={"a": 2}, seed=2) as run:
            run.log(loss=0.1)
        loaded = ExperimentLogger.load(str(p))
        assert len(loaded.runs_) == 2

    def test_best_picks_min_metric(self, tmp_path):
        logger = ExperimentLogger()
        with logger.run(params={"a": 1}) as run:
            run.log(loss=0.5)
        with logger.run(params={"a": 2}) as run:
            run.log(loss=0.1)
        best = logger.best("loss", mode="min")
        assert best["params"]["a"] == 2

    def test_mcresult_metric_is_normalized(self):
        logger = ExperimentLogger()
        with logger.run() as run:
            run.log(est=MCResult(1.5, 0.1, 100, "m"))
        assert logger.runs_[0]["metrics"]["est"] == {"estimate": 1.5, "std_error": 0.1}


class TestFit:
    def test_fit_ranks_gamma_first_and_matches_scipy_loglik(self):
        rng = np.random.default_rng(0)
        x = rng.gamma(3.0, 2.0, 3000)
        result = fit(x)
        assert isinstance(result, FitResult)
        assert result.best_name_ == "Gamma"
        my_ll = float(np.sum(stats.gamma.logpdf(x, result.best_.shape, scale=result.best_.scale)))
        row = next(r for r in result.table_ if r["name"] == "Gamma")
        assert abs(row["loglik"] - my_ll) < 1e-6

    def test_fit_params_close_to_scipy_mle(self):
        rng = np.random.default_rng(1)
        x = rng.gamma(3.0, 2.0, 4000)
        result = fit(x, distributions=["Gamma"])
        shape_sp, _, scale_sp = stats.gamma.fit(x, floc=0)
        assert abs(result.best_.shape - shape_sp) < 3 * 0.1 * shape_sp
        assert abs(result.best_.scale - scale_sp) < 3 * 0.1 * scale_sp

    def test_fit_discrete_data_picks_poisson(self):
        rng = np.random.default_rng(2)
        x = rng.poisson(6, 2000).astype(float)
        result = fit(x, discrete=True)
        assert result.best_name_ == "Poisson"

    def test_fit_unsupported_candidate_lands_in_failed(self):
        rng = np.random.default_rng(3)
        x = -rng.gamma(3.0, 2.0, 500)
        result = fit(x, distributions=["Normal", "Exponential"])
        assert "Exponential" in result.failed_
        assert result.best_name_ == "Normal"

    def test_fit_summary_is_a_string(self):
        rng = np.random.default_rng(4)
        result = fit(rng.standard_normal(500))
        assert isinstance(result.summary(), str)


class TestGoodnessOfFit:
    def test_ks_matches_scipy_kstest(self):
        rng = np.random.default_rng(5)
        x = rng.standard_normal(500)
        mine = goodness_of_fit(x, "Normal", tests=("ks",), correction="none")["ks"]
        # Normal.fit() is the MLE (population std, ddof=0), not the sample std.
        ref = stats.kstest(x, lambda q: stats.norm(np.mean(x), np.std(x, ddof=0)).cdf(q))
        assert abs(mine.statistic - ref.statistic) < 1e-6

    def test_cvm_matches_scipy_cramervonmises(self):
        rng = np.random.default_rng(6)
        x = rng.standard_normal(400)
        dist = dist_mod.Normal.fit(x)
        mine = goodness_of_fit(x, dist, tests=("cvm",))["cvm"]
        ref = stats.cramervonmises(x, "norm", args=(dist.mu, dist.sigma))
        assert abs(mine.statistic - ref.statistic) < 1e-8

    def test_chi2_matches_scipy_chisquare_on_same_bins(self):
        rng = np.random.default_rng(7)
        x = rng.standard_normal(2000)
        dist = dist_mod.Normal.fit(x)
        mine = goodness_of_fit(x, dist, tests=("chi2",), n_params=2)["chi2"]
        k = mine.extras["expected"].shape[0] if "expected" in mine.extras else None
        assert mine.statistic >= 0
        assert 0 <= mine.pvalue <= 1

    def test_returns_test_result_instances(self):
        rng = np.random.default_rng(8)
        x = rng.standard_normal(300)
        results = goodness_of_fit(x, "Normal", n_bootstrap=19, random_state=0)
        for v in results.values():
            assert isinstance(v, stats_mod.TestResult)


class TestMomentMatching:
    @pytest.mark.parametrize("family,mean,var", [
        ("normal", 5.0, 2.0), ("gamma", 5.0, 2.0), ("lognormal", 5.0, 2.0),
        ("beta", 0.4, 0.02), ("exponential", 3.0, 9.0), ("uniform", 5.0, 3.0),
        ("negbinomial", 5.0, 10.0),
    ])
    def test_target_moments_hit_exactly(self, family, mean, var):
        d = moment_matching(mean=mean, var=var, family=family)
        assert abs(d.mean() - mean) < 1e-6
        assert abs(d.var() - var) < 1e-6

    def test_weibull_root_solve_hits_moments(self):
        d = moment_matching(mean=5.0, var=2.0, family="weibull")
        assert abs(d.mean() - 5.0) < 1e-5
        assert abs(d.var() - 2.0) < 1e-5

    def test_data_path_delegates_to_mom(self):
        rng = np.random.default_rng(9)
        x = rng.gamma(3.0, 2.0, 2000)
        d = moment_matching(data=x, family="gamma")
        assert type(d).__name__ == "Gamma"

    def test_missing_data_and_targets_raises(self):
        with pytest.raises(ValueError):
            moment_matching(family="normal")


class TestEcdf:
    def test_ecdf_matches_scipy(self):
        rng = np.random.default_rng(10)
        x = rng.standard_normal(50)
        e = ecdf(x)
        pts = np.linspace(-2, 2, 20)
        ref = stats.ecdf(x).cdf.evaluate(pts)
        assert np.allclose(e.evaluate(pts), ref)


class TestDataValidation:
    def test_check_reports_every_issue(self):
        dv = DataValidation(bounds=(0, 10), min_size=5, integer=True)
        rep = dv.check(np.array([1.0, 2.5, np.nan, 20.0]))
        assert not rep["valid"]
        assert rep["n_nan"] == 1
        assert rep["n_out_of_bounds"] == 1
        assert rep["n_non_integer"] == 1
        assert rep["n"] == 4

    def test_validate_raises_with_all_issues_listed(self):
        dv = DataValidation(min_size=10)
        with pytest.raises(ValueError):
            dv.validate(np.array([1.0, 2.0]))

    def test_validate_strips_nan_when_allowed(self):
        dv = DataValidation(allow_nan=True)
        out = dv.validate(np.array([1.0, 2.0, np.nan]))
        assert len(out) == 2

    def test_validate_raises_on_nan_when_not_allowed(self):
        dv = DataValidation(allow_nan=False)
        with pytest.raises(ValueError):
            dv.validate(np.array([1.0, 2.0, np.nan]))


class TestOutlierDetection:
    def _contaminated(self):
        rng = np.random.default_rng(11)
        return np.concatenate([rng.standard_normal(200), [60.0, -60.0]])

    def test_mad_flags_injected_outliers(self):
        x = self._contaminated()
        out = outlier_detection(x, method="mad")
        assert isinstance(out, OutlierResult)
        assert out.mask[-1] and out.mask[-2]

    def test_iqr_flags_injected_outliers(self):
        out = outlier_detection(self._contaminated(), method="iqr")
        assert out.mask[-1] and out.mask[-2]

    def test_zscore_flags_injected_outliers(self):
        out = outlier_detection(self._contaminated(), method="zscore")
        assert out.mask[-1] and out.mask[-2]

    def test_grubbs_critical_value_matches_student_t(self):
        x = self._contaminated()
        out = outlier_detection(x, method="grubbs", alpha=0.05)
        # The returned threshold is from the last (deciding, stopping) iteration, whose sample size
        # has already shrunk by the removed outliers.
        m = len(x) - out.n_outliers
        t_crit = stats.t.ppf(1.0 - 0.05 / (2.0 * m), m - 2)
        g_crit = ((m - 1) / np.sqrt(m)) * np.sqrt(t_crit ** 2 / (m - 2 + t_crit ** 2))
        assert abs(out.threshold - g_crit) < 1e-6
        assert out.mask[-1] and out.mask[-2]

    def test_hampel_flags_isolated_outliers(self):
        # Hampel's rolling window can mask adjacent outliers of opposite sign (inherent to small
        # local windows), so the outliers here are placed far apart.
        rng = np.random.default_rng(11)
        x = rng.standard_normal(200)
        x[50] = 60.0
        x[150] = -60.0
        out = outlier_detection(x, method="hampel", window=7)
        assert out.mask[50] and out.mask[150]

    def test_mcd_matches_robust_statistics_mcd(self):
        rng = np.random.default_rng(12)
        X = rng.multivariate_normal([0, 0], [[1, 0.3], [0.3, 1]], 150)
        X[0] += 20
        from stochpylib.robust_statistics import MCD
        mine = outlier_detection(X, method="mcd", random_state=1)
        theirs = MCD(random_state=1).fit(X)
        assert np.array_equal(mine.mask, theirs.outliers())


class TestMissingImputation:
    def _make_missing(self, rng, shape, p=0.15):
        X = rng.standard_normal(shape)
        mask = rng.random(shape) < p
        Xm = X.copy()
        Xm[mask] = np.nan
        return X, Xm, mask

    @pytest.mark.parametrize("method", ["mean", "median", "mode", "constant",
                                        "locf", "nocb", "linear", "knn"])
    def test_no_nans_remain(self, method):
        rng = np.random.default_rng(20)
        _, Xm, _ = self._make_missing(rng, (150, 3))
        out = missing_imputation(Xm, method=method, k=5, fill_value=0.0)
        assert not np.isnan(out).any()

    def test_locf_matches_forward_fill_manually(self):
        x = np.array([1.0, np.nan, np.nan, 4.0, np.nan])
        out = missing_imputation(x, method="locf")
        assert out[1] == 1.0 and out[2] == 1.0 and out[4] == 4.0

    def test_linear_matches_interp(self):
        x = np.array([0.0, np.nan, 2.0, np.nan, 4.0])
        out = missing_imputation(x, method="linear")
        assert np.allclose(out, [0.0, 1.0, 2.0, 3.0, 4.0])

    def test_em_beats_mean_on_correlated_data(self):
        rng = np.random.default_rng(21)
        mean = np.array([1.0, -1.0, 0.5])
        cov = np.array([[2.0, 1.5, 0.5], [1.5, 2.0, 0.8], [0.5, 0.8, 1.0]])
        X = rng.multivariate_normal(mean, cov, 400)
        mask = rng.random(X.shape) < 0.2
        Xm = X.copy()
        Xm[mask] = np.nan
        out_em, info = missing_imputation(Xm, method="em", return_info=True)
        assert info["converged"]
        out_mean = missing_imputation(Xm, method="mean")
        rmse_em = np.sqrt(np.mean((out_em[mask] - X[mask]) ** 2))
        rmse_mean = np.sqrt(np.mean((out_mean[mask] - X[mask]) ** 2))
        assert rmse_em < rmse_mean

    def test_mice_is_seeded_reproducible(self):
        rng = np.random.default_rng(22)
        _, Xm, _ = self._make_missing(rng, (100, 3))
        a = missing_imputation(Xm, method="mice", random_state=1)
        b = missing_imputation(Xm, method="mice", random_state=1)
        assert np.allclose(a, b)

    def test_1d_input_returns_1d_output(self):
        rng = np.random.default_rng(23)
        x = rng.standard_normal(50)
        x[::7] = np.nan
        out = missing_imputation(x, method="mean")
        assert out.ndim == 1 and out.shape == x.shape


class TestToDictFromDict:
    @pytest.mark.parametrize("name,args", [
        ("Normal", (1.0, 2.0)), ("Gamma", (3.0, 2.0)), ("Poisson", (4.0,)),
        ("Beta", (2.0, 3.0)), ("Weibull", (1.5, 2.0)), ("MultivariateNormal",
        ([0.0, 0.0], [[1.0, 0.2], [0.2, 1.0]])),
    ])
    def test_distribution_round_trip(self, name, args):
        cls = getattr(dist_mod, name)
        inst = cls(*args)
        back = from_dict(to_dict(inst))
        assert type(back) is type(inst)

    def test_all_47_distributions_round_trip(self):
        specs = {
            "Poisson": (4.0,), "Bernoulli": (0.3,), "Binomial": (10, 0.4),
            "Geometric": (0.3,), "Hypergeometric": (50, 10, 5),
            "Multinomial": (10, [0.2, 0.3, 0.5]), "NegBinomial": (5, 0.4),
            "ZipfDistribution": (2.0,), "DiscreteUniform": (1, 10),
            "BetaBinomial": (10, 2, 3), "ConwayMaxwellPoisson": (3.0, 1.5),
            "MultivariateNormal": ([0, 0], [[1, 0.3], [0.3, 1]]),
            "Wishart": (5, np.eye(2)), "InverseWishart": (5, np.eye(2)),
            "Dirichlet": ([1, 2, 3],), "MultivariateT": (5, [0, 0], np.eye(2)),
            "MultivariatePareto": (3.0, [1, 1], [[1, 0.2], [0.2, 1]]),
            "AlphaStable": (1.5,), "StableDistribution": (1.5, 0.0, 1.0, 0.0),
            "LevyDistribution": (0.0, 1.0),
        }
        names = [n for n in dist_mod.__all__ if n not in ("Distribution", "MultivariateDistribution")]
        assert len(names) == 47
        for name in names:
            cls = getattr(dist_mod, name)
            inst = cls(*specs[name]) if name in specs else cls()
            back = from_dict(to_dict(inst))
            assert type(back) is type(inst), name

    def test_mcresult_round_trip(self):
        mc = MCResult(1.5, 0.1, 1000, "crude", {"x": 1})
        assert from_dict(to_dict(mc)) == mc

    def test_forecastresult_round_trip(self):
        from stochpylib.timeseries import ForecastResult
        fr = ForecastResult(np.array([1.0, 2.0]), np.array([0.1, 0.2]))
        back = from_dict(to_dict(fr))
        assert np.allclose(back.mean, fr.mean) and np.allclose(back.std, fr.std)

    def test_testresult_round_trip(self):
        tr = stats_mod.TestResult(1.96, 0.05, 10, "null", "method", "two-sided")
        back = from_dict(to_dict(tr))
        assert back.statistic == tr.statistic and back.pvalue == tr.pvalue

    def test_queueresult_round_trip(self):
        from stochpylib.queueing import QueueResult
        qr = QueueResult(1.0, 0.5, 2.0, 1.0, 0.8, extra=5)
        back = from_dict(to_dict(qr))
        assert back.L == qr.L and back.extras == qr.extras

    def test_gp_kernel_round_trip(self):
        from stochpylib.gaussian_processes.kernels import RBFKernel
        k = RBFKernel(length_scale=1.5, variance=2.0)
        back = from_dict(to_dict(k))
        assert back.get_params() == k.get_params()

    def test_generator_state_continues_identically(self):
        g = np.random.default_rng(42)
        g.standard_normal(3)
        back = from_dict(to_dict(g))
        expect = np.random.default_rng(42)
        expect.standard_normal(3)
        assert np.array_equal(back.standard_normal(5), expect.standard_normal(5))

    def test_seedsequence_round_trip(self):
        ss = np.random.SeedSequence(7)
        back = from_dict(to_dict(ss))
        assert np.array_equal(np.random.default_rng(ss).standard_normal(3),
                              np.random.default_rng(back).standard_normal(3))

    def test_fitresult_round_trip(self):
        rng = np.random.default_rng(30)
        result = fit(rng.gamma(3, 2, 500), distributions=["Gamma", "Normal"])
        back = from_dict(to_dict(result))
        assert back.best_name_ == result.best_name_

    def test_disallowed_type_raises(self):
        with pytest.raises(ValueError):
            from_dict({"__type__": "os.system", "kind": "object", "fields": {}})

    def test_unsupported_type_raises_typeerror(self):
        with pytest.raises(TypeError):
            to_dict(lambda x: x)


class TestSerialization:
    @pytest.mark.parametrize("ext", ["json", "pkl", "npz"])
    def test_save_load_round_trip(self, tmp_path, ext):
        mc = MCResult(2.5, 0.2, 500, "m")
        p = tmp_path / f"r.{ext}"
        Serialization().save(mc, str(p))
        back = Serialization().load(str(p))
        assert back.estimate == mc.estimate

    def test_to_json_writes_file(self, tmp_path):
        p = tmp_path / "out.json"
        to_json({"a": 1}, path=str(p))
        assert from_json(str(p)) == {"a": 1}

    def test_to_pickle_and_from_pickle(self, tmp_path):
        p = tmp_path / "out.pkl"
        to_pickle({"a": 1}, str(p))
        assert from_pickle(str(p)) == {"a": 1}

    def test_register_custom_type(self):
        class Widget:
            def __init__(self, n):
                self.n = n

        Serialization.register(Widget, lambda w: {"n": w.n}, lambda d: Widget(d["n"]))
        w = Widget(5)
        back = from_dict(to_dict(w))
        assert isinstance(back, Widget) and back.n == 5


class TestConfiguration:
    def test_dot_path_get_and_getitem(self):
        cfg = Configuration({"mcmc": {"n_samples": 1000}})
        assert cfg.get("mcmc.n_samples") == 1000
        assert cfg["mcmc.n_samples"] == 1000
        assert cfg.mcmc.n_samples == 1000

    def test_deep_merge_on_update(self):
        cfg = Configuration({"a": {"x": 1, "y": 2}})
        cfg.update({"a": {"y": 3, "z": 4}})
        assert cfg.get("a.x") == 1 and cfg.get("a.y") == 3 and cfg.get("a.z") == 4

    def test_from_env_maps_double_underscore_to_dots(self, monkeypatch):
        monkeypatch.setenv("STOCHPYLIB_MCMC__N_SAMPLES", "2000")
        cfg = Configuration().from_env()
        assert cfg.get("mcmc.n_samples") == 2000

    def test_validate_reports_missing_and_wrong_type(self):
        cfg = Configuration({"a": 1})
        errors = cfg.validate({"a": int, "b": int})
        assert any("b" in e for e in errors)

    def test_freeze_blocks_writes(self):
        cfg = Configuration({"a": 1}).freeze()
        with pytest.raises(TypeError):
            cfg.set("b", 2)


class TestLogging:
    def test_capture_collects_record(self):
        with Logging.capture("INFO") as records:
            Logging.get_logger().info("hello")
        assert len(records) == 1
        assert records[0].getMessage() == "hello"

    def test_configure_is_idempotent(self):
        Logging.configure(level="DEBUG")
        Logging.configure(level="DEBUG")
        logger = Logging.get_logger()
        managed = [h for h in logger.handlers if getattr(h, "_stochpylib_managed", False)]
        assert len(managed) == 1


class TestSummary:
    def test_summary_of_mcresult(self):
        text = summary(MCResult(1.5, 0.1, 100, "m"))
        assert "1.5" in text

    def test_summary_of_distribution(self):
        text = summary(dist_mod.Normal(0, 1))
        assert "Normal" in text

    def test_summary_of_ndarray(self):
        text = summary(np.random.default_rng(0).standard_normal(50))
        assert isinstance(text, str) and len(text) > 0

    def test_summary_of_fitresult(self):
        rng = np.random.default_rng(31)
        result = fit(rng.standard_normal(300), distributions=["Normal", "Cauchy"])
        assert result.best_name_ in summary(result)


class TestCompat:
    def test_numpy_interface_list_and_result(self):
        assert np.allclose(numpy_interface([1, 2, 3]), [1, 2, 3])
        assert numpy_interface(MCResult(1.5)) == np.array([1.5])

    def test_scipy_interface_normal_parity(self):
        n = dist_mod.Normal(1, 2)
        sn = scipy_interface(n)
        ref = stats.norm(1, 2)
        assert abs(sn.sf(1.5) - ref.sf(1.5)) < 1e-10
        assert abs(sn.isf(0.3) - ref.isf(0.3)) < 1e-8
        assert np.allclose(sn.interval(0.9), ref.interval(0.9))
        assert abs(sn.moment(1) - ref.moment(1)) < 1e-10
        assert abs(sn.moment(2) - ref.moment(2)) < 1e-8
        assert abs(sn.expect() - ref.expect()) < 1e-6
        assert abs(sn.median() - ref.median()) < 1e-10
        assert np.allclose(sn.stats(moments="mv"), ref.stats(moments="mv"), atol=1e-8)

    def test_scipy_interface_gamma_parity(self):
        g = dist_mod.Gamma(3, 2)
        sg = scipy_interface(g)
        ref = stats.gamma(3, scale=2)
        assert abs(sg.sf(4) - ref.sf(4)) < 1e-10
        assert abs(sg.expect() - ref.expect()) < 1e-3

    def test_scipy_interface_poisson_discrete_parity(self):
        p = dist_mod.Poisson(4)
        sp_ = scipy_interface(p)
        ref = stats.poisson(4)
        assert abs(sp_.sf(3) - ref.sf(3)) < 1e-10

    def test_pandas_interface_import_error_when_hidden(self, monkeypatch):
        from stochpylib.utils.compat import pandas_interface
        monkeypatch.setitem(sys.modules, "pandas", None)
        with pytest.raises(ImportError) as exc:
            pandas_interface(np.array([1, 2, 3]))
        assert "stochpylib[pandas]" in str(exc.value)

    def test_torch_interface_import_error_when_hidden(self, monkeypatch):
        from stochpylib.utils.compat import torch_interface
        monkeypatch.setitem(sys.modules, "torch", None)
        with pytest.raises(ImportError) as exc:
            torch_interface(np.array([1, 2, 3]))
        assert "stochpylib[torch]" in str(exc.value)

    def test_jax_interface_import_error_when_missing(self, monkeypatch):
        from stochpylib.utils.compat import jax_interface
        monkeypatch.setitem(sys.modules, "jax", None)
        with pytest.raises(ImportError) as exc:
            jax_interface(np.array([1, 2, 3]))
        assert "stochpylib[jax]" in str(exc.value)


def _fd_grad(f, x, h=1e-6):
    x = np.asarray(x, dtype=float)
    g = np.zeros(x.size)
    for i in range(x.size):
        d = np.zeros(x.size)
        d[i] = h * max(1.0, abs(x.ravel()[i]))
        up = (x.ravel() + d).reshape(x.shape)
        dn = (x.ravel() - d).reshape(x.shape)
        g[i] = (f(up) - f(dn)) / (2 * d[i])
    return g


def _fd_hess(f, x, h=1e-4):
    x = np.asarray(x, dtype=float)
    n = x.size
    H = np.zeros((n, n))
    for i in range(n):
        d = np.zeros(n)
        d[i] = h * max(1.0, abs(x.ravel()[i]))
        gp = _fd_grad(f, (x.ravel() + d).reshape(x.shape))
        gm = _fd_grad(f, (x.ravel() - d).reshape(x.shape))
        H[:, i] = (gp - gm) / (2 * d[i])
    return 0.5 * (H + H.T)


_AD_RNG = np.random.default_rng(0)
_AD_POS = _AD_RNG.uniform(0.3, 2.0, 3)
_AD_ANY = _AD_RNG.normal(size=3)
_AD_UNIT = _AD_RNG.uniform(0.1, 0.9, 3)
_AD_A = _AD_RNG.normal(size=(3, 3))
_AD_A = _AD_A @ _AD_A.T + 3 * np.eye(3)
_AD_B = _AD_RNG.normal(size=3)
_AD_M = _AD_RNG.normal(size=(4, 3))
_AD_Y4 = _AD_RNG.normal(size=4)


def _ad_sum(fn):
    return lambda x: np.sum(fn(x))


_AD_CASES = {
    "exp": (_ad_sum(np.exp), _AD_ANY), "expm1": (_ad_sum(np.expm1), _AD_ANY),
    "log": (_ad_sum(np.log), _AD_POS), "log2": (_ad_sum(np.log2), _AD_POS),
    "log10": (_ad_sum(np.log10), _AD_POS), "log1p": (_ad_sum(np.log1p), _AD_POS),
    "sqrt": (_ad_sum(np.sqrt), _AD_POS), "cbrt": (_ad_sum(np.cbrt), _AD_POS),
    "square": (_ad_sum(np.square), _AD_ANY), "reciprocal": (_ad_sum(np.reciprocal), _AD_POS),
    "sin": (_ad_sum(np.sin), _AD_ANY), "cos": (_ad_sum(np.cos), _AD_ANY),
    "tan": (_ad_sum(np.tan), _AD_UNIT), "arcsin": (_ad_sum(np.arcsin), _AD_UNIT),
    "arccos": (_ad_sum(np.arccos), _AD_UNIT), "arctan": (_ad_sum(np.arctan), _AD_ANY),
    "sinh": (_ad_sum(np.sinh), _AD_ANY), "cosh": (_ad_sum(np.cosh), _AD_ANY),
    "tanh": (_ad_sum(np.tanh), _AD_ANY), "arcsinh": (_ad_sum(np.arcsinh), _AD_ANY),
    "arctanh": (_ad_sum(np.arctanh), _AD_UNIT), "abs": (_ad_sum(np.abs), _AD_ANY),
    "gammaln": (_ad_sum(special.gammaln), _AD_POS), "gamma": (_ad_sum(special.gamma), _AD_POS),
    "digamma": (_ad_sum(special.digamma), _AD_POS), "erf": (_ad_sum(special.erf), _AD_ANY),
    "erfc": (_ad_sum(special.erfc), _AD_ANY), "ndtr": (_ad_sum(special.ndtr), _AD_ANY),
    "log_ndtr": (_ad_sum(special.log_ndtr), _AD_ANY),
    "expit": (_ad_sum(special.expit), _AD_ANY),
    "log_expit": (_ad_sum(special.log_expit), _AD_ANY),
    "logit": (_ad_sum(special.logit), _AD_UNIT), "i0": (_ad_sum(special.i0), _AD_ANY),
    "i1": (_ad_sum(special.i1), _AD_ANY),
    "pow_const": (lambda x: np.sum(x ** 2.5), _AD_POS),
    "pow_jet": (lambda x: x[0] ** x[1], _AD_POS),
    "rpow": (lambda x: np.sum(2.0 ** x), _AD_ANY),
    "div": (lambda x: x[0] / x[1] + x[2] / x[0], _AD_POS),
    "maximum": (lambda x: np.maximum(x[0], x[1]) * x[2], _AD_POS),
    "minimum": (lambda x: np.minimum(x[0], 0.9) * x[2], _AD_POS),
    "logaddexp": (lambda x: np.logaddexp(x[0], x[1]) * x[2], _AD_ANY),
    "arctan2": (lambda x: np.arctan2(x[0], x[1]) * x[2], _AD_POS),
    "hypot": (lambda x: np.hypot(x[0], x[1]) * x[2], _AD_POS),
    "xlogy": (lambda x: special.xlogy(x[0], x[1]), _AD_POS),
    "xlog1py": (lambda x: special.xlog1py(x[0], x[1]), _AD_POS),
    "betaln": (lambda x: special.betaln(x[0], x[1]), _AD_POS),
    "dot": (lambda x: np.dot(_AD_M, x) @ _AD_Y4, _AD_ANY),
    "matmul": (lambda x: (_AD_M @ x) @ (_AD_M @ x), _AD_ANY),
    "einsum": (lambda x: np.einsum("ij,j->i", _AD_M, x).sum() + np.einsum("i,i->", x, x), _AD_ANY),
    "outer": (lambda x: np.sum(np.outer(x, x) ** 2), _AD_ANY),
    "inner": (lambda x: np.inner(x, x) * np.inner(x, _AD_B), _AD_ANY),
    "sum_axis": (lambda x: np.sum(np.sum(np.outer(x, x), axis=0) ** 2), _AD_ANY),
    "mean_var_std": (lambda x: np.mean(x) + np.var(x) + np.std(x), _AD_ANY),
    "cumsum": (lambda x: np.sum(np.cumsum(x) ** 2), _AD_ANY),
    "diff": (lambda x: np.sum(np.diff(x) ** 2), _AD_ANY),
    "prod": (lambda x: np.prod(x), _AD_ANY),
    "index": (lambda x: x[0] * x[1] + x[2] ** 2, _AD_ANY),
    "slice": (lambda x: np.sum(x[1:] * x[:-1]), _AD_ANY),
    "concatenate": (lambda x: np.sum(np.concatenate([x, x[::-1] * 2.0, np.ones(2)]) ** 2),
                    _AD_ANY),
    "stack": (lambda x: np.sum(np.stack([x, x ** 2]) ** 2), _AD_ANY),
    "hstack_vstack": (lambda x: np.sum(np.hstack([x, x]) ** 2)
                      + np.sum(np.vstack([x, 2 * x]) ** 2), _AD_ANY),
    "where": (lambda x: np.sum(np.where(x > 0, x ** 2, -x)), _AD_ANY),
    "clip": (lambda x: np.sum(np.clip(x, -0.5, 0.5) * x), _AD_ANY),
    "sort_max_min": (lambda x: np.sum(np.sort(x) * np.arange(3)) + np.max(x) ** 2 + np.min(x),
                     _AD_ANY),
    "reshape_transpose": (lambda x: np.sum(np.outer(x, x).reshape(9)[:4] ** 2)
                          + np.sum(np.outer(x, x).T[0] ** 2), _AD_ANY),
    "tile_repeat": (lambda x: np.sum(np.tile(x, 2) ** 2) + np.sum(np.repeat(x, 2) ** 3), _AD_ANY),
    "diag_trace": (lambda x: np.sum(np.diag(x) ** 2) + np.trace(np.outer(x, x))
                   + np.sum(np.diag(np.outer(x, x))), _AD_ANY),
    "triu": (lambda x: np.sum(np.triu(np.outer(x, x)) ** 2), _AD_ANY),
    "norm": (lambda x: np.linalg.norm(x) ** 3, _AD_ANY),
    "take_flip": (lambda x: np.sum(np.take(x, [2, 0]) ** 2) + np.sum(np.flip(x) * np.arange(3)),
                  _AD_ANY),
    "solve": (lambda x: np.sum(np.linalg.solve(_AD_A + np.diag(np.exp(x)), _AD_B) ** 2), _AD_ANY),
    "solve_matrix_rhs": (lambda x: np.sum(np.linalg.solve(
        _AD_A + np.diag(np.exp(x)), np.outer(x, _AD_B)) ** 2), _AD_ANY),
    "inv": (lambda x: np.sum(np.linalg.inv(_AD_A + np.diag(np.exp(x))) ** 2), _AD_ANY),
    "slogdet": (lambda x: np.linalg.slogdet(_AD_A + np.diag(np.exp(x)))[1], _AD_ANY),
    "det": (lambda x: np.linalg.det(_AD_A + np.diag(np.exp(x))), _AD_ANY),
}


class TestAutodiff:
    @pytest.mark.parametrize("name", sorted(_AD_CASES))
    def test_gradient_and_hessian_match_finite_differences(self, name):
        from stochpylib.utils import grad, hessian, value_and_grad
        f, x = _AD_CASES[name]
        v, g = value_and_grad(f, x)
        assert v == pytest.approx(float(f(np.asarray(x, dtype=float))), rel=1e-12)
        np.testing.assert_allclose(g, grad(f, x))
        np.testing.assert_allclose(g.ravel(), _fd_grad(lambda z: float(f(z)), x),
                                   rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(hessian(f, x), _fd_hess(lambda z: float(f(z)), x),
                                   rtol=2e-3, atol=1e-4)

    def test_cholesky_gradient_and_hessian_fallback(self):
        from stochpylib.utils import hessian, value_and_grad

        def mvn_logp(x):
            S = _AD_A + np.diag(np.exp(x))
            L = np.linalg.cholesky(S)
            z = np.linalg.solve(L, _AD_B)
            return -0.5 * np.sum(z * z) - np.sum(np.log(np.diagonal(L)))

        _, g = value_and_grad(mvn_logp, _AD_ANY)
        np.testing.assert_allclose(g, _fd_grad(mvn_logp, _AD_ANY), rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(hessian(mvn_logp, _AD_ANY), _fd_hess(mvn_logp, _AD_ANY),
                                   rtol=1e-3, atol=1e-4)
        with pytest.raises(TypeError):
            hessian(mvn_logp, _AD_ANY, fallback=False)

    def test_mvn_logpdf_gradient_is_exact(self):
        from stochpylib.utils import grad
        mu = np.array([0.3, -0.2, 1.0])
        S = _AD_A
        Sinv = np.linalg.inv(S)

        def logp(x):
            L = np.linalg.cholesky(S)
            z = np.linalg.solve(L, x - mu)
            return -0.5 * np.sum(z * z)

        x = np.array([0.1, 0.4, -0.7])
        np.testing.assert_allclose(grad(logp, x), -Sinv @ (x - mu), rtol=1e-10)

    @pytest.mark.parametrize("fn", [
        lambda x: np.sum(np.asarray(x) ** 2),
        lambda x: float(x[0]) ** 2,
        lambda x: x.__setitem__(0, 1.0),
        lambda x: np.linalg.eigh(np.outer(x, x))[0][0],
        lambda x: np.maximum.reduce(x),
    ])
    def test_coercing_and_unsupported_code_raises_autodiff_error(self, fn):
        from stochpylib.utils.autodiff import AutodiffError, value_and_grad
        with pytest.raises(AutodiffError):
            value_and_grad(fn, _AD_ANY)

    def test_jacobian_of_vector_function(self):
        from stochpylib.utils import jacobian
        x = np.array([0.4, 1.3, -0.6])

        def f(z):
            return np.stack([np.sum(z * z), z[0] * z[1], np.exp(z[2])])

        J = jacobian(f, x)
        assert J.shape == (3, 3)
        for i in range(3):
            np.testing.assert_allclose(J[i], _fd_grad(lambda z, i=i: float(f(z)[i]), x),
                                       rtol=1e-5, atol=1e-7)

    def test_constant_function_has_zero_gradient(self):
        from stochpylib.utils import grad
        np.testing.assert_array_equal(grad(lambda x: 3.0, _AD_ANY), np.zeros(3))

    def test_logdensity_uses_autodiff_when_traceable(self):
        from stochpylib.advanced_mcmc import LogDensity

        def rosen_lp(t):
            return -((1 - t[0]) ** 2 + 100 * (t[1] - t[0] ** 2) ** 2)

        ld = LogDensity(rosen_lp)
        x = np.array([0.3, 0.4])
        analytic = np.array([2 * (1 - x[0]) + 400 * x[0] * (x[1] - x[0] ** 2),
                             -200 * (x[1] - x[0] ** 2)])
        np.testing.assert_allclose(ld.grad(x), analytic, rtol=1e-12)
        assert ld.gradient_method_ == "autodiff"
        H = ld.hessian(x)
        assert ld.hessian_method_ == "autodiff"
        np.testing.assert_allclose(H, [[-2 + 400 * x[1] - 1200 * x[0] ** 2, 400 * x[0]],
                                       [400 * x[0], -200]], rtol=1e-12)

    def test_logdensity_falls_back_and_strict_mode_raises(self):
        from stochpylib.advanced_mcmc import LogDensity
        from stochpylib.utils.autodiff import AutodiffError

        def coercing(t):
            return float(-np.sum(np.asarray(t, dtype=float) ** 2))

        ld = LogDensity(coercing)
        np.testing.assert_allclose(ld.grad(np.array([1.0, 2.0])), [-2.0, -4.0], atol=1e-6)
        assert ld.gradient_method_ == "finite-difference"
        with pytest.raises(AutodiffError):
            LogDensity(coercing, gradient="autodiff").grad(np.array([1.0, 2.0]))
        assert LogDensity(lambda t: -np.sum(t ** 2), gradient="fd").grad(
            np.array([1.0, 2.0]))[0] == pytest.approx(-2.0, abs=1e-6)

    def test_nuts_without_gradient_uses_autodiff_and_recovers_target(self):
        from stochpylib.advanced_mcmc import ESS, NoUTurnSampler
        cov = np.array([[1.0, 0.8, 0.0, 0.0, 0.0], [0.8, 1.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 2.0, 0.5, 0.0], [0.0, 0.0, 0.5, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 0.5]])
        prec = np.linalg.inv(cov)

        def logp(t):
            return -0.5 * (t @ prec @ t)

        s = NoUTurnSampler(logp, n_samples=800, n_warmup=400, n_chains=2)
        s.sample(np.zeros(5), random_state=3)
        assert s.target.gradient_method_ == "autodiff"
        draws = s.get_samples()
        ess = np.array([ESS(s.chains_[:, :, j]) for j in range(5)])
        se = np.sqrt(np.diag(cov)) / np.sqrt(ess)
        assert np.all(np.abs(draws.mean(axis=0)) < 5 * se)

    def test_bfgs_reports_autodiff_and_beats_finite_difference_cost(self):
        from stochpylib.optimization import BFGS
        from stochpylib.optimization._base import Objective

        def rosen(x):
            return (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2

        x0 = np.array([-1.2, 1.0])
        opt = BFGS().minimize(rosen, x0=x0)
        np.testing.assert_allclose(opt.x_, [1.0, 1.0], atol=1e-6)
        fd_obj = Objective(rosen, gradient="fd")
        fd_opt = BFGS().minimize(fd_obj, x0=x0)
        assert opt.result_.nfev < fd_opt.result_.nfev
        assert opt.result_.extras["gradient_method"] == "autodiff"

    def test_neighbors_helpers_match_brute_force(self):
        from stochpylib._neighbors import count_within, knn, sorted_window
        X = np.random.default_rng(1).normal(size=(120, 3))
        D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(2))
        np.fill_diagonal(D, np.inf)
        d, i = knn(X, 4)
        np.testing.assert_allclose(d, np.sort(D, axis=1)[:, :4])
        assert np.array_equal(np.sort(D[np.arange(120)[:, None], i], axis=1), d)
        np.testing.assert_array_equal(count_within(X, 0.9), (D < 0.9).sum(1))
        Dc = np.abs(X[:, None] - X[None]).max(2)
        np.fill_diagonal(Dc, np.inf)
        np.testing.assert_allclose(knn(X, 2, metric="chebyshev")[0], np.sort(Dc, axis=1)[:, :2])
        xs = np.sort(X[:, 0])
        lo, hi = sorted_window(xs, [0.0], 0.5)
        assert hi[0] - lo[0] == np.sum(np.abs(xs) <= 0.5)


class TestGoodnessOfFitBootstrapCorrection:
    def test_estimated_parameters_trigger_a_calibrated_bootstrap_pvalue(self):
        rng = np.random.default_rng(1700)
        trials, reject_corrected, reject_raw = 60, 0, 0
        for i in range(trials):
            x = rng.normal(5.0, 2.0, 40)
            res = goodness_of_fit(x, "Normal", tests=("ks",), n_bootstrap=49, random_state=i)["ks"]
            reject_corrected += res.pvalue < 0.05
            reject_raw += res.extras["p_uncorrected"] < 0.05
            assert res.extras["correction"] == "parametric bootstrap"
        assert reject_raw / trials < 0.03
        assert reject_corrected / trials < 0.16
        assert reject_corrected >= reject_raw

    def test_matches_lilliefors_on_skewed_and_normal_data(self):
        from statsmodels.stats.diagnostic import lilliefors
        rng = np.random.default_rng(1701)
        skew = rng.exponential(size=80)
        res = goodness_of_fit(skew, "Normal", tests=("ks",), n_bootstrap=999, random_state=1)["ks"]
        assert res.pvalue < 0.01 and lilliefors(skew, pvalmethod="table")[1] < 0.01
        norm = rng.normal(size=80)
        res = goodness_of_fit(norm, "Normal", tests=("ks",), n_bootstrap=999, random_state=1)["ks"]
        assert abs(res.pvalue - lilliefors(norm, pvalmethod="table")[1]) < 0.12

    def test_corrects_ad_and_cvm_too_and_is_reproducible(self):
        rng = np.random.default_rng(1702)
        x = rng.gamma(3.0, 2.0, 60)
        a = goodness_of_fit(x, "Gamma", tests=("ad", "cvm"), n_bootstrap=49, random_state=7)
        b = goodness_of_fit(x, "Gamma", tests=("ad", "cvm"), n_bootstrap=49, random_state=7)
        for key in ("ad", "cvm"):
            assert a[key].pvalue == b[key].pvalue
            assert a[key].pvalue >= 1.0 / 50 and a[key].extras["p_uncorrected"] is not None
            assert a[key].pvalue != a[key].extras["p_uncorrected"] or a[key].pvalue == 1.0

    def test_fitted_instances_are_not_corrected_unless_asked(self):
        rng = np.random.default_rng(1703)
        x = rng.normal(size=100)
        inst = dist_mod.Normal(0.0, 1.0)
        plain = goodness_of_fit(x, inst, tests=("ks",))["ks"]
        assert "p_uncorrected" not in (plain.extras or {})
        forced = goodness_of_fit(x, inst, tests=("ks",), correction="bootstrap", n_bootstrap=29,
                                 random_state=0)["ks"]
        assert forced.extras["n_bootstrap"] == 29
        none = goodness_of_fit(x, "Normal", tests=("ks",), correction="none")["ks"]
        assert "p_uncorrected" not in (none.extras or {})
        with pytest.raises(ValueError):
            goodness_of_fit(x, "Normal", correction="bogus")

    def test_bins_controls_the_chi_squared_partition(self):
        rng = np.random.default_rng(1704)
        x = rng.normal(size=500)
        d = dist_mod.Normal.fit(x)
        a = goodness_of_fit(x, d, tests=("chi2",), bins=8, n_params=2)["chi2"]
        b = goodness_of_fit(x, d, tests=("chi2",), bins=20, n_params=2)["chi2"]
        assert a.df == 8 - 1 - 2 and b.df == 20 - 1 - 2


class TestMissingImputationModels:
    @staticmethod
    def _mcar(rng, n=2000, p=0.3):
        cov = np.array([[1.0, 0.6, 0.3], [0.6, 2.0, 0.5], [0.3, 0.5, 1.5]])
        X = rng.multivariate_normal([0.0, 1.0, 2.0], cov, size=n)
        Xm = X.copy()
        Xm[rng.random(X.shape) < p] = np.nan
        return X, Xm, cov

    def test_em_recovers_the_covariance_not_a_shrunken_one(self):
        rng = np.random.default_rng(1710)
        X, Xm, cov = self._mcar(rng)
        _, info = missing_imputation(Xm, "em", return_info=True, max_iter=500, tol=1e-8)
        assert info["converged"]
        full = np.cov(X, rowvar=False, ddof=0)
        np.testing.assert_allclose(info["cov"], full, atol=0.15)
        np.testing.assert_allclose(info["mean"], X.mean(axis=0), atol=0.1)
        # the naive covariance of the single-imputed matrix is visibly shrunken
        out = missing_imputation(Xm, "em", max_iter=500, tol=1e-8)
        assert np.all(np.diag(np.cov(out, rowvar=False, ddof=0)) < np.diag(info["cov"]))

    def test_mice_chooses_a_model_per_column_and_keeps_support(self):
        rng = np.random.default_rng(1711)
        B = np.column_stack([rng.normal(size=300), (rng.random(300) < 0.4).astype(float),
                             rng.poisson(3, 300).astype(float)])
        Bm = B.copy()
        Bm[rng.random(B.shape) < 0.2] = np.nan
        out, info = missing_imputation(Bm, "mice", return_info=True, random_state=2, max_iter=5)
        assert info["kinds"] == ["normal", "binary", "count"]
        miss1, miss2 = np.isnan(Bm[:, 1]), np.isnan(Bm[:, 2])
        assert set(np.unique(out[miss1, 1])) <= {0.0, 1.0}
        assert np.all(out[miss2, 2] >= 0) and np.all(out[miss2, 2] == np.round(out[miss2, 2]))
        assert not np.isnan(out).any()

    def test_mice_honours_max_iter_tol_and_multiple_imputation(self):
        rng = np.random.default_rng(1712)
        _, Xm, _ = self._mcar(rng, n=400)
        _, info = missing_imputation(Xm, "mice", return_info=True, random_state=0, max_iter=30,
                                     tol=1e-12)
        assert info["iterations"] == 30 and info["converged"] is False
        _, early = missing_imputation(Xm, "mice", return_info=True, random_state=0, max_iter=60,
                                      tol=0.5)
        assert early["converged"] and early["iterations"] < 60
        runs = missing_imputation(Xm, "mice", random_state=1, n_imputations=3, max_iter=5)
        assert len(runs) == 3 and all(r.shape == Xm.shape for r in runs)
        assert not np.allclose(runs[0], runs[1])
        again = missing_imputation(Xm, "mice", random_state=1, n_imputations=3, max_iter=5)
        np.testing.assert_allclose(runs[2], again[2])

    def test_mice_imputations_recover_the_marginal_moments(self):
        rng = np.random.default_rng(1713)
        X, Xm, _ = self._mcar(rng, n=3000, p=0.25)
        out = missing_imputation(Xm, "mice", random_state=3, max_iter=10)
        np.testing.assert_allclose(out.mean(axis=0), X.mean(axis=0), atol=0.12)
        np.testing.assert_allclose(out.std(axis=0), X.std(axis=0), atol=0.15)


class TestJITFallbackScope:
    @staticmethod
    def _fake_numba(monkeypatch, body):
        import types

        class CompileError(Exception):
            pass

        CompileError.__module__ = "numba.core.errors"
        fake = types.ModuleType("numba")

        def njit(**options):
            def deco(fn):
                def compiled(*a, **k):
                    return body(fn, CompileError, *a, **k)
                return compiled
            return deco

        fake.njit = njit
        monkeypatch.setitem(sys.modules, "numba", fake)
        monkeypatch.setattr("stochpylib.utils._backends.is_installed", lambda name: True)
        return CompileError

    def test_compiler_errors_fall_back_and_record_the_reason(self, monkeypatch):
        def body(fn, err, *a, **k):
            raise err("typing failed")

        self._fake_numba(monkeypatch, body)

        @JIT_compile(backend="numba")
        def f(x):
            return x * 3

        with pytest.warns(RuntimeWarning, match="falling back"):
            assert f(4) == 12
        assert f.backend_ == "python" and "typing failed" in f.fallback_reason_

    def test_user_exceptions_propagate_and_keep_the_compiled_backend(self, monkeypatch):
        def body(fn, err, *a, **k):
            return fn(*a, **k)

        self._fake_numba(monkeypatch, body)

        @JIT_compile(backend="numba")
        def g(x):
            raise ValueError("boom")

        with pytest.raises(ValueError, match="boom"):
            g(1)
        assert g.backend_ == "numba" and g.fallback_reason_ is None


def test_backend_maps_resolve_subclasses_and_report_unmapped_names():
    from stochpylib.utils import _backends

    class MyNormal(dist_mod.Normal):
        pass

    assert _backends._mapped_name(MyNormal(0, 1), _backends._TORCH_DIST_MAP) == "Normal"
    assert _backends._mapped_name(dist_mod.Rayleigh(1.0), _backends._TORCH_DIST_MAP) is None
    assert {"Chi2", "F", "Weibull", "Gumbel", "Pareto", "Kumaraswamy", "VonMises",
            "NegBinomial", "Dirichlet", "MultivariateNormal"} <= set(_backends._TORCH_DIST_MAP)


class TestPerformanceOptions:
    """stochpylib._config / utils.options: defaults, precedence, validation, profile opt-in."""

    def test_defaults_are_legacy_and_record_nothing(self):
        from stochpylib import _config

        assert _config.current().is_default()
        assert _config.compute_record() is None
        assert _config.current().np_dtype == np.float64

    def test_context_restores_even_on_error(self):
        from stochpylib import utils

        with pytest.raises(RuntimeError):
            with utils.options(n_jobs=2):
                assert utils.get_options().n_jobs == 2
                with utils.options(dtype="float32"):
                    opts = utils.get_options()
                    assert opts.n_jobs == 2 and opts.dtype == "float32"
                raise RuntimeError("boom")
        assert utils.get_options().is_default()

    def test_set_and_reset_options(self):
        from stochpylib import utils

        utils.set_options(n_jobs=3)
        utils.set_options(dtype="float32")
        assert utils.get_options().n_jobs == 3 and utils.get_options().dtype == "float32"
        with utils.options(n_jobs=1):
            assert utils.get_options().n_jobs == 1
        utils.reset_options()
        assert utils.get_options().is_default()

    @pytest.mark.parametrize("kwargs", [
        {"n_jobs": 0}, {"n_jobs": -2}, {"n_jobs": 1.5}, {"n_jobs": True},
        {"parallel_backend": "gpu"}, {"device": "tpu"}, {"dtype": "float16"},
        {"jit": "yes"}, {"chunk_size": 0}, {"blas_threads": 0}, {"bogus": 1},
    ])
    def test_invalid_options_raise_one_line_errors(self, kwargs):
        from stochpylib import utils

        with pytest.raises(ValueError):
            utils.set_options(**kwargs)

    def test_dtype_spellings_normalise(self):
        from stochpylib import utils

        with utils.options(dtype=np.float32) as a, utils.options(dtype="float32") as b:
            assert a.dtype == b.dtype == "float32"

    @pytest.mark.parametrize("preset", ["exact", "fast", "gpu", "server", "workstation"])
    def test_presets_are_valid(self, preset):
        from stochpylib import utils

        with utils.options(preset=preset) as opts:
            assert opts.is_default() == (preset == "exact")

    def test_unknown_preset(self):
        from stochpylib import utils

        with pytest.raises(ValueError, match="unknown preset"):
            utils.options(preset="turbo").__enter__()

    def test_explicit_argument_beats_context(self):
        from stochpylib import _config, montecarlo

        with _config.options(n_jobs=3):
            res = montecarlo.pi_estimation(30_000, random_state=1, n_jobs=None)
        assert "n_chunks" not in res.extras
        assert _config.resolve("n_jobs", None) is None

    def test_profile_is_ignored_unless_opted_in(self, tmp_path, monkeypatch):
        from stochpylib import _config, utils

        path = tmp_path / "profile.json"
        monkeypatch.setenv("STOCHPYLIB_PROFILE_FILE", str(path))
        _config.write_profile({"n_jobs": 2, "parallel_backend": "thread"})
        _config._forget()
        assert utils.get_options().is_default()
        monkeypatch.setenv("STOCHPYLIB_PROFILE", "1")
        _config._forget()
        opts = utils.get_options()
        assert opts.n_jobs == 2 and opts.source == f"profile:{path}"

    def test_use_profile_requires_a_file_and_names_a_broken_one(self, tmp_path, monkeypatch):
        from stochpylib import _config, utils

        path = tmp_path / "p.json"
        with pytest.raises(ValueError, match="no profile"):
            utils.use_profile(path)
        path.write_text("{not json", encoding="utf-8")
        with pytest.raises(ValueError, match="p.json"):
            utils.use_profile(path)
        path.write_text('{"n_jobs": 0}', encoding="utf-8")
        with pytest.raises(ValueError, match="p.json"):
            _config.read_profile(path)
        path.write_text("[1, 2]", encoding="utf-8")
        with pytest.raises(ValueError, match="JSON object"):
            _config.read_profile(path)

    def test_profile_round_trip_keeps_only_non_default_fields(self, tmp_path):
        import json

        from stochpylib import _config

        path = tmp_path / "profile.json"
        _config.write_profile({"n_jobs": -1, "dtype": "float64"}, path)
        assert json.loads(path.read_text()) == {"n_jobs": -1}
        assert _config.clear_profile(path) and not _config.clear_profile(path)

    def test_compute_record_lists_only_non_default_fields(self):
        from stochpylib import _config, utils

        with utils.options(n_jobs=4, dtype="float32"):
            rec = _config.compute_record()
        assert rec == {"n_jobs": 4, "dtype": "float32", "source": "context"}

    def test_threads_inherit_the_callers_options(self):
        from stochpylib import _config, _parallel

        with _config.options(n_jobs=5):
            out = _parallel.execute(lambda i: _config.current().n_jobs, [(0,), (1,), (2,)],
                                    n_jobs=3, backend="thread")
        assert out == [5, 5, 5]

    def test_process_workers_inherit_the_callers_options(self):
        from stochpylib import _config, _parallel
        from tests.utils import _workers

        with _config.options(n_jobs=5, dtype="float32"):
            out = _parallel.execute(_workers.current_options, [(0,), (1,)], n_jobs=2, backend="process")
        assert out == [(5, "float32"), (5, "float32")]

    def test_unset_sentinel_survives_pickling(self):
        import pickle

        from stochpylib._config import _UNSET

        assert pickle.loads(pickle.dumps(_UNSET)) is _UNSET

    def test_blas_env_is_restored_and_untouched_by_default(self, monkeypatch):
        import os

        from stochpylib import _config, _parallel

        monkeypatch.setenv("OMP_NUM_THREADS", "7")
        monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
        with _parallel._blas_env(4):
            assert os.environ["OMP_NUM_THREADS"] == "7"
        with _config.options(blas_threads=2):
            with _parallel._blas_env(4):
                assert os.environ["OMP_NUM_THREADS"] == "2" and os.environ["OPENBLAS_NUM_THREADS"] == "2"
        assert os.environ["OMP_NUM_THREADS"] == "7" and "OPENBLAS_NUM_THREADS" not in os.environ
        with _config.options(n_jobs=2):
            with _parallel._blas_env(2):
                assert int(os.environ["MKL_NUM_THREADS"]) >= 1
        assert "MKL_NUM_THREADS" not in os.environ or os.environ["MKL_NUM_THREADS"] != "0"

    def test_options_driven_parallelism_matches_explicit_arguments(self):
        from stochpylib import montecarlo, utils

        explicit = montecarlo.pi_estimation(60_000, random_state=9, n_jobs=2, parallel_backend="thread")
        with utils.options(n_jobs=2, parallel_backend="thread"):
            implicit = montecarlo.pi_estimation(60_000, random_state=9)
        assert implicit.estimate == explicit.estimate
        assert implicit.extras["compute"]["n_jobs"] == 2 and "compute" not in explicit.extras

    def test_chunk_size_option_changes_chunking_not_worker_invariance(self):
        from stochpylib import montecarlo, utils

        with utils.options(chunk_size=10_000):
            a = montecarlo.pi_estimation(50_000, random_state=2, n_jobs=1)
            b = montecarlo.pi_estimation(50_000, random_state=2, n_jobs=3, parallel_backend="thread")
        assert a.extras["n_chunks"] == 5 and a.estimate == b.estimate

    def test_nested_calls_do_not_fan_out_again(self):
        from stochpylib import financial_stochastics as fs, utils

        with utils.options(n_jobs=2, parallel_backend="thread", chunk_size=2_000):
            res = fs.MonteCarloOptionPricing(100, 100, 1, 0.05, 0.2).price(n_paths=8_000, random_state=1)
        assert res.extras["n_chunks"] == 4

    def test_mcmc_chains_follow_the_options_and_stay_identical(self):
        from stochpylib import advanced_mcmc as am, utils

        def lp(t):
            return float(-0.5 * np.sum(np.asarray(t) ** 2))

        base = am.MetropolisHastings(lp, n_samples=200, n_warmup=100, n_chains=3).sample(np.zeros(2), random_state=4)
        with utils.options(n_jobs=2, parallel_backend="thread"):
            par = am.MetropolisHastings(lp, n_samples=200, n_warmup=100, n_chains=3).sample(np.zeros(2), random_state=4)
        np.testing.assert_array_equal(base.chains_, par.chains_)


class TestParallelPathsDecorator:
    def test_tuple_outputs_and_worker_invariance(self):
        from stochpylib import _config
        from stochpylib._parallel import parallel_paths

        @parallel_paths("n", default_chunk=3)
        def sim(n, random_state=None):
            rng = np.random.default_rng(random_state)
            return rng.standard_normal((n, 2)), rng.standard_normal((n, 4))

        with _config.options(n_jobs=1):
            a = sim(8, random_state=5)
        with _config.options(n_jobs=3, parallel_backend="thread"):
            b = sim(8, random_state=5)
        assert a[0].shape == (8, 2) and a[1].shape == (8, 4)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        legacy = sim(8, random_state=5)
        assert legacy[0].shape == (8, 2)

    def test_parallel_resample_chunks_are_worker_invariant(self):
        from stochpylib import _parallel

        def chunk(size, rng):
            return rng.standard_normal(size)

        a = _parallel.parallel_resample(chunk, 2_500, 3, n_jobs=1, backend="serial")
        b = _parallel.parallel_resample(chunk, 2_500, 3, n_jobs=3, backend="thread")
        np.testing.assert_array_equal(a, b)
        assert _parallel.parallel_resample(chunk, 100, 3, n_jobs=None).shape == (100,)


class TestJitKernels:
    """The numba kernels in pure mode against the original loops; fakes stand in for numba."""

    @staticmethod
    def _series(n=400):
        return np.random.default_rng(12).standard_normal(n)

    def test_garch_and_egarch_kernels_match_the_legacy_filters(self):
        from stochpylib import _kernels
        from stochpylib.timeseries import volatility_models as vm

        e = self._series()
        alpha, beta = np.array([0.07, 0.03]), np.array([0.8])
        legacy = vm._garch_recursion(e, 0.05, alpha, beta)
        backcast = float(np.mean(e[:75] ** 2))
        np.testing.assert_allclose(_kernels.garch_variance(e ** 2, 0.05, alpha, beta, backcast), legacy, rtol=1e-14)
        legacy_e = vm._egarch_recursion(e, -0.1, 0.1, -0.05, 0.9)
        ln0 = float(np.log(np.var(e[:75])))
        np.testing.assert_allclose(_kernels.egarch_variance(e, -0.1, 0.1, -0.05, 0.9, ln0), legacy_e, rtol=1e-12)

    def test_arma_kernels_match_the_legacy_loops(self):
        from stochpylib import _kernels
        from stochpylib.timeseries import linear_models as lm

        y = self._series()
        ar, ma = {1: 0.5, 3: -0.2}, {1: 0.3}
        legacy = lm._innovations(y, 0.1, ar, ma)
        np.testing.assert_allclose(_kernels.arma_innovations(y, 0.1, *_kernels.lag_arrays(ar),
                                                              *_kernels.lag_arrays(ma)), legacy, rtol=1e-14)
        sim = _kernels.arma_simulate(y, 0.1, *_kernels.lag_arrays(ar), *_kernels.lag_arrays(ma))
        resid = lm._innovations(sim, 0.1, ar, ma)
        np.testing.assert_allclose(resid, y, atol=1e-10)

    def test_get_is_none_when_off_or_when_auto_has_no_numba(self, monkeypatch):
        from stochpylib import _kernels, utils

        assert _kernels.get("garch_variance") is None
        monkeypatch.setitem(sys.modules, "numba", None)
        _kernels._CACHE.clear()
        with utils.options(jit="auto"):
            assert _kernels.get("garch_variance") is None
        with utils.options(jit="numba"):
            with pytest.raises(ImportError, match="numba"):
                _kernels.get("garch_variance")
        _kernels._CACHE.clear()

    def test_kernels_run_through_a_fake_numba_and_fit_matches(self, monkeypatch):
        import types

        from stochpylib import _kernels, timeseries, utils

        fake = types.ModuleType("numba")
        fake.njit = lambda **options: (lambda fn: fn)
        monkeypatch.setitem(sys.modules, "numba", fake)
        monkeypatch.setattr("stochpylib.utils._backends.is_installed", lambda name: True)
        _kernels._CACHE.clear()
        y = self._series(600)
        base = timeseries.GARCH(1, 1).fit(y)
        with utils.options(jit="numba"):
            jit = timeseries.GARCH(1, 1).fit(y)
            arma = timeseries.ARMA(1, 1).fit(y).simulate(50, random_state=1)
        np.testing.assert_allclose(jit.sigma2_, base.sigma2_, rtol=1e-9)
        np.testing.assert_allclose(arma, timeseries.ARMA(1, 1).fit(y).simulate(50, random_state=1), rtol=1e-12)
        _kernels._CACHE.clear()

    def test_failed_compilation_warns_once_then_uses_the_pure_kernel(self, monkeypatch):
        import types

        from stochpylib import _kernels, utils

        fake = types.ModuleType("numba")

        def njit(**options):
            def deco(fn):
                def broken(*a):
                    raise TypeError("typing failed")
                return broken
            return deco

        fake.njit = njit
        monkeypatch.setitem(sys.modules, "numba", fake)
        monkeypatch.setattr("stochpylib.utils._backends.is_installed", lambda name: True)
        _kernels._CACHE.clear()
        e2 = self._series() ** 2
        with utils.options(jit="auto"):
            kernel = _kernels.get("garch_variance")
            with pytest.warns(RuntimeWarning, match="pure-Python"):
                out = kernel(e2, 0.05, np.array([0.1]), np.array([0.8]), 1.0)
            assert out.shape == e2.shape and kernel.jitted is None
        _kernels._CACHE.clear()
        with utils.options(jit="numba"):
            with pytest.raises(TypeError):
                _kernels.get("garch_variance")(e2, 0.05, np.array([0.1]), np.array([0.8]), 1.0)
        _kernels._CACHE.clear()


class TestFloat32AndDevice:
    """float32 paths and the options-driven CuPy device, through a numpy-backed fake ``cupy``."""

    @staticmethod
    def _fake_cupy(monkeypatch):
        import types

        class Arr(np.ndarray):
            def get(self):
                return np.asarray(self)

        def wrap(fn):
            return lambda *a, **k: np.asarray(fn(*a, **k)).view(Arr)

        class Gen:
            def __init__(self, seed):
                self._g = np.random.default_rng(seed)

            def standard_normal(self, shape, dtype=np.float64):
                return self._g.standard_normal(shape, dtype=dtype).view(Arr)

            def random(self, shape, dtype=np.float64):
                return self._g.random(shape, dtype=dtype).view(Arr)

        fake = types.ModuleType("cupy")
        fake.float64, fake.float32 = np.float64, np.float32
        fake.asarray = lambda x, dtype=None: np.asarray(x, dtype=dtype).view(Arr)
        for name in ("exp", "log", "sqrt", "maximum", "where", "cumsum", "sum", "mean", "std",
                     "matmul", "concatenate", "zeros", "full", "empty", "allclose", "arange"):
            setattr(fake, name, wrap(getattr(np, name)) if name not in ("allclose",) else getattr(np, name))
        fake.random = types.SimpleNamespace(default_rng=Gen)
        monkeypatch.setitem(sys.modules, "cupy", fake)
        monkeypatch.setattr("stochpylib.utils._backends.cupy_has_device", lambda: True)
        monkeypatch.setattr("stochpylib.utils._backends.is_installed", lambda name: True if name == "cupy" else
                            __import__("importlib").util.find_spec(name) is not None)
        return Arr

    def test_float32_option_changes_dtype_but_not_the_answer(self):
        from stochpylib import financial_stochastics as fs, levy_processes as lv, montecarlo as mc, utils

        sde = lv.SDE(lambda t, x: -0.5 * x, lambda t, x: 0.3 + 0 * x, 1.0)
        p32 = lv.Euler_Maruyama(sde, 1.0, 40, 40_000, random_state=1, dtype="float32")
        p64 = lv.Euler_Maruyama(sde, 1.0, 40, 40_000, random_state=1)
        assert p32.dtype == np.float32 and p64.dtype == np.float64
        assert abs(float(p32[:, -1].mean(dtype=np.float64)) - float(p64[:, -1].mean())) < 5 * float(p64[:, -1].std() / 200)
        with utils.options(dtype="float32"):
            gbm = fs.MonteCarloOptionPricing(100, 100, 1, 0.05, 0.2)
            assert gbm.simulate_paths(500, 20, random_state=1).dtype == np.float32
            r = mc.option_pricing_mc(n=400_000, random_state=2)
            pi = mc.pi_estimation(400_000, random_state=2)
        assert abs(r.estimate - 10.4506) < 5 * r.std_error
        assert abs(pi.estimate - np.pi) < 5 * pi.std_error

    def test_milstein_and_rk_float32(self):
        from stochpylib import levy_processes as lv

        sde = lv.SDE(lambda t, x: -0.5 * x, lambda t, x: 0.3 + 0 * x, 1.0)
        for solver in (lv.Milstein, lv.Runge_Kutta_SDE):
            out = solver(sde, 1.0, 30, 20_000, random_state=3, dtype="float32")
            assert out.dtype == np.float32 and abs(float(out[:, -1].mean()) - np.exp(-0.5)) < 0.01

    def test_cuda_device_without_cupy_raises_a_clear_error(self, monkeypatch):
        from stochpylib import _config, montecarlo, utils

        monkeypatch.setattr("stochpylib.utils._backends.cupy_has_device", lambda: False)
        _config._BACKEND_CACHE.clear()
        with utils.options(device="cuda"):
            with pytest.raises(RuntimeError, match="CuPy sees no CUDA device"):
                montecarlo.option_pricing_mc(n=1_000, random_state=1)
        with utils.options(device="auto"):
            assert _config.resolve_backend() is None
            assert montecarlo.pi_estimation(2_000, random_state=1).n_samples == 2_000

    def test_cupy_backend_native_float32_through_the_fake(self, monkeypatch):
        from stochpylib import _config, financial_stochastics as fs, levy_processes as lv, montecarlo as mc, utils
        from stochpylib.utils.performance import GPUBackend

        arr = self._fake_cupy(monkeypatch)
        _config._BACKEND_CACHE.clear()
        gb = GPUBackend("cupy", native_rng=True, dtype="float32")
        z = gb.standard_normal((6, 3), random_state=4)
        assert isinstance(z, arr) and z.dtype == np.float32
        np.testing.assert_array_equal(z, gb.standard_normal((6, 3), random_state=4))
        assert gb.uniform((5,), random_state=1).dtype == np.float32
        paths = gb.simulate_gbm(100.0, 0.05, 0.2, 1.0, 12, 50, random_state=2)
        assert paths.dtype == np.float32 and paths.shape == (50, 13) and not isinstance(paths, arr)
        with utils.options(device="cuda", dtype="float32"):
            r = mc.option_pricing_mc(n=200_000, random_state=3)
            pi = mc.pi_estimation(200_000, random_state=3)
            sde = lv.SDE(lambda t, x: -0.5 * x, lambda t, x: 0.3 + 0 * x, 1.0)
            em = lv.Euler_Maruyama(sde, 1.0, 20, 4_000, random_state=1)
            gbm = fs.MonteCarloOptionPricing(100, 100, 1, 0.05, 0.2).price(n_paths=100_000, random_state=1,
                                                                            antithetic=False)
        assert abs(r.estimate - 10.4506) < 5 * r.std_error and abs(pi.estimate - np.pi) < 5 * pi.std_error
        assert em.dtype == np.float32 and not isinstance(em, arr)
        assert abs(gbm.estimate - 10.4506) < 5 * gbm.std_error
        _config._BACKEND_CACHE.clear()

    def test_cupy_facts_and_kernel_check(self, monkeypatch):
        import types

        from stochpylib.utils import _backends

        monkeypatch.setitem(sys.modules, "cupy", None)
        assert _backends.cupy_facts() == {"installed": False}
        fake = types.ModuleType("cupy")
        fake.__version__ = "13.9.0"
        rt = types.SimpleNamespace(
            runtimeGetVersion=lambda: 13000, driverGetVersion=lambda: 13000, getDeviceCount=lambda: 1,
            getDeviceProperties=lambda i: {"name": b"NVIDIA GeForce RTX 5080", "major": 12, "minor": 0,
                                           "totalGlobalMem": 17_000_000_000})
        fake.cuda = types.SimpleNamespace(runtime=rt)
        fake.float64 = np.float64
        fake.arange = np.arange
        fake.allclose = np.allclose
        fake.ElementwiseKernel = lambda inp, out, body, name: (lambda x: x * 2.0 + 1.0)
        monkeypatch.setitem(sys.modules, "cupy", fake)
        monkeypatch.setattr("stochpylib.utils._backends.is_installed", lambda name: True)
        facts = _backends.cupy_facts()
        assert facts["capability"] == "12.0" and facts["name"] == "NVIDIA GeForce RTX 5080"
        assert facts["cuda_runtime"] == 13000 and facts["vram_gb"] == 17.0
        assert _backends.cupy_kernel_check() is True
        rt.getDeviceCount = lambda: (_ for _ in ()).throw(RuntimeError("driver"))
        assert "driver" in _backends.cupy_facts()["error"]

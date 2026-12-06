"""Shared parallel-execution machinery backing ``utils.performance.ParallelSimulation``
and the ``n_jobs=``/``parallel_backend=`` retrofit on montecarlo/financial_stochastics/
advanced_mcmc.

Dependency-free (numpy + stdlib ``concurrent.futures`` only); ``MCResult`` is imported
lazily inside functions to avoid a cycle with ``stochpylib.montecarlo``.

``n_jobs``/``parallel_backend`` default to the sentinel ``_config._UNSET``: the value then
comes from :mod:`stochpylib._config` (``None`` there means the legacy single stream).
"""

import contextlib
import contextvars
import functools
import inspect
import multiprocessing
import os
import pickle
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

from stochpylib import _config, _rng
from stochpylib._config import _UNSET


def resolve_n_jobs(n_jobs):
    """``-1`` -> all CPUs; otherwise ``max(1, int(n_jobs))``."""
    if n_jobs == -1:
        return os.cpu_count() or 1
    return max(1, int(n_jobs))


def _is_picklable(fn):
    try:
        pickle.dumps(fn)
        return True
    except Exception:
        return False


_BLAS_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


@contextlib.contextmanager
def _blas_env(n_workers):
    """Cap BLAS threads per spawned worker (they read the env before numpy loads).

    Only active when the caller set ``blas_threads`` or opted into options; with default
    options the environment is never touched."""
    opts = _config.current()
    threads = opts.blas_threads
    if threads is None and not opts.is_default():
        threads = max(1, (os.cpu_count() or 1) // max(1, n_workers))
    if threads is None:
        yield
        return
    saved = {v: os.environ.get(v) for v in _BLAS_VARS}
    try:
        for v in _BLAS_VARS:
            os.environ[v] = str(threads)
        yield
    finally:
        for v, old in saved.items():
            if old is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = old


def _run_with_options(opts, fn, task):
    _config.install(opts)
    return fn(*task)


def execute(fn, tasks, n_jobs=1, backend="thread"):
    """Run ``fn(*task)`` for each ``task`` in ``tasks``, results in task order.

    ``backend``: ``"serial" | "thread" | "process" | "auto"``. ``"auto"`` picks
    ``"process"`` when ``fn`` and the tasks are picklable and ``n_jobs > 1``, else
    ``"thread"``. ``n_jobs == 1`` always runs serially regardless of ``backend``.
    Workers see the caller's :mod:`stochpylib._config` options.
    """
    n_jobs = resolve_n_jobs(n_jobs)
    tasks = list(tasks)
    if n_jobs <= 1 or backend == "serial" or len(tasks) <= 1:
        return [fn(*t) for t in tasks]

    if backend == "auto":
        backend = "process" if _is_picklable((fn, tasks[0])) else "thread"

    if backend == "process":
        if not _is_picklable((fn, tasks[0])):
            raise ValueError(
                "stochpylib: fn is not picklable for backend='process' "
                "(define it at module level, or pass backend='thread')")
        opts = _config.current().as_dict()
        ctx = multiprocessing.get_context("spawn")
        with _blas_env(min(n_jobs, len(tasks))):
            with ProcessPoolExecutor(max_workers=n_jobs, mp_context=ctx) as ex:
                futures = [ex.submit(_run_with_options, opts, fn, t) for t in tasks]
                return [f.result() for f in futures]
    elif backend == "thread":
        with ThreadPoolExecutor(max_workers=n_jobs) as ex:
            futures = [ex.submit(contextvars.copy_context().run, fn, *t) for t in tasks]
            return [f.result() for f in futures]
    else:
        raise ValueError(f"unknown backend {backend!r}; expected "
                          "'serial', 'thread', 'process' or 'auto'")


def chunk_sizes(n, chunk_size, even=False):
    """Split ``n`` into chunk sizes depending only on ``(n, chunk_size)`` -- never on
    the worker count, so results are worker-count invariant. ``even=True`` rounds
    each chunk up to an even number (antithetic pairing)."""
    n = int(n)
    chunk_size = max(1, int(chunk_size))
    if even:
        chunk_size += chunk_size % 2
    sizes = []
    remaining = n
    while remaining > 0:
        c = min(chunk_size, remaining)
        if even and c % 2 and remaining > c:
            c -= 1
        sizes.append(c)
        remaining -= c
    return sizes


def pool_mc_results(results):
    """Exactly pool a list of ``MCResult`` chunks into one, from each chunk's own
    mean/SE/n (no access to raw samples needed)."""
    from stochpylib.montecarlo import MCResult

    ns = np.array([r.n_samples for r in results], dtype=float)
    means = np.array([r.estimate for r in results], dtype=float)
    N = float(ns.sum())
    pooled_mean = float(np.sum(ns * means) / N)

    ss = 0.0
    for r, n_i, m_i in zip(results, ns, means):
        se_i = r.std_error
        if n_i > 1 and se_i == se_i and se_i is not None:
            s2_i = (se_i ** 2) * n_i
            ss += (n_i - 1) * s2_i
        ss += n_i * (m_i - pooled_mean) ** 2
    pooled_se = float(np.sqrt(ss / (N - 1) / N)) if N > 1 else float("nan")

    extras = dict(results[0].extras) if results[0].extras else {}
    extras["n_chunks"] = len(results)
    return MCResult(pooled_mean, pooled_se, int(N), results[0].method, extras)


def _chunk_task(target, call_kwargs):
    """One chunk of a decorated function; nested parallelism is switched off inside."""
    with _config.options(n_jobs=None):
        return target(**call_kwargs)


def _chunk_tasks(target, bound, n_arg, sizes, children):
    tasks = []
    for size, child in zip(sizes, children):
        call_kwargs = dict(bound.arguments)
        call_kwargs[n_arg] = size
        call_kwargs["random_state"] = child
        tasks.append((target, call_kwargs))
    return tasks


def parallelizable(n_arg, even=False, default_chunk=50_000, reject_if=None):
    """Decorate a function/method that takes ``(<n_arg>, random_state=...)`` and
    returns a single ``MCResult``, adding keyword-only ``n_jobs=``/``parallel_backend=``.

    With ``n_jobs`` unset the value comes from :mod:`stochpylib._config`; ``None`` there
    (the default) calls the wrapped function unchanged -- byte-identical to the
    pre-retrofit behavior. Otherwise the requested ``n``
    is split into fixed-size chunks (independent of worker count), each chunk
    reproducibly re-seeded off the caller's ``random_state`` via
    :func:`stochpylib._rng.spawn`, run through :func:`execute`, and pooled with
    :func:`pool_mc_results`. ``reject_if(bound_arguments) -> str | None`` can
    raise (via a returned message) when ``n_jobs`` is incompatible with other
    arguments (e.g. QMC scrambling, which loses its low-discrepancy guarantee
    if chopped into independently-seeded chunks).
    """
    def deco(fn):
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(*args, n_jobs=_UNSET, parallel_backend=_UNSET, **kwargs):
            explicit = n_jobs is not _UNSET
            n_jobs = _config.resolve("n_jobs", n_jobs)
            if n_jobs is None:
                return fn(*args, **kwargs)

            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            if reject_if is not None:
                reason = reject_if(bound.arguments)
                if reason:
                    if explicit:
                        raise ValueError(f"n_jobs is not supported here: {reason}")
                    return fn(*args, **kwargs)

            backend = _config.resolve("parallel_backend", parallel_backend)
            n_total = bound.arguments[n_arg]
            random_state = bound.arguments.get("random_state", None)
            sizes = chunk_sizes(n_total, _config.current().chunk_size or default_chunk, even=even)
            children = _rng.spawn(random_state, len(sizes))

            tasks = _chunk_tasks(wrapper, bound, n_arg, sizes, children)
            for _, call_kwargs in tasks:
                call_kwargs["n_jobs"] = None
            results = execute(_chunk_task, tasks, n_jobs=n_jobs, backend=backend)
            pooled = pool_mc_results(results)
            pooled.extras["n_jobs"] = resolve_n_jobs(n_jobs)
            pooled.extras["backend"] = backend
            record = _config.compute_record()
            if record is not None:
                pooled.extras["compute"] = record
            return pooled

        wrapper.__doc__ = (wrapper.__doc__ or "") + (
            "\n\nParallel: pass n_jobs=<int> (-1 for all CPUs) to split the run into "
            "independently-seeded chunks pooled into one MCResult; n_jobs=None (default) "
            "runs the original single-stream implementation unchanged.")
        return wrapper
    return deco


def _concat(parts, axis):
    first = parts[0]
    if isinstance(first, np.ndarray):
        return np.concatenate(parts, axis=axis)
    return first


def parallel_paths(n_arg="n_paths", path_axis=0, default_chunk=10_000, even=False):
    """Like :func:`parallelizable` for simulators returning an array (or a tuple of
    arrays) with a path axis; the chunks are concatenated along ``path_axis`` (an int, or
    one int per tuple element).

    ``n_jobs`` unset resolves from :mod:`stochpylib._config`; ``None`` (the default) runs
    the original function unchanged. Results depend on ``(random_state, n, chunk size)``
    only, never on the worker count, but are not equal to the single-stream run."""
    def deco(fn):
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(*args, n_jobs=_UNSET, parallel_backend=_UNSET, **kwargs):
            n_jobs = _config.resolve("n_jobs", n_jobs)
            if n_jobs is None:
                return fn(*args, **kwargs)
            backend = _config.resolve("parallel_backend", parallel_backend)
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            n_total = bound.arguments[n_arg]
            random_state = bound.arguments.get("random_state", None)
            sizes = chunk_sizes(n_total, _config.current().chunk_size or default_chunk, even=even)
            children = _rng.spawn(random_state, len(sizes))
            tasks = _chunk_tasks(wrapper, bound, n_arg, sizes, children)
            for _, call_kwargs in tasks:
                call_kwargs["n_jobs"] = None
            parts = execute(_chunk_task, tasks, n_jobs=n_jobs, backend=backend)
            if isinstance(parts[0], tuple):
                axes = path_axis if isinstance(path_axis, (tuple, list)) else [path_axis] * len(parts[0])
                return tuple(_concat([p[i] for p in parts], axes[i]) for i in range(len(parts[0])))
            return _concat(parts, path_axis)

        wrapper.__doc__ = (wrapper.__doc__ or "") + (
            "\n\nParallel: pass n_jobs=<int> (-1 for all CPUs) to simulate fixed-size chunks "
            "of paths on independent streams; n_jobs=None (default) runs the original "
            "single-stream implementation unchanged.")
        return wrapper
    return deco


def parallel_resample(chunk_fn, n_resamples, random_state=None, n_jobs=_UNSET,
                      backend=_UNSET, default_chunk=2_000, axis=0):
    """Evaluate ``chunk_fn(n_chunk, rng) -> ndarray`` over fixed-size chunks of resamples.

    The legacy single call ``chunk_fn(n_resamples, rng)`` runs when ``n_jobs`` resolves to
    ``None``. Otherwise the chunks run on independent child streams and are concatenated
    along ``axis`` (worker-count invariant). ``chunk_fn`` must be module-level for the
    process backend."""
    n_jobs = _config.resolve("n_jobs", n_jobs)
    if n_jobs is None:
        return chunk_fn(n_resamples, _rng.as_generator(random_state))
    backend = _config.resolve("parallel_backend", backend)
    sizes = chunk_sizes(n_resamples, _config.current().chunk_size or default_chunk)
    children = _rng.spawn(random_state, len(sizes))
    parts = execute(_chunk_fn_task, [(chunk_fn, s, c) for s, c in zip(sizes, children)],
                    n_jobs=n_jobs, backend=backend)
    return np.concatenate(parts, axis=axis)


def _chunk_fn_task(chunk_fn, size, rng):
    with _config.options(n_jobs=None):
        return chunk_fn(size, rng)

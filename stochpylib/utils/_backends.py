"""The ONLY file in stochpylib allowed to import pandas / torch / jax / jaxlib /
numba / cupy -- and only lazily, inside function bodies, never at module import
time. ``tests/library/tests.py`` enforces both rules with an AST walk.

``utils.performance``/``utils.compat`` call into this module for anything that
actually needs one of these packages; ``stochpylib.utils`` itself, and every
other module in the library, stays importable with none of them installed.
"""

import contextlib
import functools
import importlib
import importlib.util
import numpy as _np

__all__ = []

_EXTRAS = {"pandas": "pandas", "torch": "torch", "jax": "jax", "numba": "numba",
           "cupy": "gpu"}


def is_installed(name):
    """Whether ``name`` has an importable spec, without importing it."""
    return importlib.util.find_spec(name) is not None


def import_backend(name):
    """Import ``name`` (e.g. ``"torch"``), or raise a clear ``ImportError`` naming
    the extra to install. Catches *any* import-time failure, including a package
    that is installed but broken for the running environment (e.g. numba raising
    ``Numba needs NumPy 2.3 or less`` against a newer numpy)."""
    extra = _EXTRAS.get(name, name)
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise ImportError(
            f"stochpylib.utils: {name} is optional and not usable ({exc}); "
            f"pip install 'stochpylib[{extra}]'") from exc


@functools.lru_cache(maxsize=1)
def available_backends():
    """``{name: bool}`` from a real import attempt (cached per process)."""
    out = {}
    for name in _EXTRAS:
        try:
            importlib.import_module(name)
            out[name] = True
        except ImportError:
            out[name] = False
    return out


# name -> (torch class name, {torch kwarg: fn(dist) -> float or array})
_TORCH_DIST_MAP = {
    "Normal": ("Normal", {"loc": lambda d: d.mu, "scale": lambda d: d.sigma}),
    "Exponential": ("Exponential", {"rate": lambda d: d.rate}),
    "Gamma": ("Gamma", {"concentration": lambda d: d.shape, "rate": lambda d: 1.0 / d.scale}),
    "Beta": ("Beta", {"concentration1": lambda d: d.a, "concentration0": lambda d: d.b}),
    "Uniform": ("Uniform", {"low": lambda d: d.a, "high": lambda d: d.b}),
    "LogNormal": ("LogNormal", {"loc": lambda d: d.mu, "scale": lambda d: d.sigma}),
    "Student_t": ("StudentT", {"df": lambda d: d.df}),
    "Laplace": ("Laplace", {"loc": lambda d: d.loc, "scale": lambda d: d.scale}),
    "Cauchy": ("Cauchy", {"loc": lambda d: d.loc, "scale": lambda d: d.scale}),
    "Poisson": ("Poisson", {"rate": lambda d: d.lam}),
    "Bernoulli": ("Bernoulli", {"probs": lambda d: d.p}),
    "Binomial": ("Binomial", {"total_count": lambda d: d.n, "probs": lambda d: d.p}),
    "Chi2": ("Chi2", {"df": lambda d: d.df}),
    "F": ("FisherSnedecor", {"df1": lambda d: d.d1, "df2": lambda d: d.d2}),
    "Weibull": ("Weibull", {"scale": lambda d: d.scale, "concentration": lambda d: d.shape}),
    "Gumbel": ("Gumbel", {"loc": lambda d: d.loc, "scale": lambda d: d.scale}),
    "Pareto": ("Pareto", {"scale": lambda d: d.xm, "alpha": lambda d: d.alpha}),
    "Kumaraswamy": ("Kumaraswamy", {"concentration1": lambda d: d.a,
                                    "concentration0": lambda d: d.b}),
    "VonMises": ("VonMises", {"loc": lambda d: d.mu, "concentration": lambda d: d.kappa}),
    "NegBinomial": ("NegativeBinomial", {"total_count": lambda d: d.r,
                                         "probs": lambda d: 1.0 - d.p}),
    "Dirichlet": ("Dirichlet", {"concentration": lambda d: d.alpha}),
    "MultivariateNormal": ("MultivariateNormal", {"loc": lambda d: d.mean_vec,
                                                  "covariance_matrix": lambda d: d.cov_matrix}),
}


def _mapped_name(dist, mapping):
    """First class name along ``dist``'s MRO present in ``mapping`` (so subclasses work)."""
    for klass in type(dist).__mro__:
        if klass.__name__ in mapping:
            return klass.__name__
    return None


def _numpy_logpdf(dist, x):
    x = _np.asarray(x, dtype=float)
    if getattr(dist, "is_discrete", False):
        vals = dist.pmf(x)
    else:
        vals = dist.pdf(x)
    with _np.errstate(divide="ignore"):
        return _np.log(_np.asarray(vals, dtype=float))


def _generic_torch_distribution(torch, dist, device, dtype):
    """``torch.distributions.Distribution`` delegating to a stochpylib distribution through
    numpy (``log_prob``/``sample`` work; no autograd through the density)."""
    from torch.distributions import Distribution as TorchDistribution

    class _Wrapped(TorchDistribution):
        arg_constraints = {}
        has_rsample = False

        def __init__(self):
            super().__init__(validate_args=False)

        def log_prob(self, value):
            arr = value.detach().cpu().numpy()
            return torch.as_tensor(_numpy_logpdf(dist, arr), device=device, dtype=dtype)

        def sample(self, sample_shape=torch.Size()):
            size = int(_np.prod(sample_shape)) if len(sample_shape) else 1
            draws = _np.asarray(dist.rvs(size), dtype=float).reshape(tuple(sample_shape))
            return torch.as_tensor(draws, device=device, dtype=dtype)

    return _Wrapped()


def torch_distribution(dist, device, dtype):
    """A native ``torch.distributions`` object for a stochpylib ``Distribution`` (subclasses of
    a mapped class included); any other distribution gets a numpy-backed wrapper."""
    torch = import_backend("torch")
    name = _mapped_name(dist, _TORCH_DIST_MAP)
    if name is None:
        return _generic_torch_distribution(torch, dist, device, dtype)
    torch_name, kwarg_fns = _TORCH_DIST_MAP[name]
    cls = getattr(torch.distributions, torch_name, None)
    if cls is None:
        return _generic_torch_distribution(torch, dist, device, dtype)
    kwargs = {k: torch.tensor(_np.asarray(fn(dist), dtype=float), device=device, dtype=dtype)
              for k, fn in kwarg_fns.items()}
    return cls(**kwargs)


class TorchAutodiffLogDensity:
    """Wraps a torch-written log-density ``fn(tensor) -> scalar tensor`` as a plain
    numpy callable with an exact ``.grad(x)`` via autograd -- usable directly as
    ``advanced_mcmc``'s ``grad_log_prob=``."""

    def __init__(self, fn, device="cpu", dtype="float64"):
        torch = import_backend("torch")
        self._torch = torch
        self._fn = fn
        self._device = device
        self._dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype

    def __call__(self, x):
        torch = self._torch
        t = torch.as_tensor(x, device=self._device, dtype=self._dtype)
        with torch.no_grad():
            return float(self._fn(t))

    def grad(self, x):
        torch = self._torch
        t = torch.as_tensor(x, device=self._device, dtype=self._dtype).clone()
        t.requires_grad_(True)
        val = self._fn(t)
        val.backward()
        return t.grad.detach().cpu().numpy().astype(float)


def jax_module():
    """The imported ``jax`` module (no configuration side effects)."""
    return import_backend("jax")


def jax_x64():
    """Context manager running a block in float64 (jax defaults to float32) and restoring the
    previous setting afterwards, via ``jax.enable_x64`` / ``jax.experimental.enable_x64``. On a
    jax too old to scope it, x64 is switched on globally for the process (documented fallback)."""
    jax = import_backend("jax")
    scoped = getattr(jax, "enable_x64", None)
    if scoped is None:
        try:
            from jax.experimental import enable_x64 as scoped
        except ImportError:
            scoped = None
    if scoped is not None:
        return scoped(True)
    jax.config.update("jax_enable_x64", True)
    return contextlib.nullcontext()


def jax_numpy():
    """``jax.numpy``, imported here so no other file needs a raw ``jax`` import."""
    import_backend("jax")
    import jax.numpy as jnp
    return jnp


def jax_scipy_stats():
    """``jax.scipy.stats`` (jax's own reimplementation, not ``scipy.stats``)."""
    import_backend("jax")
    import jax.scipy.stats as jsp
    return jsp


def jax_key(random_state):
    """A ``jax.random`` PRNGKey derived from a stochpylib ``random_state=``."""
    jax = import_backend("jax")
    from stochpylib import _rng

    seed = int(_rng.as_generator(random_state).integers(0, 2 ** 31 - 1))
    return jax.random.PRNGKey(seed)


class JaxAutodiffLogDensity:
    """Same contract as :class:`TorchAutodiffLogDensity`, backed by ``jax.grad``; every call runs
    in a scoped float64 context."""

    def __init__(self, fn):
        jax = import_backend("jax")
        import jax.numpy as jnp

        self._jax = jax
        self._jnp = jnp
        self._fn = fn
        self._grad_fn = jax.grad(fn)

    def __call__(self, x):
        with jax_x64():
            return float(self._fn(self._jnp.asarray(x, dtype=self._jnp.float64)))

    def grad(self, x):
        with jax_x64():
            return _np.asarray(self._grad_fn(self._jnp.asarray(x, dtype=self._jnp.float64)),
                               dtype=float)


def numba_jit(fn, cache=True):
    """``fn`` compiled with ``numba.njit`` (no fastmath, so results match plain Python)."""
    numba = import_backend("numba")
    return numba.njit(cache=cache)(fn)


def numba_facts():
    """``{installed, version}`` for numba, or ``{installed, error}`` when it is broken."""
    if not is_installed("numba"):
        return {"installed": False}
    try:
        numba = importlib.import_module("numba")
    except Exception as exc:
        return {"installed": True, "error": f"import failed: {exc}"}
    return {"installed": True, "version": numba.__version__}


def cupy_facts():
    """What CuPy and its CUDA runtime see: version, runtime/driver, device name, capability, VRAM."""
    if not is_installed("cupy"):
        return {"installed": False}
    try:
        cupy = importlib.import_module("cupy")
    except Exception as exc:
        return {"installed": True, "error": f"import failed: {exc}"}
    out = {"installed": True, "version": cupy.__version__}
    try:
        rt = cupy.cuda.runtime
        out["cuda_runtime"] = int(rt.runtimeGetVersion())
        out["cuda_driver"] = int(rt.driverGetVersion())
        out["device_count"] = int(rt.getDeviceCount())
        if out["device_count"]:
            props = rt.getDeviceProperties(0)
            name = props["name"]
            out["name"] = name.decode() if isinstance(name, bytes) else str(name)
            out["capability"] = f"{props['major']}.{props['minor']}"
            out["vram_gb"] = round(props["totalGlobalMem"] / 1e9, 1)
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def cupy_kernel_check():
    """Compile and run a tiny kernel (proves NVRTC can target this GPU's architecture)."""
    cupy = import_backend("cupy")
    kernel = cupy.ElementwiseKernel("float64 x", "float64 y", "y = x * 2.0 + 1.0",
                                    "stochpylib_probe")
    x = cupy.arange(8, dtype=cupy.float64)
    return bool(cupy.allclose(kernel(x), x * 2.0 + 1.0))


def cupy_has_device():
    """Whether cupy is installed *and* sees a CUDA device."""
    if not is_installed("cupy"):
        return False
    try:
        cupy = importlib.import_module("cupy")
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False

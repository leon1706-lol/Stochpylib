"""Plain-loop recursions that numpy cannot vectorise, written so numba can compile them.

Each kernel takes and returns float64 arrays only. ``get(name)`` returns ``None`` while the
``jit`` option is ``off`` (callers then run their original code, unchanged) and otherwise a
callable that runs the numba-compiled kernel, falling back to the pure-Python kernel (with
one warning) if compilation fails and ``jit="auto"``. The pure functions are public to the
tests so the compiled and interpreted results can be compared directly.
"""

import math
import warnings

import numpy as np

from stochpylib import _config


def garch_variance(e2, omega, alpha, beta, backcast):
    """sigma2_t = omega + sum a_i e2_{t-i} + sum b_j sigma2_{t-j}; early values = backcast."""
    n = e2.shape[0]
    m = max(alpha.shape[0], beta.shape[0])
    s2 = np.empty(n)
    for t in range(n):
        s2[t] = backcast
    for t in range(m, n):
        s = omega
        for i in range(alpha.shape[0]):
            s += alpha[i] * e2[t - 1 - i]
        for j in range(beta.shape[0]):
            s += beta[j] * s2[t - 1 - j]
        s2[t] = s
    return s2


def egarch_variance(e, omega, alpha, gamma, beta, ln0):
    """log sigma2_t = w + a(|z|-E|z|) + g z + b log sigma2_{t-1}, z = e / sigma."""
    n = e.shape[0]
    ez = math.sqrt(2.0 / math.pi)
    lns2 = np.empty(n)
    for t in range(n):
        lns2[t] = ln0
    for t in range(1, n):
        z = e[t - 1] / math.sqrt(math.exp(lns2[t - 1]))
        lns2[t] = omega + alpha * (abs(z) - ez) + gamma * z + beta * lns2[t - 1]
    out = np.empty(n)
    for t in range(n):
        out[t] = math.exp(lns2[t])
    return out


def arma_innovations(y, c, ar_lags, ar_coefs, ma_lags, ma_coefs):
    """Conditional-sum-of-squares innovations with zero pre-sample residuals."""
    n = y.shape[0]
    e = np.zeros(n)
    for t in range(n):
        s = c
        for k in range(ar_lags.shape[0]):
            if t - ar_lags[k] >= 0:
                s += ar_coefs[k] * y[t - ar_lags[k]]
        for k in range(ma_lags.shape[0]):
            if t - ma_lags[k] >= 0:
                s += ma_coefs[k] * e[t - ma_lags[k]]
        e[t] = y[t] - s
    return e


def arma_simulate(e, c, ar_lags, ar_coefs, ma_lags, ma_coefs):
    """``y_t = c + sum phi_k y_{t-k} + sum theta_k e_{t-k} + e_t`` for given shocks ``e``."""
    n = e.shape[0]
    y = np.zeros(n)
    for t in range(n):
        s = c
        for k in range(ar_lags.shape[0]):
            if t - ar_lags[k] >= 0:
                s += ar_coefs[k] * y[t - ar_lags[k]]
        for k in range(ma_lags.shape[0]):
            if t - ma_lags[k] >= 0:
                s += ma_coefs[k] * e[t - ma_lags[k]]
        y[t] = s + e[t]
    return y


PURE = {
    "garch_variance": garch_variance,
    "egarch_variance": egarch_variance,
    "arma_innovations": arma_innovations,
    "arma_simulate": arma_simulate,
}

_CACHE = {}


class _Kernel:
    def __init__(self, name, jitted, strict):
        self.name = name
        self.pure = PURE[name]
        self.jitted = jitted
        self.strict = strict

    def __call__(self, *args):
        if self.jitted is not None:
            try:
                return self.jitted(*args)
            except Exception as exc:
                if self.strict:
                    raise
                warnings.warn(f"stochpylib: numba kernel {self.name!r} failed ({exc}); "
                              "using the pure-Python kernel", RuntimeWarning, stacklevel=2)
                self.jitted = None
        return self.pure(*args)


def get(name):
    """The compiled kernel for the ``jit`` option in force, or ``None`` -- ``off``, or ``auto``
    with no usable numba -- meaning the caller runs its original (faster-than-pure) code."""
    mode = _config.current().jit
    if mode == "off":
        return None
    key = (name, mode)
    if key not in _CACHE:
        from stochpylib.utils import _backends

        jitted = None
        if mode == "numba" or _backends.is_installed("numba"):
            try:
                jitted = _backends.numba_jit(PURE[name])
            except ImportError:
                if mode == "numba":
                    raise
        _CACHE[key] = None if jitted is None else _Kernel(name, jitted, strict=(mode == "numba"))
    return _CACHE[key]


def lag_arrays(lag_map):
    """A ``{lag: coef}`` map as ``(int64 lags, float64 coefs)`` arrays."""
    lags = np.fromiter(lag_map.keys(), dtype=np.int64, count=len(lag_map))
    coefs = np.fromiter((float(v) for v in lag_map.values()), dtype=np.float64, count=len(lag_map))
    return lags, coefs

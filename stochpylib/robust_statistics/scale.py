"""Robust scale estimators.

``MedianAbsoluteDeviation``/``IQR_Scale`` are the classic simple robust
scales; ``Qn_Estimator``/``Sn_Estimator`` (Rousseeuw & Croux 1993) trade the
25% breakdown point of the MAD for higher Gaussian efficiency without
requiring a location estimate; ``RobustStd`` dispatches to all of them plus
Huber/biweight/tau scale M-estimators.
"""

import functools

import numpy as np

from stochpylib._parallel import parallel_resample
from stochpylib.robust_statistics._base import RobustEstimator
from stochpylib.robust_statistics._common import (
    _biweight_midvariance, _kth_pairwise, _lomed, _mad, _QN_CONST, _rng,
    _SN_CONST, _tau_scale,
)

__all__ = ["MedianAbsoluteDeviation", "Qn_Estimator", "Sn_Estimator", "RobustStd", "IQR_Scale"]


def _sn_himedians(x):
    """``himed_j |x_i - x_j|`` for every ``i`` of a sorted sample in O(n log n).

    For row ``i`` the distances are ``{0} U L U R`` with ``L_k = x_i - x_{i-k}`` and
    ``R_k = x_{i+k} - x_i`` (both non-decreasing), so the element of 0-based rank ``n // 2`` is the
    ``(n // 2 - 1)``-th of the union of two sorted arrays; all rows run one vectorised binary
    search for how many elements the left array contributes.
    """
    n = len(x)
    t = n // 2 - 1
    i = np.arange(n)
    lo = np.maximum(0, t + 1 - (n - 1 - i))
    hi = np.minimum(i, t + 1)
    for _ in range(int(np.ceil(np.log2(n + 1))) + 2):
        active = lo < hi
        if not active.any():
            break
        mid = (lo + hi) // 2
        d1 = t - mid
        a_val = x[i] - x[np.clip(i - 1 - mid, 0, n - 1)]
        b_val = x[np.clip(i + 1 + d1, 0, n - 1)] - x[i]
        ok = (mid >= i) | (d1 < 0) | (b_val <= a_val)
        hi = np.where(active & ok, mid, hi)
        lo = np.where(active & ~ok, mid + 1, lo)
    c = lo
    left = np.where(c > 0, x[i] - x[np.clip(i - c, 0, n - 1)], -np.inf)
    right = np.where(t - c >= 0, x[np.clip(i + 1 + t - c, 0, n - 1)] - x[i], -np.inf)
    return np.maximum(left, right)


def _bootstrap_se(x, statistic, n_boot, random_state):
    if n_boot is None or n_boot <= 0:
        return float("nan"), None
    rng = _rng(random_state)
    boot = parallel_resample(functools.partial(_boot_chunk, x, statistic), n_boot, rng)
    return float(np.std(boot, ddof=1)), boot


def _boot_chunk(x, statistic, size, rng):
    idx = rng.integers(0, len(x), size=(size, len(x)))
    return np.array([statistic(x[row]) for row in idx])


class MedianAbsoluteDeviation(RobustEstimator):
    """Median absolute deviation from the median, ``normal=True`` scaling it
    to be consistent for sigma at the Gaussian (matches
    ``scipy.stats.median_abs_deviation(x, scale="normal")``)."""

    method = "MAD"

    def __init__(self, center=None, normal=True, n_boot=200, random_state=None):
        self.center = center
        self.normal = bool(normal)
        self.n_boot = int(n_boot)
        self.random_state = random_state

    def _fit(self, x):
        est = _mad(x, center=self.center, normal=self.normal)
        se, boot = _bootstrap_se(
            x, lambda xx: _mad(xx, center=self.center, normal=self.normal),
            self.n_boot, self.random_state)
        return est, se, {"bootstrap_distribution": boot}


class IQR_Scale(RobustEstimator):
    """Interquartile-range scale, ``normal=True`` scaling by
    ``1 / (2*Phi^-1(0.75))`` (matches ``scipy.stats.iqr(x, scale="normal")``)."""

    method = "IQR scale"

    def __init__(self, normal=True, q=(0.25, 0.75), interpolation="linear", n_boot=200,
                random_state=None):
        self.normal = bool(normal)
        self.q = q
        self.interpolation = interpolation
        self.n_boot = int(n_boot)
        self.random_state = random_state

    def _statistic(self, x):
        lo, hi = np.quantile(x, self.q, method=self.interpolation)
        iqr = float(hi - lo)
        from stochpylib.robust_statistics._common import _IQR_CONST
        return iqr / _IQR_CONST if self.normal else iqr

    def _fit(self, x):
        est = self._statistic(x)
        se, boot = _bootstrap_se(x, self._statistic, self.n_boot, self.random_state)
        return est, se, {"bootstrap_distribution": boot}


class Qn_Estimator(RobustEstimator):
    """Rousseeuw & Croux (1993) Qn scale: ``2.2219 * {|x_i - x_j|}_(k)`` for
    ``k = C(h, 2)``, ``h = floor(n/2) + 1`` -- 50% breakdown, ~82% Gaussian
    efficiency, no location estimate needed. Matches
    ``statsmodels.robust.scale.qn_scale`` exactly (no finite-sample
    correction beyond the asymptotic constant)."""

    method = "Qn"

    def __init__(self, normal=True, n_boot=200, random_state=None):
        self.normal = bool(normal)
        self.n_boot = int(n_boot)
        self.random_state = random_state

    def _statistic(self, x):
        n = len(x)
        if n < 2:
            return 0.0
        h = n // 2 + 1
        k = h * (h - 1) // 2
        d = _kth_pairwise(x, k, kind="diff")
        return _QN_CONST * d if self.normal else d

    def _fit(self, x):
        est = self._statistic(x)
        se, boot = _bootstrap_se(x, self._statistic, self.n_boot, self.random_state)
        return est, se, {"bootstrap_distribution": boot}


class Sn_Estimator(RobustEstimator):
    """Rousseeuw & Croux (1993) Sn scale: ``1.1926 * lomed_i himed_j |x_i -
    x_j|`` -- 50% breakdown, ~58% Gaussian efficiency, O(n log n) in
    practice (vectorised binary-search selection); ``chunk`` is accepted for backward
    compatibility and unused."""

    method = "Sn"

    def __init__(self, normal=True, n_boot=200, random_state=None, chunk=256):
        self.normal = bool(normal)
        self.n_boot = int(n_boot)
        self.random_state = random_state
        self.chunk = int(chunk)

    def _statistic(self, x):
        n = len(x)
        if n < 2:
            return 0.0
        himeds = _sn_himedians(np.sort(np.asarray(x, dtype=float)))
        s = _lomed(himeds)
        return _SN_CONST * s if self.normal else s

    def _fit(self, x):
        est = self._statistic(x)
        se, boot = _bootstrap_se(x, self._statistic, self.n_boot, self.random_state)
        return est, se, {"bootstrap_distribution": boot}


_ROBUST_STD_METHODS = ("mad", "qn", "sn", "iqr", "huber", "biweight", "tau")


class RobustStd(RobustEstimator):
    """Dispatcher over every scale-M-estimator in this submodule: ``"mad"``,
    ``"qn"``, ``"sn"``, ``"iqr"`` (delegate to the classes above),
    ``"huber"`` (Huber's proposal 2), ``"biweight"`` (biweight midvariance,
    c=9), ``"tau"`` (Yohai-Zamar tau-scale)."""

    method = "robust std"

    def __init__(self, method="mad", n_boot=200, random_state=None, **kwargs):
        if method not in _ROBUST_STD_METHODS:
            raise ValueError(f"method must be one of {_ROBUST_STD_METHODS}")
        self.method_ = method
        self.kwargs = kwargs
        self.n_boot = int(n_boot)
        self.random_state = random_state

    def _statistic(self, x):
        m = self.method_
        if m == "mad":
            return _mad(x, normal=True, **self.kwargs)
        if m == "qn":
            return Qn_Estimator(**self.kwargs)._statistic(x)
        if m == "sn":
            return Sn_Estimator(**self.kwargs)._statistic(x)
        if m == "iqr":
            return IQR_Scale(**self.kwargs)._statistic(x)
        if m == "huber":
            from stochpylib.robust_statistics._common import _huber_proposal2
            _, s = _huber_proposal2(x, **self.kwargs)
            return s
        if m == "biweight":
            return _biweight_midvariance(x, **self.kwargs)
        if m == "tau":
            _, s = _tau_scale(x, **self.kwargs)
            return s
        raise ValueError(f"unknown method {m!r}")

    def _fit(self, x):
        est = self._statistic(x)
        location = None
        if self.method_ == "huber":
            from stochpylib.robust_statistics._common import _huber_proposal2
            location, est = _huber_proposal2(x, **self.kwargs)
        elif self.method_ == "tau":
            location, est = _tau_scale(x, **self.kwargs)
        se, boot = _bootstrap_se(x, self._statistic, self.n_boot, self.random_state)
        extras = {"bootstrap_distribution": boot}
        if location is not None:
            extras["location_"] = location
        return est, se, extras

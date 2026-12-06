"""Parametric survival regression-free fits with right censoring.

Every fitter maximises the censored likelihood
``L = prod f(t_i)^d_i * S(t_i)^(1-d_i)`` over its parameters, exposes ``params_`` (dict), ``aic``,
and closed-form ``survival_`` / ``hazard_`` evaluators. Positive parameters are optimised in log
space with L-BFGS-B on exact native-autodiff gradients (finite differences if a log-density cannot
be traced); the observed information (autodiff Hessian) gives ``variance_matrix_`` (on the
natural-parameter scale by the delta method), ``standard_errors_`` and ``confidence_intervals_``
(Wald, 95%). Exponential uses its closed-form MLE (and its exact information).
"""

import numpy as np
from stochpylib._lazy import optimize

from stochpylib import _autodiff
from stochpylib.survival._base import SurvivalFitter, _check_durations_events

__all__ = [
    "WeibullSurvival", "ExponentialSurvival", "LogNormalSurvival",
    "LogLogisticSurvival", "GompertzSurvival",
]

_EPS = 1e-12
_Z95 = 1.959963984540054


def _expm1_over_x(x):
    """``expm1(x) / x`` with its Taylor limit at 0 (jet-safe)."""
    small = np.abs(x) < 1e-8
    safe = np.where(small, 1.0, x)
    return np.where(small, 1.0 + 0.5 * x, np.expm1(safe) / safe)


def _log_ndtr_neg(z):
    """``log Phi(-z)`` = log of the standard-normal survival (jet-safe)."""
    from scipy import special
    return special.log_ndtr(-z)


class _ParametricBase(SurvivalFitter):
    """Subclasses define ``_names``, ``_log_density``/``_log_survival`` (jet-safe numpy only),
    the numeric ``_survival``/``_hazard`` evaluators and ``_initial``. ``_positive`` flags which
    parameters are optimised in log space (the rest are unconstrained)."""

    _positive = None

    def __init__(self):
        self.params_ = None
        self.loglik_ = None
        self.n_obs_ = 0

    def _survival(self, t, theta):
        raise NotImplementedError

    def _hazard(self, t, theta):
        raise NotImplementedError

    def _log_density(self, t, theta):
        raise NotImplementedError

    def _log_survival(self, t, theta):
        raise NotImplementedError

    def _initial(self, t, e):
        raise NotImplementedError

    def _density(self, t, theta):
        return np.exp(self._log_density(np.maximum(np.asarray(t, dtype=float), _EPS), theta))

    def _flags(self):
        return np.array(self._positive if self._positive is not None
                        else [True] * len(self._names), dtype=bool)

    def _to_theta(self, x):
        flags = self._flags()
        return np.where(flags, np.exp(x), x)

    def _loglik_x(self, x, t, e):
        flags = self._flags()
        theta = np.where(flags, np.exp(np.where(flags, x, 0.0)), x)
        t = np.maximum(t, _EPS)
        return np.sum(e * self._log_density(t, theta) + (1.0 - e) * self._log_survival(t, theta))

    def fit(self, durations, events=None):
        t, e = _check_durations_events(durations, events)
        self.n_obs_ = len(t)
        flags = self._flags()
        theta0 = np.asarray(self._initial(t, e), dtype=float)
        x0 = np.where(flags, np.log(np.maximum(theta0, 1e-8)), theta0)
        use_ad = {"ok": True}

        def fun(x):
            if use_ad["ok"]:
                try:
                    v, g = _autodiff.value_and_grad(lambda z: -self._loglik_x(z, t, e), x)
                    if np.isfinite(v) and np.all(np.isfinite(g)):
                        return float(v), np.asarray(g, dtype=float)
                except _autodiff.AutodiffError:
                    use_ad["ok"] = False
            v = float(-self._loglik_x(np.asarray(x, dtype=float), t, e))
            return (v if np.isfinite(v) else 1e12), _fd_grad(lambda z: float(
                -self._loglik_x(z, t, e)), x)

        res = optimize.minimize(fun, x0, jac=True, method="L-BFGS-B",
                                options={"maxiter": 2000, "ftol": 1e-13, "gtol": 1e-9})
        x = res.x
        theta = self._to_theta(x)
        self.params_ = dict(zip(self._names, [float(v) for v in theta]))
        self.loglik_ = float(self._loglik_x(x, t, e))
        self.aic_ = -2.0 * self.loglik_ + 2.0 * len(theta)
        self.converged_ = bool(res.success)
        self._set_inference(x, t, e)
        return self

    def _set_inference(self, x, t, e):
        H = _autodiff.try_hessian(lambda z: -self._loglik_x(z, t, e), x)
        if H is None:
            H = _fd_hessian(lambda z: float(-self._loglik_x(z, t, e)), x)
        try:
            cov_x = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            cov_x = np.linalg.pinv(H)
        cov_x = 0.5 * (cov_x + cov_x.T)
        scale = np.where(self._flags(), np.exp(x), 1.0)
        cov = cov_x * np.outer(scale, scale)
        self.variance_matrix_ = cov
        se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
        self.standard_errors_ = dict(zip(self._names, [float(v) for v in se]))
        lo, hi = [], []
        for j, flag in enumerate(self._flags()):
            sx = np.sqrt(max(cov_x[j, j], 0.0))
            if flag:
                lo.append(float(np.exp(x[j] - _Z95 * sx)))
                hi.append(float(np.exp(x[j] + _Z95 * sx)))
            else:
                lo.append(float(x[j] - _Z95 * sx))
                hi.append(float(x[j] + _Z95 * sx))
        self.confidence_intervals_ = {n: (a, b) for n, a, b in zip(self._names, lo, hi)}

    def _require_fit(self):
        if self.params_ is None:
            raise RuntimeError("fit() must be called first")

    def _theta(self):
        return np.array([self.params_[k] for k in self._names], dtype=float)

    def survival_(self, times):
        self._require_fit()
        return self._survival(np.asarray(times, dtype=float), self._theta())

    def predict(self, times):
        """Fitted survival probability at ``times`` (the shared fitter surface)."""
        return self.survival_(times)

    def hazard_(self, times):
        self._require_fit()
        return self._hazard(np.asarray(times, dtype=float), self._theta())

    def aic(self):
        self._require_fit()
        return self.aic_

    def loglik(self):
        self._require_fit()
        return self.loglik_


def _fd_grad(f, x, eps=1e-6):
    x = np.asarray(x, dtype=float)
    g = np.empty_like(x)
    for i in range(len(x)):
        h = eps * max(1.0, abs(x[i]))
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        g[i] = (f(xp) - f(xm)) / (2 * h)
    return g


def _fd_hessian(f, x, eps=1e-4):
    x = np.asarray(x, dtype=float)
    n = len(x)
    H = np.empty((n, n))
    for i in range(n):
        h = eps * max(1.0, abs(x[i]))
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        H[:, i] = (_fd_grad(f, xp) - _fd_grad(f, xm)) / (2 * h)
    return 0.5 * (H + H.T)


class WeibullSurvival(_ParametricBase):
    """Weibull survival: S(t) = exp(-(t/scale)^shape)."""

    _names = ("shape", "scale")

    def _initial(self, t, e):
        m = max(float(np.mean(t[e == 1])) if e.any() else float(np.mean(t)),
                1e-3)
        return np.array([1.0, m])

    def _log_survival(self, t, th):
        k, lam = th[0], th[1]
        return -np.exp(k * (np.log(t) - np.log(lam)))

    def _log_density(self, t, th):
        k, lam = th[0], th[1]
        lr = np.log(t) - np.log(lam)
        return np.log(k) - np.log(lam) + (k - 1.0) * lr - np.exp(k * lr)

    def _survival(self, t, th):
        k, lam = th
        return np.exp(-np.maximum(t / lam, 0.0) ** k)

    def _hazard(self, t, th):
        k, lam = th
        tt = np.maximum(t, 0.0)
        return (k / lam) * np.maximum(tt / lam, 0.0) ** (k - 1.0)


class ExponentialSurvival(_ParametricBase):
    """Exponential survival with closed-form censored MLE for the rate."""

    _names = ("rate",)

    def fit(self, durations, events=None):
        t, e = _check_durations_events(durations, events)
        self.n_obs_ = len(t)
        total_time = float(np.sum(t))
        n_events = float(np.sum(e))
        rate = n_events / max(total_time, _EPS)
        self.params_ = {"rate": rate}
        ll = float(np.sum(e * np.log(rate) - rate * t))
        self.loglik_ = ll
        self.aic_ = -2.0 * ll + 2.0
        self.converged_ = True
        var = rate ** 2 / n_events if n_events > 0 else np.inf
        self.variance_matrix_ = np.array([[var]])
        self.standard_errors_ = {"rate": float(np.sqrt(var))}
        sx = 1.0 / np.sqrt(n_events) if n_events > 0 else np.inf
        self.confidence_intervals_ = {"rate": (float(rate * np.exp(-_Z95 * sx)),
                                               float(rate * np.exp(_Z95 * sx)))}
        return self

    def _log_survival(self, t, th):
        return -th[0] * t

    def _log_density(self, t, th):
        return np.log(th[0]) - th[0] * t

    def _survival(self, t, th):
        (rate,) = th
        return np.exp(-rate * np.maximum(t, 0.0))

    def _hazard(self, t, th):
        (rate,) = th
        return np.full_like(np.asarray(t, dtype=float), rate)


class LogNormalSurvival(_ParametricBase):
    """Log-normal survival: log T ~ N(mu, sigma^2); ``mu`` is unconstrained, ``sigma > 0``."""

    _names = ("mu", "sigma")
    _positive = (False, True)

    def _initial(self, t, e):
        lt = np.log(np.maximum(t[e == 1] if e.any() else t, 1e-6))
        return np.array([float(np.mean(lt)), max(float(np.std(lt)), 1e-2)])

    def _log_survival(self, t, th):
        z = (np.log(t) - th[0]) / th[1]
        return _log_ndtr_neg(z)

    def _log_density(self, t, th):
        z = (np.log(t) - th[0]) / th[1]
        return -0.5 * z * z - np.log(t) - np.log(th[1]) - 0.9189385332046727

    def _survival(self, t, th):
        mu, sig = th
        from scipy import special
        z = (np.log(np.maximum(t, 1e-300)) - mu) / sig
        return 0.5 * special.erfc(z / np.sqrt(2.0))

    def _hazard(self, t, th):
        mu, sig = th
        tt = np.maximum(t, 1e-300)
        z = (np.log(tt) - mu) / sig
        logpdf = -0.5 * z * z - np.log(tt * sig) - 0.9189385332046727
        return np.exp(logpdf - _log_ndtr_neg(z))


class LogLogisticSurvival(_ParametricBase):
    """Log-logistic survival: S(t) = 1/(1+(t/alpha)^beta)."""

    _names = ("alpha", "beta")

    def _initial(self, t, e):
        m = max(float(np.median(t)), 1e-3)
        return np.array([m, 1.5])

    def _log_survival(self, t, th):
        a, b = th[0], th[1]
        return -np.logaddexp(0.0, b * (np.log(t) - np.log(a)))

    def _log_density(self, t, th):
        a, b = th[0], th[1]
        lr = b * (np.log(t) - np.log(a))
        return np.log(b) - np.log(t) + lr - 2.0 * np.logaddexp(0.0, lr)

    def _survival(self, t, th):
        a, b = th
        r = np.maximum(t / a, 0.0) ** b
        return 1.0 / (1.0 + r)

    def _hazard(self, t, th):
        a, b = th
        tt = np.maximum(t, 1e-300)
        r = (tt / a) ** b
        return (b / tt) * r / (1.0 + r)


class GompertzSurvival(_ParametricBase):
    """Gompertz survival: h(t)=a*exp(b*t), S(t)=exp(-(a/b) expm1(b t)); ``a > 0`` and ``b`` is
    unconstrained (a negative ``b`` is a decreasing hazard); ``b -> 0`` is the exponential model."""

    _names = ("a", "b")
    _positive = (True, False)

    def _initial(self, t, e):
        m = max(float(np.mean(t)), 1e-3)
        return np.array([max(1.0 / m, 1e-3), 0.05])

    def _log_survival(self, t, th):
        a, b = th[0], th[1]
        return -a * t * _expm1_over_x(b * t)

    def _log_density(self, t, th):
        a, b = th[0], th[1]
        return np.log(a) + b * t - a * t * _expm1_over_x(b * t)

    def _survival(self, t, th):
        a, b = th
        tt = np.maximum(t, 0.0)
        return np.exp(-a * tt * _expm1_over_x(b * tt))

    def _hazard(self, t, th):
        a, b = th
        return a * np.exp(b * np.maximum(t, 0.0))

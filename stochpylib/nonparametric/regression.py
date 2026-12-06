"""Nonparametric smoothers and regressors: local polynomial (Nadaraya-Watson/
local-linear), isotonic (PAVA), spline (P-spline / smoothing-spline), a GP
facade, and local quantile regression.
"""

import math

import numpy as np
from stochpylib._lazy import optimize

from stochpylib._neighbors import sorted_window
from stochpylib.nonparametric._base import NonparametricRegressor
from stochpylib.nonparametric._common import (
    _bspline_design, _bspline_knots, _kernel_fn, _kernel_radius, _pava_weighted,
    _select_bandwidth,
)

__all__ = ["LocalPolynomialReg", "IsotonicRegression", "SplineRegression",
           "GPR_Nonparametric", "QuantileRegression"]


class LocalPolynomialReg(NonparametricRegressor):
    """Local polynomial regression: ``degree=0`` is Nadaraya-Watson,
    ``degree=1`` (default) is local-linear. Matches
    ``statsmodels.nonparametric.kernel_regression.KernelReg(reg_type="lc"/"ll",
    bw=[h])`` exactly at a fixed bandwidth. ``bandwidth="gcv"`` minimizes the
    leave-one-out weighted generalized cross-validation score.

    Each query only touches the data inside the kernel's support (a binary-searched window of the
    sorted ``x``; the Gaussian is cut where ``K(u)/K(0) < 1e-16``), so a prediction costs
    ``O(log n + m)`` for ``m`` points in the window; ``n_kernel_evals_`` counts the kernel
    evaluations of the last ``fit``/``predict``. ``smoother_matrix_`` is the dense ``n x n``
    smoother of the selected bandwidth.
    """

    def __init__(self, degree=1, bandwidth="gcv", kernel="gaussian"):
        self.degree = degree
        self.bandwidth = bandwidth
        self.kernel = kernel

    def _prepare(self, X, y):
        x = X[:, 0]
        order = np.argsort(x, kind="stable")
        self._order = order
        self._rank = np.empty_like(order)
        self._rank[order] = np.arange(len(order))
        self._xs = x[order]
        self._ys = y[order]

    def _local(self, x0, h):
        """``(value, smoother row over the window, lo, hi)`` at ``x0``."""
        xs, ys = self._xs, self._ys
        lo, hi = sorted_window(xs, [x0], _kernel_radius(self.kernel) * h)
        lo, hi = int(lo[0]), int(hi[0])
        xw, yw = xs[lo:hi], ys[lo:hi]
        self.n_kernel_evals_ += hi - lo
        w = _kernel_fn(self.kernel)((xw - x0) / h)
        if self.degree == 0:
            sw = float(np.sum(w))
            if sw > 0:
                return float(np.sum(w * yw) / sw), w / sw, lo, hi
            return float(np.mean(ys)), w, lo, hi
        Z = np.column_stack([np.ones_like(xw), xw - x0])
        WZ = Z * w[:, None]
        A = WZ.T @ Z + 1e-12 * np.eye(2)
        try:
            beta = np.linalg.solve(A, WZ.T @ yw)
            M = np.linalg.solve(A, WZ.T)
        except np.linalg.LinAlgError:
            beta = np.linalg.lstsq(WZ.T @ Z, WZ.T @ yw, rcond=None)[0]
            M = np.linalg.pinv(WZ.T @ Z) @ WZ.T
        return float(beta[0]), M[0, :], lo, hi

    def _fit(self, X, y):
        self.n_kernel_evals_ = 0
        self._prepare(X, y)
        x = X[:, 0]
        if self.bandwidth == "gcv":
            h = self._select_gcv(x, y)
        else:
            h = _select_bandwidth(x, self.bandwidth, self.kernel)
        self.bandwidth_ = h
        n = len(x)
        S = np.zeros((n, n))
        for i in range(n):
            _, row, lo, hi = self._local(x[i], h)
            S[i, self._order[lo:hi]] = row
        self.smoother_matrix_ = S
        self.df_ = float(np.trace(S))
        self._trace_sst = float(np.sum(S * S))
        self._se = self._pointwise_se(S, y)
        self.fitted_ = S @ y

    def _select_gcv(self, x, y, h_grid=None):
        from stochpylib.nonparametric._common import _bw_silverman
        h0 = _bw_silverman(x)
        if h_grid is None:
            h_grid = np.geomspace(0.2 * h0, 4.0 * h0, 20)
        n = len(x)
        best_h, best_score = float(h_grid[0]), np.inf
        for h in h_grid:
            fitted = np.empty(n)
            trace_s = 0.0
            for i in range(n):
                val, row, lo, hi = self._local(x[i], h)
                fitted[i] = val
                pos = self._rank[i]
                trace_s += row[pos - lo] if lo <= pos < hi else 0.0
            resid = y - fitted
            denom = 1.0 - trace_s / n
            score = np.mean(resid ** 2) / denom ** 2 if denom > 1e-6 else np.inf
            if score < best_score:
                best_score, best_h = score, float(h)
        return best_h

    @staticmethod
    def _pointwise_se(S, y):
        n = len(y)
        fitted = S @ y
        resid = y - fitted
        df_res = max(n - 2 * np.trace(S) + float(np.sum(S * S)), 1.0)
        sigma2 = float(np.sum(resid ** 2) / df_res)
        var_row = sigma2 * np.sum(S ** 2, axis=1)
        return np.sqrt(np.clip(var_row, 0, None))

    def predict(self, X, return_std=False):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        self.n_kernel_evals_ = 0
        h = self.bandwidth_
        n = len(self.y_)
        resid = self.y_ - self.fitted_
        df_res = max(n - 2 * self.df_ + self._trace_sst, 1.0)
        sigma2 = float(np.sum(resid ** 2) / df_res)
        preds, ses = [], []
        for xi in X[:, 0]:
            val, s_row, _, _ = self._local(xi, h)
            preds.append(val)
            if return_std:
                ses.append(math.sqrt(max(sigma2 * float(np.sum(s_row ** 2)), 0.0)))
        preds = np.array(preds)
        if return_std:
            return preds, np.array(ses)
        return preds


class IsotonicRegression(NonparametricRegressor):
    """Weighted pool-adjacent-violators isotonic regression. Matches
    ``scipy.optimize.isotonic_regression`` exactly (sorted by ``X``).
    """

    def __init__(self, increasing=True, out_of_bounds="clip"):
        self.increasing = increasing
        self.out_of_bounds = out_of_bounds

    def _fit(self, X, y, sample_weight=None):
        x = X[:, 0]
        order = np.argsort(x, kind="mergesort")
        self._x_sorted = x[order]
        w = None if sample_weight is None else np.asarray(sample_weight, dtype=float)[order]
        fitted_sorted = _pava_weighted(y[order], w, increasing=self.increasing)
        self._y_sorted = fitted_sorted
        fitted = np.empty_like(y)
        fitted[order] = fitted_sorted
        self.fitted_ = fitted

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        y = np.asarray(y, dtype=float).ravel()
        self.X_, self.y_ = X, y
        self._fit(X, y, sample_weight)
        self.resid_ = y - self.fitted_
        return self

    def predict(self, X, return_std=False):
        X = np.asarray(X, dtype=float)
        x = X[:, 0] if X.ndim == 2 else X
        lo, hi = self._x_sorted[0], self._x_sorted[-1]
        if self.out_of_bounds == "clip":
            xc = np.clip(x, lo, hi)
        else:
            xc = x
        out = np.interp(xc, self._x_sorted, self._y_sorted)
        return out


class SplineRegression(NonparametricRegressor):
    """``method="pspline"``: B-spline basis + 2nd-difference roughness penalty
    (P-spline, Eilers-Marx), GCV-selected ``lam`` by default; at ``lam=0`` it
    is unpenalized B-spline OLS. ``method="smoothing"``: a natural cubic
    smoothing spline via ``scipy.interpolate.make_smoothing_spline`` (raw
    numerical machinery, not a statistical oracle; matches it exactly at a
    given ``lam``).
    """

    def __init__(self, method="pspline", n_knots=20, degree=3, lam="gcv"):
        self.method = method
        self.n_knots = n_knots
        self.degree = degree
        self.lam = lam

    def _fit(self, X, y):
        x = X[:, 0]
        if self.method == "smoothing":
            from scipy.interpolate import make_smoothing_spline
            order = np.argsort(x)
            lam = None if self.lam == "gcv" else self.lam
            spl = make_smoothing_spline(x[order], y[order], lam=lam)
            self._spline = spl
            self.fitted_ = spl(x)
            # scipy does not expose its internally GCV-selected lambda
            self.lam_ = lam
            self.df_ = float("nan")
            return
        if self.method != "pspline":
            raise ValueError("method must be 'pspline' or 'smoothing'")
        knots = _bspline_knots(x, self.n_knots, self.degree)
        self._knots = knots
        B = _bspline_design(x, knots, self.degree)
        p = B.shape[1]
        D = np.diff(np.eye(p), n=2, axis=0)
        P = D.T @ D
        if self.lam == "gcv":
            lam = self._select_gcv(B, P, y)
        else:
            lam = float(self.lam)
        self.lam_ = lam
        A = B.T @ B + lam * P
        beta = np.linalg.solve(A, B.T @ y)
        self._beta = beta
        S = B @ np.linalg.solve(A, B.T)
        self.df_ = float(np.trace(S))
        self.fitted_ = B @ beta

    def _select_gcv(self, B, P, y, lam_grid=None):
        n = len(y)
        if lam_grid is None:
            lam_grid = np.geomspace(1e-4, 1e4, 25)
        best_lam, best_score = 1.0, np.inf
        for lam in lam_grid:
            A = B.T @ B + lam * P
            try:
                S = B @ np.linalg.solve(A, B.T)
            except np.linalg.LinAlgError:
                continue
            fitted = S @ y
            trace_s = np.trace(S)
            denom = 1.0 - trace_s / n
            if denom <= 1e-6:
                continue
            score = np.mean((y - fitted) ** 2) / denom ** 2
            if score < best_score:
                best_score, best_lam = score, float(lam)
        return best_lam

    def predict(self, X, return_std=False):
        X = np.asarray(X, dtype=float)
        x = X[:, 0] if X.ndim == 2 else X
        if self.method == "smoothing":
            return self._spline(x)
        B = _bspline_design(x, self._knots, self.degree)
        return B @ self._beta


class GPR_Nonparametric(NonparametricRegressor):
    """Facade over :class:`stochpylib.gaussian_processes.GPRegression`
    (default RBF kernel; the observation noise is the GP's own ``noise``, learned along with
    the kernel hyperparameters when ``optimize=True`` and reported as ``noise_``): same
    nonparametric-smoother surface (``fit``/``predict(return_std=)``), reusing the library's
    exact GP inference rather than reimplementing it.
    """

    def __init__(self, kernel=None, noise=0.1, optimize=True):
        self.kernel = kernel
        self.noise = noise
        self.optimize = optimize

    def _fit(self, X, y):
        from stochpylib.gaussian_processes import GPRegression
        from stochpylib.gaussian_processes.kernels import RBFKernel
        kernel = self.kernel
        if kernel is None:
            scale = float(np.std(X[:, 0])) or 1.0
            kernel = RBFKernel(length_scale=scale, variance=float(np.var(y)) or 1.0)
        self._gp = GPRegression(kernel=kernel, noise=self.noise)
        self._gp.fit(X, y)
        if self.optimize:
            from stochpylib.gaussian_processes.hyperparams import optimize_hyperparams
            optimize_hyperparams(self._gp, optimize_noise=True)
        self.noise_ = float(self._gp.noise)
        self.fitted_ = np.asarray(self._gp.predict(X), dtype=float)

    def predict(self, X, return_std=False):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        return self._gp.predict(X, return_std=return_std)


class QuantileRegression(NonparametricRegressor):
    """Local (kernel-weighted check-loss) or global linear quantile
    regression. ``method="local"`` (default): kernel-weighted linear program
    at each query point, restricted to the points whose kernel weight is at least ``1e-6`` of
    the peak (a binary-searched window of the sorted ``x``, so the per-query cost follows the
    window size, not ``n``; ``n_kernel_evals_`` counts the window sizes of the last
    ``fit``/``predict``). ``method="linear"`` delegates to
    :func:`stochpylib.statistics.quantile_regression`. A very large
    ``bandwidth`` makes ``"local"`` converge to the global linear fit.
    """

    def __init__(self, q=0.5, bandwidth="rule", kernel="gaussian", method="local"):
        self.q = q
        self.bandwidth = bandwidth
        self.kernel = kernel
        self.method = method

    def _fit(self, X, y):
        x = X[:, 0]
        self.n_kernel_evals_ = 0
        if self.method == "linear":
            from stochpylib.statistics import quantile_regression
            self._lin = quantile_regression(x, y, q=self.q)
            self.fitted_ = self._lin.fitted_
            return
        if self.bandwidth == "rule":
            n = len(x)
            std = float(np.std(x, ddof=1))
            h = 0.9 * std * n ** (-1.0 / 5.0)
        else:
            h = float(self.bandwidth)
        self.bandwidth_ = h
        order = np.argsort(x, kind="stable")
        self._xs, self._ys = x[order], y[order]
        self.fitted_ = np.array([self._local_fit(xi, h) for xi in x])

    def _local_fit(self, x0, h):
        radius = 1.0 if self.kernel != "gaussian" else float(np.sqrt(2.0 * np.log(1e6)))
        lo, hi = sorted_window(self._xs, [x0], radius * h)
        lo, hi = int(lo[0]), int(hi[0])
        if hi - lo < 5:
            idx = np.argsort(np.abs(self._xs - x0), kind="stable")[:min(len(self._xs), 20)]
            xk, yk = self._xs[idx], self._ys[idx]
        else:
            xk, yk = self._xs[lo:hi], self._ys[lo:hi]
        self.n_kernel_evals_ += len(xk)
        w = np.clip(_kernel_fn(self.kernel)((xk - x0) / h), 1e-12, None)
        dx = xk - x0
        n = len(dx)
        c = np.concatenate([np.zeros(2), self.q * w, (1 - self.q) * w])
        A_eq = np.column_stack([np.ones(n), dx])
        A_eq = np.hstack([A_eq, np.eye(n), -np.eye(n)])
        bounds = [(None, None)] * 2 + [(0, None)] * (2 * n)
        res = optimize.linprog(c, A_eq=A_eq, b_eq=yk, bounds=bounds, method="highs")
        return float(res.x[0])

    def predict(self, X, return_std=False):
        X = np.asarray(X, dtype=float)
        x = X[:, 0] if X.ndim == 2 else X
        if self.method == "linear":
            return self._lin.extras["_predict"](x)
        self.n_kernel_evals_ = 0
        h = self.bandwidth_
        return np.array([self._local_fit(xi, h) for xi in x])

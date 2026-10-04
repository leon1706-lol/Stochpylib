"""Kriging predictors: simple, ordinary, universal, co-, indicator and disjunctive kriging.

``Kriging``/``OrdinaryKriging``/``UniversalKriging`` share one gamma-Lagrange linear system
(``_drift_matrix`` is the only thing subclasses change), so the unbounded power/linear
variogram models work. ``SimpleKriging`` uses the covariance form directly (known mean, no
unbiasedness constraint). Every predictor's ``predict(X, return_std=True)`` mirrors
``gaussian_processes.ExactInference.predict``; ``predict_result`` wraps the same output in
``timeseries.ForecastResult`` so no new result type is needed.
"""

import copy

import numpy as np
from scipy.interpolate import PchipInterpolator

from stochpylib.experimental_design._common import _pearson, _ranks
from stochpylib.experimental_design.response_surface import _hermite
from stochpylib.spatial_statistics._common import _as_coords, _as_values, _pairwise
from stochpylib.spatial_statistics.variogram import (
    ExperimentalVariogram, Semivariogram, Variogram, VariogramFitting,
)

__all__ = [
    "Kriging", "SimpleKriging", "OrdinaryKriging", "UniversalKriging", "CoKriging",
    "IndicatorKriging", "DisjunctiveKriging",
]


def _auto_variogram(X, z):
    ev = ExperimentalVariogram().fit(X, z)
    return VariogramFitting(model=["spherical", "exponential", "gaussian"]).fit(ev).variogram_


def _loo_cv(fresh, X, z):
    """Leave-one-out cross-validation diagnostics for a fitted kriging model."""
    n = len(X)
    errors = np.empty(n)
    std_errors = np.empty(n)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        m = fresh()
        m.fit(X[mask], z[mask])
        mu, s = m.predict(X[i:i + 1], return_std=True)
        errors[i] = z[i] - mu[0]
        std_errors[i] = s[0]
    standardized = errors / np.where(std_errors > 0, std_errors, np.nan)
    return {
        "errors": errors,
        "standardized_errors": standardized,
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "mean_error": float(np.mean(errors)),
        "msdr": float(np.nanmean(standardized ** 2)),
    }


class Kriging:
    """Ordinary kriging by default (``_drift_matrix`` is a constant-only column).

    ``variogram=None`` auto-fits one (``ExperimentalVariogram`` -> best of
    spherical/exponential/gaussian by AIC). ``n_neighbors`` restricts each prediction to a
    local system over its k nearest data points and ``max_dist`` to the data within that distance
    (the two combine; at least the two nearest points are always used, so a target far from every
    datum still gets a defined prediction); with neither, one global system is factored once in ``fit``.
    """

    def __init__(self, variogram=None, n_neighbors=None, max_dist=None):
        self.variogram = variogram
        self.n_neighbors = n_neighbors
        self.max_dist = max_dist

    def _drift_matrix(self, X):
        return np.ones((len(X), 1))

    def fit(self, coords, values):
        X = _as_coords(coords)
        z = _as_values(values, len(X))
        self.X_, self.z_ = X, z
        self.variogram_ = self.variogram if self.variogram is not None else _auto_variogram(X, z)
        self._p = self._drift_matrix(X[:1]).shape[1]
        if not self._local():
            self._prepare_global()
        return self

    def _local(self):
        return self.n_neighbors is not None or self.max_dist is not None

    def _neighbours(self, X0):
        """Index arrays of the data used for each target: nearest ``n_neighbors`` within ``max_dist``."""
        X = self.X_
        D = self.variogram_.distance(X0, X)
        k = len(X) if self.n_neighbors is None else min(int(self.n_neighbors), len(X))
        order = np.argsort(D, axis=1)
        out = []
        for i in range(len(X0)):
            idx = order[i]
            if self.max_dist is not None:
                near = idx[D[i, idx] <= float(self.max_dist)]
                idx = near if len(near) >= min(2, len(X)) else idx[:min(2, len(X))]
            out.append(idx[:k])
        return out

    def _prepare_global(self):
        X = self.X_
        n = len(X)
        Gamma = self.variogram_.matrix(X)
        F = self._drift_matrix(X)
        p = F.shape[1]
        A = np.zeros((n + p, n + p))
        A[:n, :n] = Gamma
        A[:n, n:] = F
        A[n:, :n] = F.T
        self._A_inv = np.linalg.inv(A)
        self._n = n

    def _solve_local(self, X0):
        X = self.X_
        m = len(X0)
        W = np.zeros((len(X), m))
        Lam = np.zeros((self._p, m))
        for i, sub in enumerate(self._neighbours(X0)):
            Xi = X[sub]
            k = len(sub)
            Gamma = self.variogram_.matrix(Xi)
            F = self._drift_matrix(Xi)
            p = F.shape[1]
            A = np.zeros((k + p, k + p))
            A[:k, :k] = Gamma
            A[:k, k:] = F
            A[k:, :k] = F.T
            g0 = self.variogram_.matrix(Xi, X0[i:i + 1]).ravel()
            f0 = self._drift_matrix(X0[i:i + 1]).ravel()
            sol = np.linalg.solve(A, np.concatenate([g0, f0]))
            W[sub, i] = sol[:k]
            Lam[:, i] = sol[k:]
        return W, Lam

    def _solve(self, X0):
        if self._local():
            return self._solve_local(X0)
        Gamma0 = self.variogram_.matrix(self.X_, X0)
        F0 = self._drift_matrix(X0).T
        RHS = np.vstack([Gamma0, F0])
        sol = self._A_inv @ RHS
        return sol[:self._n, :], sol[self._n:, :]

    def weights(self, x0):
        """The kriging weights (and Lagrange multipliers) at a single point ``x0``."""
        X0 = _as_coords(np.atleast_2d(x0))
        w, lam = self._solve(X0)
        return w[:, 0], lam[:, 0]

    def predict(self, X, return_std=False):
        X0 = _as_coords(X)
        w, lam = self._solve(X0)
        mean = (w * self.z_[:, None]).sum(axis=0)
        if not return_std:
            return mean
        Gamma0 = self.variogram_.matrix(self.X_, X0)
        F0 = self._drift_matrix(X0).T
        var = np.sum(w * Gamma0, axis=0) + np.sum(lam * F0, axis=0)
        return mean, np.sqrt(np.maximum(var, 0.0))

    def predict_result(self, X):
        from stochpylib.timeseries import ForecastResult

        mean, std = self.predict(X, return_std=True)
        return ForecastResult(mean, std)

    def cross_validate(self):
        def fresh():
            m = copy.copy(self)
            m.variogram = self.variogram_
            return m

        return _loo_cv(fresh, self.X_, self.z_)

    def __repr__(self):
        n = len(self.X_) if hasattr(self, "X_") else 0
        return f"{type(self).__name__}(n={n})"


class OrdinaryKriging(Kriging):
    """Kriging with the weights constrained to sum to 1 (``Kriging``'s default drift)."""


class UniversalKriging(Kriging):
    """Kriging with a polynomial (or external) drift, fitted by GLS.

    ``drift``: ``"linear"``/``"quadratic"`` polynomial in the coordinates, a callable
    ``f(X) -> (n,)``, or a list of such callables (each becomes one extra drift column).
    ``external_drift``, if given, is a callable ``f(X) -> (n,)`` evaluated at both the data
    and the prediction points (so cross-validation and out-of-sample prediction need no
    external array bookkeeping). With a drift, the variogram (when not given) is auto-fit on
    the OLS-detrended residuals.
    """

    def __init__(self, drift="linear", external_drift=None, variogram=None,
                 n_neighbors=None, max_dist=None):
        super().__init__(variogram=variogram, n_neighbors=n_neighbors, max_dist=max_dist)
        if not (callable(drift) or isinstance(drift, (list, tuple))
                or drift in ("linear", "quadratic")):
            raise ValueError("drift must be 'linear', 'quadratic', a callable, or a list")
        self.drift = drift
        self.external_drift = external_drift

    def _drift_matrix(self, X):
        cols = [np.ones(len(X))]
        d = X.shape[1]
        if self.drift == "linear":
            cols += [X[:, j] for j in range(d)]
        elif self.drift == "quadratic":
            cols += [X[:, j] for j in range(d)]
            cols += [X[:, j] ** 2 for j in range(d)]
            cols += [X[:, j] * X[:, k] for j in range(d) for k in range(j + 1, d)]
        elif callable(self.drift):
            cols.append(np.asarray(self.drift(X), dtype=float).ravel())
        else:
            cols += [np.asarray(f(X), dtype=float).ravel() for f in self.drift]
        if self.external_drift is not None:
            cols.append(np.asarray(self.external_drift(X), dtype=float).ravel())
        return np.column_stack(cols)

    def fit(self, coords, values):
        X = _as_coords(coords)
        z = _as_values(values, len(X))
        self.X_, self.z_ = X, z
        if self.variogram is not None:
            self.variogram_ = self.variogram
        else:
            F = self._drift_matrix(X)
            beta, *_ = np.linalg.lstsq(F, z, rcond=None)
            self.variogram_ = _auto_variogram(X, z - F @ beta)
        self._p = self._drift_matrix(X[:1]).shape[1]
        if not self._local():
            self._prepare_global()
        return self


class SimpleKriging:
    """Kriging with a known (or sample-estimated) mean, using the covariance form directly."""

    def __init__(self, variogram=None, mean=None, n_neighbors=None):
        self.variogram = variogram
        self.mean = mean
        self.n_neighbors = n_neighbors

    def fit(self, coords, values):
        X = _as_coords(coords)
        z = _as_values(values, len(X))
        self.X_, self.z_ = X, z
        self.variogram_ = self.variogram if self.variogram is not None else _auto_variogram(X, z)
        self.mean_ = float(np.mean(z)) if self.mean is None else float(self.mean)
        self._r_ = z - self.mean_
        if self.n_neighbors is None:
            C = self.variogram_.covariance_matrix(X)
            self._C_inv = np.linalg.inv(C)
        return self

    def _solve(self, X0):
        if self.n_neighbors is None:
            C0 = self.variogram_.covariance_matrix(self.X_, X0)
            return self._C_inv @ C0
        X, r = self.X_, self._r_
        k = min(int(self.n_neighbors), len(X))
        D = _pairwise(X0, X)
        idxs = np.argsort(D, axis=1)[:, :k]
        m = len(X0)
        W = np.zeros((len(X), m))
        for i in range(m):
            sub = idxs[i]
            Xi = X[sub]
            C = self.variogram_.covariance_matrix(Xi)
            c0 = self.variogram_.covariance_matrix(Xi, X0[i:i + 1]).ravel()
            W[sub, i] = np.linalg.solve(C, c0)
        return W

    def weights(self, x0):
        X0 = _as_coords(np.atleast_2d(x0))
        return self._solve(X0)[:, 0]

    def predict(self, X, return_std=False):
        X0 = _as_coords(X)
        W = self._solve(X0)
        mean = self.mean_ + (W * self._r_[:, None]).sum(axis=0)
        if not return_std:
            return mean
        C0 = self.variogram_.covariance_matrix(self.X_, X0)
        var = self.variogram_.sill - np.sum(W * C0, axis=0)
        return mean, np.sqrt(np.maximum(var, 0.0))

    def predict_result(self, X):
        from stochpylib.timeseries import ForecastResult

        mean, std = self.predict(X, return_std=True)
        return ForecastResult(mean, std)

    def cross_validate(self):
        def fresh():
            m = copy.copy(self)
            m.variogram = self.variogram_
            return m

        return _loo_cv(fresh, self.X_, self.z_)

    def __repr__(self):
        n = len(self.X_) if hasattr(self, "X_") else 0
        return f"SimpleKriging(n={n})"


class _CovarianceFunction(Variogram):
    """A bounded variogram defined by a covariance function ``C(h)`` (``gamma = C(0) - C(h)``)."""

    def __init__(self, cov, sill):
        self._cov, self._sill = cov, float(sill)

    def _gamma(self, h):
        return self._sill - self._cov(h)

    @property
    def nugget(self):
        return 0.0

    @property
    def sill(self):
        return self._sill

    @property
    def range(self):
        return float("nan")

    @property
    def is_bounded(self):
        return True


def _psd_project(M):
    M = 0.5 * (M + M.T)
    w, V = np.linalg.eigh(M)
    return (V * np.maximum(w, 0.0)) @ V.T


class CoKriging:
    """Ordinary cokriging of a primary variable from one or more secondary variables.

    ``model="mm1"`` (default; ``fit(coords1, z1, coords2, z2)``, one secondary): Markov Model 1
    (intrinsic collocated cokriging) -- the cross-covariance is ``rho * sqrt(sill1 * sill2) * corr1(h)``,
    proportional to the primary's own correlation function, which is valid by construction (Journel
    1999); ``rho`` is estimated from the primary and its nearest secondary neighbour at each site.

    ``model="lmc"`` (``fit_multi(primary, secondaries)``, any number of secondaries): the general linear
    model of coregionalization ``C_ab(h) = sum_k B_k[a, b] rho_k(h) + B_0[a, b] 1{h = 0}``. The basic
    correlation functions ``rho_k`` (``n_structures`` of the primary's fitted model type, ranges between
    a third of and the fitted range) are shared, and the coregionalization matrices ``B_k`` are fitted to
    the binned direct and cross covariances by the Goulard-Voltz weighted least-squares iteration with a
    positive-semidefinite projection after each update (Goulard & Voltz 1992), so the joint covariance is
    valid. Unbiasedness constrains the primary weights to sum to 1 and every secondary's to 0.
    """

    def __init__(self, variogram=None, cross_variogram=None, model="mm1", n_structures=2):
        if model not in ("mm1", "lmc"):
            raise ValueError("model must be 'mm1' or 'lmc'")
        self.variogram = variogram
        self.cross_variogram = cross_variogram  # accepted for API symmetry; the LMC fits its own cross terms
        self.model = model
        self.n_structures = int(n_structures)

    def _corr1(self, h):
        return self.variogram_.covariance(h) / self.variogram_.sill

    def fit(self, coords1, z1, coords2, z2):
        if self.model == "lmc":
            return self.fit_multi((coords1, z1), [(coords2, z2)])
        X1 = _as_coords(coords1)
        y1 = _as_values(z1, len(X1))
        X2 = _as_coords(coords2)
        y2 = _as_values(z2, len(X2))
        self.X1_, self.z1_, self.X2_, self.z2_ = X1, y1, X2, y2
        self.variogram_ = self.variogram if self.variogram is not None else _auto_variogram(X1, y1)
        self.sill2_ = float(np.var(y2, ddof=1)) if len(y2) > 1 else float(y2[0] ** 2)
        nearest = np.argmin(_pairwise(X1, X2), axis=1)
        self.rho_ = _pearson(y1, y2[nearest])

        n1, n2 = len(X1), len(X2)
        C11 = self.variogram_.covariance(_pairwise(X1))
        C22 = self.sill2_ * self._corr1(_pairwise(X2))
        cross_scale = self.rho_ * np.sqrt(self.variogram_.sill * self.sill2_)
        C12 = cross_scale * self._corr1(_pairwise(X1, X2))

        m = n1 + n2 + 2
        A = np.zeros((m, m))
        A[:n1, :n1] = C11
        A[:n1, n1:n1 + n2] = C12
        A[n1:n1 + n2, :n1] = C12.T
        A[n1:n1 + n2, n1:n1 + n2] = C22
        A[:n1, n1 + n2] = 1.0
        A[n1 + n2, :n1] = 1.0
        A[n1:n1 + n2, n1 + n2 + 1] = 1.0
        A[n1 + n2 + 1, n1:n1 + n2] = 1.0
        self._A_inv = np.linalg.inv(A)
        self._n1, self._n2 = n1, n2
        self._cross_scale = cross_scale
        return self

    def _binned_covariances(self, data, edges):
        V = len(data)
        means = [z.mean() for _, z in data]
        n_bins = len(edges) - 1
        Chat = np.zeros((V, V, n_bins + 1))
        count = np.zeros((V, V, n_bins + 1))
        for a in range(V):
            for b in range(a, V):
                (Xa, za), (Xb, zb) = data[a], data[b]
                D = _pairwise(Xa, Xb)
                prod = np.outer(za - means[a], zb - means[b])
                if a == b:
                    keep = ~np.eye(len(Xa), dtype=bool)
                    Chat[a, a, 0] = float(np.var(za))
                    count[a, a, 0] = len(za)
                else:
                    keep = np.ones_like(D, dtype=bool)
                    zero = D < 1e-12
                    if zero.any():
                        Chat[a, b, 0] = Chat[b, a, 0] = float(prod[zero].mean())
                        count[a, b, 0] = count[b, a, 0] = float(zero.sum())
                    keep &= ~zero
                idx = np.digitize(D, edges) - 1
                for k in range(n_bins):
                    m = keep & (idx == k)
                    if m.any():
                        Chat[a, b, k + 1] = Chat[b, a, k + 1] = float(prod[m].mean())
                        count[a, b, k + 1] = count[b, a, k + 1] = float(m.sum())
        return Chat, count

    def fit_multi(self, primary, secondaries):
        """Fit the linear model of coregionalization to the primary ``(coords, values)`` and a list of
        secondary ``(coords, values)`` pairs."""
        data = []
        for coords, vals in [primary] + list(secondaries):
            X = _as_coords(coords)
            data.append((X, _as_values(vals, len(X))))
        self.model = "lmc"
        self._data = data
        V = len(data)
        self.variogram_ = self.variogram if self.variogram is not None else _auto_variogram(*data[0])
        R = float(self.variogram_.range) if np.isfinite(float(self.variogram_.range)) else 1.0
        all_h = _pairwise(np.vstack([X for X, _ in data]))
        hmax = min(0.5 * float(all_h.max()), 3.0 * R)
        edges = np.linspace(0.0, hmax, 13)
        Chat, count = self._binned_covariances(data, edges)
        centers = 0.5 * (edges[1:] + edges[:-1])
        ranges = np.geomspace(R / 3.0, R, max(1, self.n_structures)) if self.n_structures > 1 else [R]
        model_name = getattr(self.variogram_, "model", "exponential")
        if model_name in ("linear", "power", "nugget", "matern"):
            model_name = "exponential"
        self._structures = [Semivariogram(model=model_name, nugget=0.0, sill=1.0, range=float(r))
                            for r in ranges]
        rho0 = np.zeros(len(centers) + 1)
        rho0[0] = 1.0
        basis = np.vstack([rho0] + [np.concatenate([[1.0], st.covariance(centers)]) for st in self._structures])
        K = len(basis)
        var = np.array([Chat[a, a, 0] for a in range(V)])
        B = [np.diag(var / K) for _ in range(K)]
        Wt = count
        for _ in range(300):
            change = 0.0
            for k in range(K):
                resid = Chat - sum(B[l][:, :, None] * basis[l][None, None, :] for l in range(K) if l != k)
                num = np.sum(Wt * basis[k][None, None, :] * resid, axis=2)
                den = np.sum(Wt * basis[k][None, None, :] ** 2, axis=2)
                M = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
                new = _psd_project(M)
                change = max(change, float(np.max(np.abs(new - B[k]))))
                B[k] = new
            if change < 1e-10:
                break
        self.coregionalization_ = B
        self._sill_primary = float(sum(Bk[0, 0] for Bk in B))
        self._build_system()
        return self

    def _cross_cov(self, a, b, h):
        h = np.asarray(h, dtype=float)
        out = np.where(h < 1e-12, self.coregionalization_[0][a, b], 0.0)
        for Bk, st in zip(self.coregionalization_[1:], self._structures):
            out = out + Bk[a, b] * st.covariance(h)
        return out

    def _block_cov(self, a, Xa, b, Xb):
        return self._cross_cov(a, b, _pairwise(Xa, Xb))

    def _build_system(self):
        data = self._data
        V = len(data)
        sizes = [len(X) for X, _ in data]
        N = sum(sizes)
        offs = np.concatenate([[0], np.cumsum(sizes)])
        A = np.zeros((N + V, N + V))
        for a in range(V):
            for b in range(V):
                A[offs[a]:offs[a + 1], offs[b]:offs[b + 1]] = self._block_cov(a, data[a][0], b, data[b][0])
            A[offs[a]:offs[a + 1], N + a] = 1.0
            A[N + a, offs[a]:offs[a + 1]] = 1.0
        # collocated variables under a rank-deficient coregionalization make the joint covariance singular
        A[np.arange(N), np.arange(N)] += 1e-9 * max(float(np.trace(A[:N, :N])) / N, 1e-12)
        self._A_inv = np.linalg.inv(A)
        self._offs, self._N, self._V = offs, N, V
        self.variogram_lmc_ = _CovarianceFunction(lambda h: self._cross_cov(0, 0, h), self._sill_primary)

    def predict(self, X, return_std=False):
        X0 = _as_coords(X)
        if self.model == "lmc":
            return self._predict_lmc(X0, return_std)
        c1_0 = self.variogram_.covariance(_pairwise(self.X1_, X0))
        c2_0 = self._cross_scale * self._corr1(_pairwise(self.X2_, X0))
        m = X0.shape[0]
        RHS = np.vstack([c1_0, c2_0, np.ones((1, m)), np.zeros((1, m))])
        sol = self._A_inv @ RHS
        w1 = sol[:self._n1]
        w2 = sol[self._n1:self._n1 + self._n2]
        mean = (w1 * self.z1_[:, None]).sum(axis=0) + (w2 * self.z2_[:, None]).sum(axis=0)
        if not return_std:
            return mean
        lam1 = sol[self._n1 + self._n2]
        var = self.variogram_.sill - np.sum(w1 * c1_0, axis=0) - np.sum(w2 * c2_0, axis=0) - lam1
        return mean, np.sqrt(np.maximum(var, 0.0))

    def _predict_lmc(self, X0, return_std):
        data, offs, N, V = self._data, self._offs, self._N, self._V
        c = np.vstack([self._block_cov(a, data[a][0], 0, X0) for a in range(V)])
        RHS = np.vstack([c, np.eye(V)[0][:, None] * np.ones((1, len(X0)))])
        sol = self._A_inv @ RHS
        z = np.concatenate([zz for _, zz in data])
        mean = (sol[:N] * z[:, None]).sum(axis=0)
        if not return_std:
            return mean
        var = self._sill_primary - np.sum(sol[:N] * c, axis=0) - sol[N]
        return mean, np.sqrt(np.maximum(var, 0.0))

    def __repr__(self):
        return f"CoKriging(model={self.model!r}, rho_={getattr(self, 'rho_', None)!r})"


class IndicatorKriging:
    """Non-parametric ccdf estimation: one ordinary kriging of ``I(Z <= t)`` per threshold.

    ``predict_cdf`` applies the Deutsch & Journel order-relation correction (average of the
    upward and downward monotone-clipped corrections) so the ccdf is monotone in [0, 1].
    """

    def __init__(self, thresholds, variogram=None, shared_variogram=False):
        self.thresholds = np.asarray(thresholds, dtype=float)
        if self.thresholds.ndim != 1 or len(self.thresholds) < 1:
            raise ValueError("thresholds must be a non-empty 1-D sequence")
        self.variogram = variogram
        self.shared_variogram = bool(shared_variogram)

    def fit(self, coords, values):
        X = _as_coords(coords)
        z = _as_values(values, len(X))
        self.X_, self.z_ = X, z
        v_shared = None
        if self.shared_variogram:
            mid = (z <= self.thresholds[len(self.thresholds) // 2]).astype(float)
            v_shared = self.variogram if self.variogram is not None else _auto_variogram(X, mid)
        self.models_ = []
        for t in self.thresholds:
            ind = (z <= t).astype(float)
            if self.shared_variogram:
                v = v_shared
            else:
                v = self.variogram if self.variogram is not None else _auto_variogram(X, ind)
            self.models_.append(OrdinaryKriging(variogram=v).fit(X, ind))
        return self

    def predict_cdf(self, X):
        X0 = _as_coords(X)
        P = np.column_stack([np.clip(m.predict(X0), 0.0, 1.0) for m in self.models_])
        up = np.maximum.accumulate(P, axis=1)
        down = np.minimum.accumulate(P[:, ::-1], axis=1)[:, ::-1]
        return 0.5 * (up + down)

    def predict_proba(self, X, threshold):
        """``P(Z > threshold | data)`` -- the ccdf at the nearest fitted threshold."""
        cdf = self.predict_cdf(X)
        idx = int(min(np.searchsorted(self.thresholds, threshold), len(self.thresholds) - 1))
        return 1.0 - cdf[:, idx]

    def predict(self, X):
        """E-type estimate: the mean of the ccdf, using class midpoints and data extremes."""
        cdf = self.predict_cdf(X)
        t = self.thresholds
        mids = np.concatenate(([float(self.z_.min())],
                                0.5 * (t[:-1] + t[1:]),
                                [float(self.z_.max())]))
        probs = np.diff(np.column_stack([np.zeros(len(cdf)), cdf, np.ones(len(cdf))]), axis=1)
        return (probs * mids[None, :]).sum(axis=1)

    def __repr__(self):
        return f"IndicatorKriging(n_thresholds={len(self.thresholds)})"


class DisjunctiveKriging:
    """Gaussian anamorphosis disjunctive kriging: ``Z = phi(Y) = sum_k coeffs_k He_k(Y)``.

    ``Y`` is the normal-score transform of the data; ``phi`` (monotone, PCHIP) is fit to the
    empirical (Y, Z) pairs; each Hermite coefficient is estimated by Gauss-Hermite quadrature
    of ``phi``, and each ``He_k(Y)`` (mean 0, unit variance for k >= 1) is simple-kriged with
    covariance ``rho(h)**k``, where ``rho`` is the fitted correlogram of ``Y``. ``He_1`` is the
    identity, so ``predict_proba`` reuses its simple-kriged mean/std of ``Y`` directly:
    ``P(Z > z0) = P(Y > phi^-1(z0))`` under the (Gaussian) simple-kriging distribution of Y.
    """

    def __init__(self, n_hermite=30, variogram=None):
        self.n_hermite = int(n_hermite)
        if self.n_hermite < 2:
            raise ValueError("n_hermite must be >= 2")
        self.variogram = variogram

    def fit(self, coords, values):
        from stochpylib.numerical_methods import GaussHermite
        from stochpylib.statistics._common import _norm_ppf

        X = _as_coords(coords)
        z = _as_values(values, len(X))
        self.X_, self.z_ = X, z
        n = len(z)
        ranks = _ranks(z)
        p = np.clip((ranks - 0.5) / n, 1e-6, 1.0 - 1e-6)
        y = _norm_ppf(p)
        self.y_ = y

        order = np.argsort(y)
        ys, zs = y[order], z[order]
        zs_u, first = np.unique(zs, return_index=True)
        self._phi = PchipInterpolator(ys, zs, extrapolate=True)
        self._phi_inv = PchipInterpolator(zs_u, ys[first], extrapolate=True)

        gh = GaussHermite(self.n_hermite, kind="probabilists")
        He_nodes = _hermite(gh.nodes_, self.n_hermite - 1)
        phi_vals = self._phi(gh.nodes_)
        self.coeffs_ = He_nodes @ (gh.weights_ * phi_vals)

        self.variogram_ = self.variogram if self.variogram is not None else _auto_variogram(X, y)
        H = _pairwise(X)
        rho_h = self.variogram_.covariance(H) / self.variogram_.sill
        self._He_data = _hermite(y, self.n_hermite - 1)
        self._Cinv_k = [np.linalg.inv(rho_h ** k + 1e-10 * np.eye(n))
                         for k in range(1, self.n_hermite)]
        return self

    def _krige_y(self, X0):
        H0 = _pairwise(self.X_, X0)
        rho0 = self.variogram_.covariance(H0) / self.variogram_.sill
        w = self._Cinv_k[0] @ rho0
        muY = (w * self.y_[:, None]).sum(axis=0)
        varY = 1.0 - np.sum(w * rho0, axis=0)
        return muY, np.sqrt(np.maximum(varY, 0.0))

    def predict(self, X, return_std=False):
        X0 = _as_coords(X)
        H0 = _pairwise(self.X_, X0)
        rho0 = self.variogram_.covariance(H0) / self.variogram_.sill
        mean = np.full(len(X0), self.coeffs_[0])
        var = np.zeros(len(X0))
        for i, k in enumerate(range(1, self.n_hermite)):
            c0k = rho0 ** k
            w = self._Cinv_k[i] @ c0k
            hk = (w * self._He_data[k][:, None]).sum(axis=0)
            mean += self.coeffs_[k] * hk
            if return_std:
                var += self.coeffs_[k] ** 2 * np.maximum(1.0 - np.sum(w * c0k, axis=0), 0.0)
        if not return_std:
            return mean
        return mean, np.sqrt(var)

    def predict_proba(self, X, threshold):
        from stochpylib.statistics._common import _norm_cdf

        X0 = _as_coords(X)
        muY, sigY = self._krige_y(X0)
        y0 = float(self._phi_inv(threshold))
        sigY = np.where(sigY > 0, sigY, 1e-12)
        return 1.0 - _norm_cdf((y0 - muY) / sigY)

    def __repr__(self):
        return f"DisjunctiveKriging(n_hermite={self.n_hermite})"

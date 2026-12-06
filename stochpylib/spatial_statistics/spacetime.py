"""Space-time geostatistics: spatio-temporal variogram models and kriging.

:class:`SpaceTimeVariogram` is a :class:`~stochpylib.spatial_statistics.Variogram` over ``(h, u)``
(spatial distance, time lag) in three standard families -- *separable*
``C = sigma^2 rho_s(h) rho_t(u)``, *product-sum* (De Iaco, Myers & Posa 2001)
``C = k C_s C_t + C_s + C_t`` and *metric* ``gamma(sqrt(h^2 + (kappa u)^2))`` -- fitted to the empirical
space-time variogram by weighted least squares. Its ``matrix(X, Y)`` hook takes coordinates whose last
column is time, so :class:`SpaceTimeKriging` is the ordinary kriging system of :class:`Kriging` with that
variogram (global, or local over the nearest neighbours in the model's space-time metric).
"""

import numpy as np
from stochpylib._lazy import optimize

from stochpylib.spatial_statistics._common import _as_coords, _as_values, _pairwise
from stochpylib.spatial_statistics.kriging import Kriging
from stochpylib.spatial_statistics.variogram import Semivariogram, Variogram

__all__ = ["SpaceTimeVariogram", "SpaceTimeKriging"]

_KINDS = ("separable", "product_sum", "metric")


def _split(X):
    X = _as_coords(X)
    if X.shape[1] < 2:
        raise ValueError("space-time coordinates need at least one spatial column plus time (last column)")
    return X[:, :-1], X[:, -1]


class SpaceTimeVariogram(Variogram):
    """Space-time semivariogram ``gamma(h, u)``.

    ``kind``: ``"separable"``, ``"product_sum"`` or ``"metric"``. ``spatial`` / ``temporal`` are bounded
    :class:`Variogram` components (``temporal=None`` means no temporal dependence); for ``"metric"`` the
    ``spatial`` model is the joint variogram of ``sqrt(h^2 + (anisotropy * u)^2)``. Separable models use
    ``sill`` (default ``spatial.sill``) as the total variance, product-sum models the sills of the
    components and ``k`` (``total = k c_s c_t + c_s + c_t``, ``gamma(h, 0) = (1 + k c_t) gamma_s(h)``).
    ``nugget`` adds a pure nugget at every non-zero ``(h, u)``. Call :meth:`fit` to estimate the
    parameters from data.
    """

    def __init__(self, kind="product_sum", spatial=None, temporal=None, sill=None, nugget=0.0, k=1.0,
                 anisotropy=1.0, spatial_model="exponential", temporal_model="exponential"):
        if kind not in _KINDS:
            raise ValueError(f"kind must be one of {_KINDS}")
        self.kind = kind
        self.spatial, self.temporal = spatial, temporal
        self._sill_in = sill
        self._extra_nugget = float(nugget)
        self.k = float(k)
        self.anisotropy = float(anisotropy)
        self.spatial_model, self.temporal_model = spatial_model, temporal_model

    def _require_components(self):
        if self.spatial is None:
            raise RuntimeError("fit() the variogram or pass a spatial component first")

    def _rho(self, v, h):
        h = np.asarray(h, dtype=float)
        return np.where(h == 0, 1.0, (v.sill - v(h)) / v.sill)

    def _cov(self, v, h):
        h = np.asarray(h, dtype=float)
        return v.sill - v(h)

    @property
    def nugget(self):
        self._require_components()
        return float(self.spatial.nugget) + self._extra_nugget if self.kind != "metric" else \
            float(self.spatial.nugget) + self._extra_nugget

    @property
    def sill(self):
        self._require_components()
        if self.kind == "separable":
            base = float(self._sill_in) if self._sill_in is not None else float(self.spatial.sill)
        elif self.kind == "product_sum":
            cs = float(self.spatial.sill)
            ct = 0.0 if self.temporal is None else float(self.temporal.sill)
            base = self.k * cs * ct + cs + ct
        else:
            base = float(self.spatial.sill)
        return base + self._extra_nugget

    @property
    def range(self):
        self._require_components()
        return float(self.spatial.range)

    @property
    def is_bounded(self):
        return True

    def gamma(self, h, u=0.0):
        """``gamma`` at spatial distance ``h`` and time lag ``u`` (broadcast)."""
        self._require_components()
        h = np.abs(np.asarray(h, dtype=float))
        u = np.abs(np.asarray(u, dtype=float))
        h, u = np.broadcast_arrays(h, u)
        if self.kind == "separable":
            sig2 = float(self._sill_in) if self._sill_in is not None else float(self.spatial.sill)
            rho_t = 1.0 if self.temporal is None else self._rho(self.temporal, u)
            out = sig2 * (1.0 - self._rho(self.spatial, h) * rho_t)
        elif self.kind == "product_sum":
            cs_total = float(self.spatial.sill)
            Cs = self._cov(self.spatial, h)
            if self.temporal is None:
                ct_total, Ct = 0.0, 0.0
            else:
                ct_total, Ct = float(self.temporal.sill), self._cov(self.temporal, u)
            total = self.k * cs_total * ct_total + cs_total + ct_total
            out = total - (self.k * Cs * Ct + Cs + Ct)
        else:
            out = self.spatial(np.sqrt(h ** 2 + (self.anisotropy * u) ** 2))
        out = out + self._extra_nugget
        return np.where((h == 0) & (u == 0), 0.0, np.maximum(out, 0.0))

    def _gamma(self, h):
        return self.gamma(h, 0.0)

    def __call__(self, h):
        return self.gamma(h, 0.0)

    def _kappa(self):
        """Time-to-space scaling of the effective distance used to choose local-kriging neighbours."""
        if self.kind == "metric":
            return self.anisotropy
        if self.temporal is None:
            return 0.0
        rt = float(self.temporal.range)
        return float(self.spatial.range) / rt if rt > 0 and np.isfinite(rt) else 0.0

    def matrix(self, X, Y=None):
        Xs, Xt = _split(X)
        Ys, Yt = (Xs, Xt) if Y is None else _split(Y)
        return self.gamma(_pairwise(Xs, Ys), np.abs(Xt[:, None] - Yt[None, :]))

    def distance(self, X, Y=None):
        Xs, Xt = _split(X)
        Ys, Yt = (Xs, Xt) if Y is None else _split(Y)
        u = np.abs(Xt[:, None] - Yt[None, :])
        return np.sqrt(_pairwise(Xs, Ys) ** 2 + (self._kappa() * u) ** 2)

    @staticmethod
    def empirical(coords, times, values, n_space=8, n_time=6):
        """Binned empirical space-time semivariogram on an ``(h, u)`` grid: ``(h_centres, u_centres,
        gamma, counts)`` with ``gamma[i, j]`` for the bin ``(h_i, u_j)`` (NaN where empty)."""
        X = _as_coords(coords)
        t = np.asarray(times, dtype=float).ravel()
        z = _as_values(values, len(X))
        n = len(X)
        iu = np.triu_indices(n, 1)
        h = _pairwise(X)[iu]
        u = np.abs(t[iu[0]] - t[iu[1]])
        dz2 = 0.5 * (z[iu[0]] - z[iu[1]]) ** 2
        h_edges = np.linspace(0.0, 0.5 * h.max(), n_space + 1)
        u_edges = np.linspace(0.0, 0.5 * max(u.max(), 1e-12), n_time + 1)
        hi = np.digitize(h, h_edges) - 1
        ui = np.digitize(u, u_edges) - 1
        g = np.full((n_space, n_time), np.nan)
        c = np.zeros((n_space, n_time), dtype=int)
        hc = np.zeros(n_space)
        uc = np.zeros(n_time)
        for i in range(n_space):
            hc[i] = 0.5 * (h_edges[i] + h_edges[i + 1])
        for j in range(n_time):
            uc[j] = 0.5 * (u_edges[j] + u_edges[j + 1])
        ok = (hi >= 0) & (hi < n_space) & (ui >= 0) & (ui < n_time)
        for i in range(n_space):
            for j in range(n_time):
                m = ok & (hi == i) & (ui == j)
                if m.any():
                    g[i, j] = float(dz2[m].mean())
                    c[i, j] = int(m.sum())
        return hc, uc, g, c

    def fit(self, coords, times, values, n_space=8, n_time=6):
        """Estimate every free parameter by weighted least squares against the empirical space-time
        variogram (weights = pair counts), starting from range heuristics; returns ``self``."""
        X = _as_coords(coords)
        t = np.asarray(times, dtype=float).ravel()
        z = _as_values(values, len(X))
        hc, uc, g, c = self.empirical(X, t, z, n_space, n_time)
        H, U = np.meshgrid(hc, uc, indexing="ij")
        ok = np.isfinite(g) & (c > 0)
        var = float(np.var(z))
        rs0, rt0 = 0.3 * float(hc.max() * 2), 0.3 * float(max(uc.max() * 2, 1e-12))

        def build(theta):
            th = np.exp(theta)
            sp = Semivariogram(model=self.spatial_model, nugget=0.0, sill=th[0], range=th[1])
            if self.kind == "metric":
                return SpaceTimeVariogram("metric", spatial=sp, anisotropy=th[2], nugget=th[3] if len(th) > 3 else 0.0)
            tm = Semivariogram(model=self.temporal_model, nugget=0.0, sill=th[2], range=th[3])
            kk = th[4] if self.kind == "product_sum" else 1.0
            return SpaceTimeVariogram(self.kind, spatial=sp, temporal=tm,
                                      sill=th[0] if self.kind == "separable" else None, k=kk,
                                      nugget=0.0)

        if self.kind == "metric":
            theta0 = np.log([var, rs0, rs0 / rt0, 1e-3 * var])
        elif self.kind == "separable":
            theta0 = np.log([var, rs0, var, rt0])
        else:
            theta0 = np.log([0.6 * var, rs0, 0.6 * var, rt0, 0.5 / var])

        def obj(theta):
            m = build(theta)
            pred = m.gamma(H[ok], U[ok])
            loss = float(np.sum(c[ok] * (g[ok] - pred) ** 2 / np.maximum(g[ok], 1e-12) ** 2))
            # the product-sum coupling k is weakly identified; keep the total sill commensurate with the data
            return loss + 1e3 * float(c[ok].sum()) * max(0.0, m.sill / (3.0 * var) - 1.0) ** 2

        best = None
        rng = np.random.default_rng(0)
        for start in [theta0] + [theta0 + rng.normal(scale=0.7, size=theta0.shape) for _ in range(3)]:
            res = optimize.minimize(obj, start, method="Nelder-Mead",
                                    options={"maxiter": 1500, "xatol": 1e-6, "fatol": 1e-10})
            if best is None or res.fun < best.fun:
                best = res
        fitted = build(best.x)
        self.spatial, self.temporal = fitted.spatial, fitted.temporal
        self.k, self.anisotropy = fitted.k, fitted.anisotropy
        self._sill_in, self._extra_nugget = fitted._sill_in, fitted._extra_nugget
        self.fit_loss_ = float(best.fun)
        return self

    def __repr__(self):
        return f"SpaceTimeVariogram(kind={self.kind!r}, fitted={self.spatial is not None})"


class SpaceTimeKriging(Kriging):
    """Ordinary kriging in space and time.

    ``fit(coords, values, times=None)``: either pass ``coords`` as ``(n, d)`` with a separate ``times``,
    or as ``(n, d + 1)`` with time in the last column. ``variogram=None`` fits a
    :class:`SpaceTimeVariogram` of the given ``kind`` to the data. ``n_neighbors`` / ``max_dist`` select a
    local system in the model's space-time metric (see :class:`Kriging`). ``predict(X, return_std,
    times=None)`` takes the same two layouts.
    """

    def __init__(self, variogram=None, n_neighbors=None, max_dist=None, kind="product_sum"):
        super().__init__(variogram=variogram, n_neighbors=n_neighbors, max_dist=max_dist)
        self.kind = kind

    @staticmethod
    def _stack(coords, times):
        X = _as_coords(coords)
        if times is None:
            return X
        t = np.asarray(times, dtype=float).ravel()
        if t.size != len(X):
            raise ValueError("times must have one entry per coordinate row")
        return np.column_stack([X, t])

    def fit(self, coords, values, times=None):
        X = self._stack(coords, times)
        z = _as_values(values, len(X))
        self.X_, self.z_ = X, z
        if self.variogram is not None:
            self.variogram_ = self.variogram
        else:
            self.variogram_ = SpaceTimeVariogram(self.kind).fit(X[:, :-1], X[:, -1], z)
        self._p = 1
        if not self._local():
            self._prepare_global()
        return self

    def predict(self, X, return_std=False, times=None):
        return super().predict(self._stack(X, times), return_std=return_std)

    def weights(self, x0, t0=None):
        x0 = np.atleast_2d(np.asarray(x0, dtype=float))
        return super().weights(self._stack(x0, None if t0 is None else np.atleast_1d(t0)))

    def __repr__(self):
        n = len(self.X_) if hasattr(self, "X_") else 0
        return f"SpaceTimeKriging(n={n}, kind={self.kind!r})"

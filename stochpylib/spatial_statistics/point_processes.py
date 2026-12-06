"""Spatial point processes and their second-order summary functions.

``RipleyK``/``PairCorrelation`` are plain functions (per the spec's ``()`` convention)
returning a ``SpatialFunction``. Windows are :class:`~stochpylib.spatial_statistics.ObservationWindow`
objects (boxes in any dimension, polygons with holes in 2-D) or plain ``((lo, hi), ...)`` boxes. Edge
corrections (translation through the window's set covariance, isotropic through the exact fraction of
each pair circle inside the window, and the border method) are shared between the two functions.
``SpatialPointProcess`` cluster subclasses fit by minimum contrast against an empirical ``RipleyK``
(Diggle's ``K**(1/4)`` criterion) or by Palm likelihood (Tanaka, Ogata & Stoyan 2008); the two Poisson
processes have closed-form MLEs.
"""

import numpy as np
from scipy import special
from stochpylib._lazy import integrate, optimize

from stochpylib.spatial_statistics._common import _ball_volume, _rng
from stochpylib.spatial_statistics._result import SpatialFunction
from stochpylib.spatial_statistics.variogram import SpatialCovariance, Variogram
from stochpylib.spatial_statistics.windows import ObservationWindow

__all__ = [
    "SpatialPointProcess", "PoissonPointProcess", "InhomogeneousPoisson", "ThomasProcess",
    "MaternCluster", "LogGaussianCox", "RipleyK", "PairCorrelation",
]


def _as_pts(X):
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    return arr


def _pw(A, B=None):
    B = A if B is None else B
    return np.sqrt(np.maximum(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1), 0.0))


def _sphere_area(d):
    """Surface area of the unit sphere in ``d`` dimensions."""
    return 2.0 * np.pi ** (d / 2.0) / special.gamma(d / 2.0)


def _edge_weights(X, D, win, correction):
    n = len(X)
    if correction == "none":
        return np.ones_like(D)
    if correction == "translation":
        diff = (X[:, None, :] - X[None, :, :]).reshape(n * n, -1)
        gam = win.set_covariance(diff).reshape(n, n)
        with np.errstate(divide="ignore"):
            return np.where(gam > 0, win.volume / np.where(gam > 0, gam, 1.0), 0.0)
    if correction == "ripley":
        centres = np.repeat(X, n, axis=0)
        radii = np.where(np.isfinite(D), D, 0.0).reshape(-1)
        frac = win.isotropic_fraction(centres, radii).reshape(n, n)
        return 1.0 / np.clip(frac, 1e-6, 1.0)
    raise ValueError("correction must be 'none', 'translation', 'ripley' or 'border'")


def _ripley_k_estimate(X, win, r, correction, lam):
    n = len(X)
    if n < 2:
        return np.zeros_like(r)
    D = _pw(X)
    np.fill_diagonal(D, np.inf)
    if correction == "border":
        margin = win.distance_to_boundary(X)
        out = []
        for ri in r:
            inside = margin >= ri
            if not inside.any():
                out.append(np.nan)
                continue
            counts = np.sum(D[inside] <= ri, axis=1)
            out.append(float(np.mean(counts)) / lam)
        return np.array(out)
    w = _edge_weights(X, D, win, correction)
    return np.array([np.sum(w[D <= ri]) for ri in r]) / (n * lam)


def _epanechnikov(x, b):
    u = np.asarray(x, dtype=float) / b
    return np.where(np.abs(u) < 1.0, 0.75 * (1.0 - u ** 2) / b, 0.0)


def _pcf_estimate(X, win, r, b, correction, lam):
    n = len(X)
    if n < 2:
        return np.zeros_like(r)
    D = _pw(X)
    np.fill_diagonal(D, np.inf)
    w = _edge_weights(X, D, win, "translation" if correction == "border" else correction)
    finite = np.isfinite(D)
    s_d = _sphere_area(win.dim)
    out = np.empty(len(r))
    for i, ri in enumerate(r):
        if ri <= 0:
            out[i] = np.nan
            continue
        k = np.where(finite, _epanechnikov(ri - D, b), 0.0)
        out[i] = np.sum(w * k) / (s_d * ri ** (win.dim - 1) * lam * n)
    return out


def _default_radii(win):
    rmax = 0.25 * float(np.min(win.bounds[:, 1] - win.bounds[:, 0]))
    return np.linspace(rmax / 20.0, rmax, 15)


def RipleyK(points, window, r=None, correction="ripley", n_simulations=0, random_state=None):
    """Ripley's K function, edge-corrected, with an optional Monte Carlo CSR envelope.

    ``window`` is an ``ObservationWindow`` or a ``((lo, hi), ...)`` box. ``correction``: ``"ripley"``
    (isotropic; exact circle / sphere fractions in 1-D, for 2-D boxes, and quadrature otherwise),
    ``"translation"``, ``"border"`` or ``"none"``."""
    X = _as_pts(points)
    win = ObservationWindow.coerce(window)
    d = win.dim
    n = len(X)
    r = _default_radii(win) if r is None else np.asarray(r, dtype=float)
    lam = n / win.volume
    estimate = _ripley_k_estimate(X, win, r, correction, lam)
    theoretical = _ball_volume(d, r)
    lower = upper = pvalue = None
    extras = {"dim": d, "n": n, "lambda_hat": lam}
    if n_simulations > 0:
        rng = _rng(random_state)
        sims = np.empty((int(n_simulations), len(r)))
        for s in range(int(n_simulations)):
            sims[s] = _ripley_k_estimate(win.sample_uniform(n, rng), win, r, correction, lam)
        lower, upper = np.nanmin(sims, axis=0), np.nanmax(sims, axis=0)
        dev = np.nanmax(np.abs(sims - theoretical[None, :]), axis=1)
        obs_dev = np.nanmax(np.abs(estimate - theoretical))
        pvalue = float((1 + np.sum(dev >= obs_dev)) / (1 + n_simulations))
    return SpatialFunction(r, estimate, theoretical, name="K", correction=correction,
                            lower=lower, upper=upper, pvalue=pvalue, extras=extras)


def PairCorrelation(points, window, r=None, bandwidth=None, correction="translation",
                     n_simulations=0, random_state=None):
    """Kernel-smoothed pair correlation function g(r), Epanechnikov kernel, normalised by the sphere
    area ``s_d r^(d-1)`` of the window's dimension."""
    X = _as_pts(points)
    win = ObservationWindow.coerce(window)
    d = win.dim
    n = len(X)
    lam = n / win.volume
    r = _default_radii(win) if r is None else np.asarray(r, dtype=float)
    if bandwidth is None:
        bandwidth = 0.15 / np.sqrt(max(lam, 1e-12))
    estimate = _pcf_estimate(X, win, r, bandwidth, correction, lam)
    theoretical = np.ones_like(r)
    lower = upper = pvalue = None
    extras = {"dim": d, "n": n, "lambda_hat": lam, "bandwidth": bandwidth}
    if n_simulations > 0:
        rng = _rng(random_state)
        sims = np.empty((int(n_simulations), len(r)))
        for s in range(int(n_simulations)):
            sims[s] = _pcf_estimate(win.sample_uniform(n, rng), win, r, bandwidth, correction, lam)
        lower, upper = np.nanmin(sims, axis=0), np.nanmax(sims, axis=0)
        dev = np.nanmax(np.abs(sims - 1.0), axis=1)
        obs_dev = np.nanmax(np.abs(estimate - 1.0))
        pvalue = float((1 + np.sum(dev >= obs_dev)) / (1 + n_simulations))
    return SpatialFunction(r, estimate, theoretical, name="pcf", correction=correction,
                            lower=lower, upper=upper, pvalue=pvalue, extras=extras)


def _masked_integral(fn, win, n_per_axis):
    """Integral of ``fn(points)`` over the window: Simpson on the bounding box for boxes, a masked
    midpoint grid for polygons."""
    W = win.bounds
    if win.kind == "box":
        axes = [np.linspace(lo, hi, n_per_axis) for lo, hi in W]
        mesh = np.meshgrid(*axes, indexing="ij")
        vals = np.asarray(fn(np.column_stack([m.ravel() for m in mesh])), dtype=float).reshape(mesh[0].shape)
        for axis in reversed(range(len(axes))):
            vals = integrate.simpson(vals, axes[axis], axis=axis)
        return float(vals)
    cell = (W[:, 1] - W[:, 0]) / n_per_axis
    axes = [W[i, 0] + (np.arange(n_per_axis) + 0.5) * cell[i] for i in range(win.dim)]
    mesh = np.meshgrid(*axes, indexing="ij")
    pts = np.column_stack([m.ravel() for m in mesh])
    inside = win.contains(pts)
    vals = np.zeros(len(pts))
    vals[inside] = np.asarray(fn(pts[inside]), dtype=float)
    return float(vals.sum() * np.prod(cell))


class SpatialPointProcess:
    """Base for point process models: ``sample``, ``intensity``, ``K``/``pcf``, ``fit``."""

    def __init__(self, window=((0.0, 1.0), (0.0, 1.0))):
        self.window = window

    def _win(self):
        return ObservationWindow.coerce(self.window)

    def _window_arr(self):
        win = self._win()
        return win.bounds, win.volume

    def sample(self, random_state=None):
        raise NotImplementedError

    def intensity(self, x):
        raise NotImplementedError

    def expected_count(self):
        W, vol = self._window_arr()
        pts = np.mean(W, axis=1)[None, :]
        return float(self.intensity(pts)[0]) * vol

    def K(self, r):
        raise NotImplementedError

    def pcf(self, r):
        raise NotImplementedError

    def fit(self, points, window=None, method="contrast"):
        if method not in ("contrast", "palm"):
            raise ValueError("method must be 'contrast' or 'palm'")
        if window is not None:
            self.window = window
        self.points_ = _as_pts(points)
        win = self._win()
        self.n_ = len(self.points_)
        self.intensity_hat_ = self.n_ / win.volume
        self.fit_method_ = method
        self._fit(self.points_, win.bounds, win.volume, method)
        return self

    def _fit(self, points, W, vol, method="contrast"):
        raise NotImplementedError

    def _minimum_contrast(self, points, W, x0, build, method="contrast"):
        """Fit the clustering-shape parameters (e.g. kappa, sigma) -- never mu/the child count, which
        only scales the first-order intensity; the caller derives ``mu_hat = (n / |W|) / kappa_hat``.

        ``method="contrast"`` is Diggle's ``K**(1/4)`` minimum contrast against an empirical RipleyK;
        ``method="palm"`` maximises the Palm log-likelihood
        ``sum_{i != j, r_ij <= R} log g(r_ij) - rho_hat sum_i int_{b(x_i, R) n W} g`` (Tanaka, Ogata &
        Stoyan 2008, with the compensator restricted to the window) at ``rho_hat = n / |W|`` and ``R`` a
        quarter of the smallest window extent."""
        win = self._win()
        rmax = 0.25 * float(np.min(W[:, 1] - W[:, 0]))
        if method == "palm":
            D = _pw(points)
            iu = D[np.triu_indices(len(points), k=1)]
            pair_r = np.concatenate([iu[iu <= rmax]] * 2)
            n, rho, d = len(points), len(points) / win.volume, win.dim
            # compensator: sum_i rho * int_{b(x_i, R) n W} g = rho * int_0^R g(r) s_d r^(d-1) sum_i f_i(r) dr,
            # f_i(r) the fraction of the circle around x_i inside the window (edge-aware Palm likelihood)
            grid = np.linspace(0.0, rmax, 41)
            frac_sum = np.array([win.isotropic_fraction(points, rr).sum() for rr in grid])
            quad_w = np.full(len(grid), grid[1] - grid[0])
            quad_w[[0, -1]] *= 0.5
            shell = rho * _sphere_area(d) * grid ** (d - 1) * frac_sum * quad_w

            def obj(theta):
                model = build(np.exp(theta))
                g = np.maximum(np.asarray(model.pcf(pair_r), dtype=float), 1e-300)
                g_grid = np.asarray(model.pcf(np.maximum(grid, 1e-12)), dtype=float)
                return -float(np.sum(np.log(g)) - np.sum(shell * g_grid))
        else:
            r = np.geomspace(rmax / 50.0, rmax, 10)
            emp = RipleyK(points, self.window, r=r, correction="translation")

            def obj(theta):
                model = build(np.exp(theta))
                pred = model.K(r)
                return float(np.sum((np.asarray(pred) ** 0.25 - emp.estimate ** 0.25) ** 2))

        log_x0 = np.log(np.maximum(np.asarray(x0, dtype=float), 1e-6))
        # deterministic multi-start: the objective has local optima, and each start stays in a
        # wide-but-finite band so a flat direction cannot run to a degenerate extreme
        rng = np.random.default_rng(0)
        starts = [log_x0] + [log_x0 + rng.normal(scale=1.5, size=log_x0.shape) for _ in range(3)]
        best = None
        for s in starts:
            bounds = [(v - 6.0, v + 6.0) for v in s]
            res = optimize.minimize(obj, s, method="Nelder-Mead", bounds=bounds,
                                     options={"maxiter": 600, "xatol": 1e-7, "fatol": 1e-10})
            if best is None or res.fun < best.fun:
                best = res
        return np.exp(best.x)

    def __repr__(self):
        return f"{type(self).__name__}(window={self.window!r})"


class PoissonPointProcess(SpatialPointProcess):
    """Homogeneous Poisson (complete spatial randomness): N ~ Poisson(lambda * |W|)."""

    def __init__(self, intensity=1.0, window=((0.0, 1.0), (0.0, 1.0))):
        super().__init__(window)
        self.lam = float(intensity)

    def intensity(self, x):
        return np.full(len(_as_pts(x)), self.lam)

    def expected_count(self):
        return self.lam * self._win().volume

    def K(self, r):
        return _ball_volume(self._win().dim, np.asarray(r, dtype=float))

    def pcf(self, r):
        return np.ones_like(np.asarray(r, dtype=float))

    def sample(self, random_state=None):
        rng = _rng(random_state)
        win = self._win()
        n = rng.poisson(self.lam * win.volume)
        return win.sample_uniform(n, rng)

    def _fit(self, points, W, vol, method="contrast"):
        n = len(points)
        self.lam = n / vol
        self.intensity_ = self.lam
        self.std_error_ = np.sqrt(n) / vol


class InhomogeneousPoisson(SpatialPointProcess):
    """Poisson process with a spatially varying intensity (independent scattering)."""

    def __init__(self, intensity, window=((0.0, 1.0), (0.0, 1.0)), lambda_max=None):
        super().__init__(window)
        self.intensity_fn = intensity
        self.lambda_max = lambda_max

    def intensity(self, x):
        return np.asarray(self.intensity_fn(_as_pts(x)), dtype=float)

    def _grid(self, W, n_per_axis=40):
        axes = [np.linspace(lo, hi, n_per_axis) for lo, hi in W]
        mesh = np.meshgrid(*axes, indexing="ij")
        return axes, mesh, np.column_stack([m.ravel() for m in mesh])

    def _lambda_max(self, win):
        if self.lambda_max is not None:
            return float(self.lambda_max)
        _, _, pts = self._grid(win.bounds, 30)
        return float(self.intensity(pts[win.contains(pts)] if win.kind == "polygon" else pts).max()) * 1.1

    def sample(self, random_state=None):
        rng = _rng(random_state)
        win = self._win()
        W = win.bounds
        lam_max = self._lambda_max(win)
        vol_box = float(np.prod(W[:, 1] - W[:, 0]))
        n = rng.poisson(lam_max * vol_box)
        cand = rng.uniform(W[:, 0], W[:, 1], size=(n, W.shape[0]))
        cand = cand[win.contains(cand)]
        keep = rng.uniform(size=len(cand)) < self.intensity(cand) / lam_max
        return cand[keep]

    def expected_count(self):
        return _masked_integral(self.intensity, self._win(), 80 if self._win().kind == "box" else 200)

    def K(self, r):
        raise NotImplementedError("K has no closed form for a general intensity function")

    def pcf(self, r):
        return np.ones_like(np.asarray(r, dtype=float))

    def _design(self, X, degree):
        cols = [np.ones(len(X))]
        for k in range(1, degree + 1):
            cols += [X[:, j] ** k for j in range(X.shape[1])]
        return np.column_stack(cols)

    def fit(self, points, window=None, degree=1):
        if window is not None:
            self.window = window
        self.points_ = _as_pts(points)
        win = self._win()
        vol = win.volume
        self.n_ = len(self.points_)
        self.degree = int(degree)
        F = self._design(self.points_, self.degree)
        n_grid = 40 if win.kind == "box" else 80

        def negloglik(beta):
            integral = _masked_integral(lambda P: np.exp(self._design(P, self.degree) @ beta), win, n_grid)
            return -((F @ beta).sum() - integral)

        beta0 = np.zeros(F.shape[1])
        beta0[0] = np.log(max(self.n_ / vol, 1e-6))
        res = optimize.minimize(negloglik, beta0, method="L-BFGS-B")
        self.beta_ = res.x
        self.intensity_fn = lambda X: np.exp(self._design(_as_pts(X), self.degree) @ self.beta_)
        return self


class ThomasProcess(SpatialPointProcess):
    """Thomas cluster process: Poisson(kappa) parents, Poisson(mu) Gaussian-offset children.

    ``K`` and ``pcf`` hold in any window dimension ``d``: the offset between two children of a parent is
    ``N(0, 2 sigma^2 I_d)``, so ``K(r) = omega_d r^d + P(d/2, r^2 / (4 sigma^2)) / kappa`` (``P`` the
    regularised incomplete gamma) and ``g(r) = 1 + exp(-r^2 / (4 sigma^2)) / (kappa (4 pi sigma^2)^(d/2))``.
    """

    def __init__(self, kappa=1.0, mu=5.0, sigma=0.1, window=((0.0, 1.0), (0.0, 1.0))):
        super().__init__(window)
        self.kappa, self.mu, self.sigma = float(kappa), float(mu), float(sigma)

    def intensity(self, x):
        return np.full(len(_as_pts(x)), self.kappa * self.mu)

    def expected_count(self):
        return self.kappa * self.mu * self._win().volume

    def K(self, r):
        r = np.asarray(r, dtype=float)
        d = self._win().dim
        return _ball_volume(d, r) + special.gammainc(d / 2.0, r ** 2 / (4.0 * self.sigma ** 2)) / self.kappa

    def pcf(self, r):
        r = np.asarray(r, dtype=float)
        d = self._win().dim
        return 1.0 + np.exp(-r ** 2 / (4.0 * self.sigma ** 2)) \
            / (self.kappa * (4.0 * np.pi * self.sigma ** 2) ** (d / 2.0))

    def sample(self, random_state=None):
        rng = _rng(random_state)
        win = self._win()
        W = win.bounds
        d = win.dim
        pad = 4.0 * self.sigma
        Wp = W.copy()
        Wp[:, 0] -= pad
        Wp[:, 1] += pad
        vol_p = float(np.prod(Wp[:, 1] - Wp[:, 0]))
        parents = rng.uniform(Wp[:, 0], Wp[:, 1], size=(rng.poisson(self.kappa * vol_p), d))
        chunks = []
        for p in parents:
            nc = rng.poisson(self.mu)
            if nc:
                chunks.append(p + rng.normal(scale=self.sigma, size=(nc, d)))
        pts = np.vstack(chunks) if chunks else np.empty((0, d))
        return pts[win.contains(pts)]

    def _fit(self, points, W, vol, method="contrast"):
        kappa, sigma = self._minimum_contrast(
            points, W, [self.kappa, self.sigma],
            lambda p: ThomasProcess(kappa=p[0], mu=1.0, sigma=p[1], window=self.window), method)
        kappa, sigma = float(kappa), float(sigma)
        self.kappa, self.sigma = kappa, sigma
        self.mu = (len(points) / vol) / kappa if kappa > 0 else self.mu


class MaternCluster(SpatialPointProcess):
    """Matern cluster process: Poisson(kappa) parents, Poisson(mu) children uniform in a disc."""

    def __init__(self, kappa=1.0, mu=5.0, radius=0.1, window=((0.0, 1.0), (0.0, 1.0))):
        super().__init__(window)
        self.kappa, self.mu, self.radius = float(kappa), float(mu), float(radius)

    def intensity(self, x):
        return np.full(len(_as_pts(x)), self.kappa * self.mu)

    def expected_count(self):
        return self.kappa * self.mu * self._win().volume

    def pcf(self, r):
        r = np.asarray(r, dtype=float)
        R = self.radius
        out = np.ones_like(r)
        mask = r < 2.0 * R
        rr = r[mask] / R
        h = (2.0 / np.pi) * (np.arccos(rr / 2.0) - (rr / 2.0) * np.sqrt(np.clip(1.0 - (rr / 2.0) ** 2, 0.0, None)))
        out[mask] = 1.0 + h / (np.pi * R ** 2 * self.kappa)
        return out

    def K(self, r):
        r = np.atleast_1d(np.asarray(r, dtype=float))
        out = np.empty_like(r)
        for i, ri in enumerate(r):
            if ri <= 0:
                out[i] = 0.0
                continue
            rr = np.linspace(1e-9, ri, 60)
            out[i] = 2.0 * np.pi * integrate.simpson(rr * self.pcf(rr), rr)
        return out if out.size > 1 else float(out[0])

    def sample(self, random_state=None):
        rng = _rng(random_state)
        win = self._win()
        W = win.bounds
        if W.shape[0] != 2:
            raise ValueError("MaternCluster.sample supports 2-D windows only")
        pad = self.radius
        Wp = W.copy()
        Wp[:, 0] -= pad
        Wp[:, 1] += pad
        vol_p = float(np.prod(Wp[:, 1] - Wp[:, 0]))
        parents = rng.uniform(Wp[:, 0], Wp[:, 1], size=(rng.poisson(self.kappa * vol_p), 2))
        chunks = []
        for p in parents:
            nc = rng.poisson(self.mu)
            if nc:
                ang = rng.uniform(0.0, 2.0 * np.pi, size=nc)
                rad = self.radius * np.sqrt(rng.uniform(0.0, 1.0, size=nc))
                chunks.append(p + np.column_stack([rad * np.cos(ang), rad * np.sin(ang)]))
        pts = np.vstack(chunks) if chunks else np.empty((0, 2))
        return pts[win.contains(pts)]

    def _fit(self, points, W, vol, method="contrast"):
        kappa, radius = self._minimum_contrast(
            points, W, [self.kappa, self.radius],
            lambda p: MaternCluster(kappa=p[0], mu=1.0, radius=p[1], window=self.window), method)
        kappa, radius = float(kappa), float(radius)
        self.kappa, self.radius = kappa, radius
        self.mu = (len(points) / vol) / kappa if kappa > 0 else self.mu


class LogGaussianCox(SpatialPointProcess):
    """Log-Gaussian Cox process: intensity = exp(GRF), sampled on a grid."""

    def __init__(self, mean=0.0, covariance=None, window=((0.0, 1.0), (0.0, 1.0)),
                 grid_shape=(64, 64)):
        super().__init__(window)
        self.mean = float(mean)
        self.covariance = covariance
        self.grid_shape = tuple(int(s) for s in grid_shape)

    def _sill(self):
        cov = self.covariance
        if isinstance(cov, SpatialCovariance):
            return cov.variogram.sill
        if isinstance(cov, Variogram):
            return cov.sill
        return float(np.atleast_1d(cov(np.array([0.0])))[0])

    def _cov_call(self, h):
        cov = self.covariance
        if isinstance(cov, Variogram):
            cov = SpatialCovariance(cov)
        return cov(h)

    def intensity(self, x):
        return np.full(len(_as_pts(x)), np.exp(self.mean + 0.5 * self._sill()))

    def expected_count(self):
        win = self._win()
        return float(self.intensity(np.zeros((1, win.dim)))[0]) * win.volume

    def pcf(self, r):
        return np.exp(self._cov_call(np.asarray(r, dtype=float)))

    def K(self, r):
        r = np.atleast_1d(np.asarray(r, dtype=float))
        d = self._win().dim
        s_d = _sphere_area(d)
        out = np.empty_like(r)
        for i, ri in enumerate(r):
            if ri <= 0:
                out[i] = 0.0
                continue
            rr = np.linspace(1e-9, ri, 60)
            out[i] = s_d * integrate.simpson(rr ** (d - 1) * self.pcf(rr), rr)
        return out if out.size > 1 else float(out[0])

    def sample(self, random_state=None):
        from stochpylib.spatial_statistics.random_fields import GaussianRandomField

        rng = _rng(random_state)
        win = self._win()
        W = win.bounds
        d = W.shape[0]
        spacing = (W[:, 1] - W[:, 0]) / (np.array(self.grid_shape) - 1)
        grf = GaussianRandomField(covariance=self.covariance, mean=self.mean)
        field = grf.sample_grid(self.grid_shape, spacing=spacing, random_state=rng)
        lam = np.exp(field)
        cell_vol = float(np.prod(spacing))
        counts = rng.poisson(lam * cell_vol)
        chunks = []
        for idx in np.argwhere(counts > 0):
            c = int(counts[tuple(idx)])
            lo = W[:, 0] + idx * spacing
            chunks.append(rng.uniform(lo, lo + spacing, size=(c, d)))
        pts = np.vstack(chunks) if chunks else np.empty((0, d))
        return pts[win.contains(pts)] if len(pts) else pts

    def _model(self, theta):
        from stochpylib.spatial_statistics.variogram import Semivariogram

        variance, length_scale = np.asarray(theta, dtype=float)
        cov = SpatialCovariance(Semivariogram(model="exponential", nugget=0.0, sill=variance,
                                                range=3.0 * length_scale))
        return LogGaussianCox(mean=0.0, covariance=cov, window=self.window)

    def _fit(self, points, W, vol, method="contrast"):
        n = len(points)
        rmax = 0.25 * float(np.min(W[:, 1] - W[:, 0]))
        if method == "palm":
            variance, length_scale = self._minimum_contrast(points, W, [1.0, max(rmax / 3.0, 1e-3)],
                                                            self._model, "palm")
        else:
            r = np.linspace(rmax / 20.0, rmax, 12)
            emp = RipleyK(points, self.window, r=r, correction="translation")

            def obj(theta):
                model = self._model(np.exp(theta))
                return float(np.sum((np.asarray(model.K(r)) ** 0.5 - emp.estimate ** 0.5) ** 2))

            res = optimize.minimize(obj, np.log([1.0, max(rmax / 3.0, 1e-3)]), method="Nelder-Mead")
            variance, length_scale = np.exp(res.x)
        self.covariance = self._model([variance, length_scale]).covariance
        self.mean = float(np.log(max(n / vol, 1e-9)) - variance / 2.0)

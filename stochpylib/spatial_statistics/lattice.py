"""SAR and CAR lattice models (documented extras -- not spec names, closing the vault's
"no CAR/SAR" gap noted in ``ARCHITECTURE.md`` / ``Ratings.md``).

Both maximize a concentrated Gaussian log-likelihood over the spatial autoregressive
parameter ``rho`` by 1-D bounded search, with the mean/scale parameters solved in closed
form at each ``rho`` -- SAR by an OLS regression of the lag-transformed response, CAR by a
GLS regression weighted by the CAR precision structure. Standard errors come from the
numerical Hessian of the full (non-concentrated) log-likelihood, matching the library's
existing ``_numeric_hessian`` convention (``statistics._common``).
"""

import numpy as np
from stochpylib._lazy import optimize

from stochpylib import _autodiff
from stochpylib.statistics._common import _numeric_hessian
from stochpylib._rng import as_generator as _rng

__all__ = ["SARModel", "CARModel"]


def _W_matrix(weights):
    return weights.W if hasattr(weights, "W") else np.asarray(weights, dtype=float)


def _design_matrix(X, n):
    if X is None:
        return np.ones((n, 1))
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if len(X) != n:
        raise ValueError("X must have one row per observation")
    return np.column_stack([np.ones(n), X])


def _rho_bounds(eig):
    """Interval around 0 where ``I - rho W`` keeps a positive determinant: set by the *real* eigenvalues
    (complex ones never make the determinant vanish for real rho)."""
    eig = np.asarray(eig)
    if np.iscomplexobj(eig):
        eig = eig[np.abs(eig.imag) < 1e-10 * np.maximum(1.0, np.abs(eig))].real
    lam_min, lam_max = float(eig.min()), float(eig.max())
    rho_lo = 1.0 / lam_min + 1e-6 if lam_min < 0 else -0.999
    rho_hi = 1.0 / lam_max - 1e-6 if lam_max > 0 else 0.999
    return rho_lo, rho_hi


class SARModel:
    """Simultaneous autoregressive (spatial lag) model: ``y = rho*W*y + X*beta + eps``."""

    def __init__(self, weights):
        self.weights = weights

    def fit(self, y, X=None):
        y = np.asarray(y, dtype=float).ravel()
        n = len(y)
        W = _W_matrix(self.weights)
        Xd = _design_matrix(X, n)
        eig = np.linalg.eigvals(W)
        rho_lo, rho_hi = _rho_bounds(eig)

        def logdet(rho):
            # log|det(I - rho W)| = sum_i log|1 - rho lambda_i| over the (possibly complex) eigenvalues
            return float(np.sum(np.log(np.abs(1.0 - rho * eig))))

        def fit_at(rho):
            Ay = y - rho * (W @ y)
            beta, *_ = np.linalg.lstsq(Xd, Ay, rcond=None)
            resid = Ay - Xd @ beta
            return beta, float(resid @ resid) / n

        def neg_conc_loglik(rho):
            _, sigma2 = fit_at(rho)
            if sigma2 <= 0:
                return np.inf
            ll = -0.5 * n * (np.log(2.0 * np.pi) + 1.0) - 0.5 * n * np.log(sigma2) + logdet(rho)
            return -ll

        res = optimize.minimize_scalar(neg_conc_loglik, bounds=(rho_lo, rho_hi), method="bounded")
        rho = float(res.x)
        beta, sigma2 = fit_at(rho)
        self.rho_, self.beta_, self.sigma2_ = rho, beta, sigma2
        self.loglik_ = -neg_conc_loglik(rho)
        self.aic_ = -2.0 * self.loglik_ + 2.0 * (len(beta) + 2)
        self.X_, self._W = Xd, W

        def negloglik_full(theta):
            rho_, beta_, log_s2 = theta[0], theta[1:-1], theta[-1]
            s2 = np.exp(log_s2)
            resid_ = (y - rho_ * (W @ y)) - Xd @ beta_
            return -(-0.5 * n * np.log(2.0 * np.pi * s2) + logdet(rho_)
                      - 0.5 * (resid_ @ resid_) / s2)

        theta0 = np.concatenate([[rho], beta, [np.log(sigma2)]])
        try:
            H = _autodiff.try_hessian(negloglik_full, theta0)
            if H is None:
                H = _numeric_hessian(negloglik_full, theta0)
            se = np.sqrt(np.maximum(np.diag(np.linalg.inv(H)), 0.0))
        except np.linalg.LinAlgError:
            se = np.full(len(theta0), np.nan)
        self.std_errors_ = se[:-1]
        return self

    def predict(self):
        n = len(self.X_)
        A = np.eye(n) - self.rho_ * self._W
        return np.linalg.solve(A, self.X_ @ self.beta_)

    def __repr__(self):
        return f"SARModel(rho_={getattr(self, 'rho_', None)!r})"


class CARModel:
    """Gaussian conditional autoregressive model: precision ``(I - rho*W) / sigma2`` for a symmetric ``W``,
    or ``(D - rho*A) / sigma2`` for a symmetric adjacency ``A`` with ``D = diag(A 1)`` -- the proper CAR
    whose row-standardised weights ``D^-1 A`` are *not* symmetric (``adjacency=A``). An asymmetric ``weights``
    matrix on its own is not a valid CAR and is rejected.
    """

    def __init__(self, weights=None, adjacency=None):
        if weights is None and adjacency is None:
            raise ValueError("give weights or adjacency")
        self.weights = weights
        self.adjacency = adjacency

    def fit(self, y, X=None):
        y = np.asarray(y, dtype=float).ravel()
        n = len(y)
        if self.adjacency is not None:
            A = _W_matrix(self.adjacency)
            if not np.allclose(A, A.T):
                raise ValueError("CARModel adjacency must be symmetric")
            d = A.sum(axis=1)
            if np.any(d <= 0):
                raise ValueError("every unit needs at least one neighbour")
            Dh = 1.0 / np.sqrt(d)
            W = A
            eig = np.linalg.eigvalsh(Dh[:, None] * A * Dh[None, :])
            log_d = float(np.sum(np.log(d)))
            D = np.diag(d)
        else:
            W = _W_matrix(self.weights)
            if not np.allclose(W, W.T):
                raise ValueError("CARModel requires a symmetric weights matrix (for a row-standardised "
                                 "weights matrix pass the symmetric adjacency= instead)")
            eig = np.linalg.eigvalsh(W)
            log_d = 0.0
            D = np.eye(n)
        Xd = _design_matrix(X, n)
        rho_lo, rho_hi = _rho_bounds(eig)

        def logdet(rho):
            return log_d + float(np.sum(np.log(1.0 - rho * eig)))

        def fit_at(rho):
            Q = D - rho * W
            XtQ = Xd.T @ Q
            beta = np.linalg.solve(XtQ @ Xd, XtQ @ y)
            resid = y - Xd @ beta
            return beta, float(resid @ (Q @ resid)) / n

        def neg_conc_loglik(rho):
            _, sigma2 = fit_at(rho)
            if sigma2 <= 0:
                return np.inf
            ll = -0.5 * n * np.log(2.0 * np.pi) - 0.5 * n * np.log(sigma2) + 0.5 * logdet(rho) - 0.5 * n
            return -ll

        res = optimize.minimize_scalar(neg_conc_loglik, bounds=(rho_lo, rho_hi), method="bounded")
        rho = float(res.x)
        beta, sigma2 = fit_at(rho)
        self.rho_, self.beta_, self.sigma2_ = rho, beta, sigma2
        self.loglik_ = -neg_conc_loglik(rho)
        self.aic_ = -2.0 * self.loglik_ + 2.0 * (len(beta) + 2)
        self.X_, self._W, self._D, self._eig = Xd, W, D, eig

        def negloglik_full(theta):
            rho_, beta_, log_s2 = theta[0], theta[1:-1], theta[-1]
            s2 = np.exp(log_s2)
            Q = D - rho_ * W
            resid_ = y - Xd @ beta_
            return -(-0.5 * n * np.log(2.0 * np.pi * s2) + 0.5 * logdet(rho_)
                      - 0.5 * (resid_ @ (Q @ resid_)) / s2)

        theta0 = np.concatenate([[rho], beta, [np.log(sigma2)]])
        try:
            H = _autodiff.try_hessian(negloglik_full, theta0)
            if H is None:
                H = _numeric_hessian(negloglik_full, theta0)
            se = np.sqrt(np.maximum(np.diag(np.linalg.inv(H)), 0.0))
        except np.linalg.LinAlgError:
            se = np.full(len(theta0), np.nan)
        self.std_errors_ = se[:-1]
        return self

    def sample(self, random_state=None):
        from stochpylib.gaussian_processes._utils import cholesky_with_jitter

        D = getattr(self, "_D", None)
        Q = ((np.eye(len(self.X_)) if D is None else D) - self.rho_ * self._W) / self.sigma2_
        L, _ = cholesky_with_jitter(np.linalg.inv(Q))
        rng = _rng(random_state)
        return self.X_ @ self.beta_ + L @ rng.standard_normal(len(self.X_))

    def predict(self):
        return self.X_ @ self.beta_

    def __repr__(self):
        return f"CARModel(rho_={getattr(self, 'rho_', None)!r})"

"""Approximate inference engines for GP classification.

Classification engines (binary targets {0,1}, latent f ~ N(0, K)):
- ``LaplacePropagation`` — Rasmussen-Williams Algorithm 3.1 (Newton on the mode),
  supporting logit and probit links; includes the standard predictive correction
  kappa = 1/sqrt(1 + pi*sigma^2/8) for the logit link.
- ``ExpectationPropagation`` — Rasmussen-Williams Algorithms 3.5/3.6 for the probit
  likelihood: sequential site updates with closed-form tilted moments, rank-1 posterior
  updates and the EP log marginal likelihood.
- ``VariationalInference`` — Jaakkola-Jordan bound for the LOGIT link: closed-form
  coordinate ascent between xi and the Gaussian posterior, with its ELBO as the log
  marginal likelihood (documented: logit only).

The sparse-regression engines (``FITC``/``VFE``/``SparseVFE``) live in
:mod:`stochpylib.gaussian_processes.sparse` — the duplicate copy that used to sit in
this module had a broken predict path and was removed (Probleme [21]).
"""

import numpy as np
from scipy import special

from stochpylib.gaussian_processes._utils import _as_2d

__all__ = [
    "LaplacePropagation", "ExpectationPropagation", "VariationalInference",
]

_LOG_SQRT_2PI = 0.5 * np.log(2.0 * np.pi)
_JITTER = 1e-10


def _sigmoid(z):
    return special.expit(z)


def _norm_cdf(x):
    return special.ndtr(x)


class LaplacePropagation:
    """Laplace approximation for binary classification (RW Algorithm 3.1).

    Newton iteration on ``log p(y|f) - 0.5 f' K^-1 f``; predictive probabilities use
    the standard probit moment-matching correction for the logit link.
    """

    def __init__(self, kernel, link="logit", max_iter=50, tol=1e-8):
        self.kernel = kernel
        self.link = str(link)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def _lik_terms(self, y01, f):
        if self.link == "logit":
            p = np.clip(_sigmoid(f), 1e-12, 1 - 1e-12)
        else:
            p = np.clip(_norm_cdf(f), 1e-12, 1 - 1e-12)
        ll = float(np.sum(y01 * np.log(p) + (1 - y01) * np.log(1 - p)))
        d_ll = y01 - p
        w = np.clip(p * (1 - p), 1e-10, None)
        return ll, d_ll, w

    def fit(self, X, y):
        X = _as_2d(X)
        y = np.asarray(y, dtype=float).ravel()
        if set(np.unique(y)) - {0.0, 1.0}:
            raise ValueError("classification targets must be 0/1")
        n = len(y)
        K = self.kernel(X) + 1e-10 * np.eye(n)
        f = np.zeros(n)
        ll_old = -np.inf
        for _ in range(self.max_iter):
            ll, d_ll, W = self._lik_terms(y, f)
            if abs(ll - ll_old) < self.tol:
                break
            ll_old = ll
            sw = np.sqrt(W)
            L = np.linalg.cholesky(np.eye(n) + sw[:, None] * K * sw[None, :])
            b = W * f + d_ll
            v = np.linalg.solve(L.T, np.linalg.solve(L, sw * (K @ b)))
            f_new = K @ (b - sw * v)
            if np.max(np.abs(f_new - f)) < self.tol * (1 + np.abs(f).max()):
                f = f_new
                break
            f = f_new

        ll, d_ll, W = self._lik_terms(y, f)
        sw = np.sqrt(W)
        M = np.eye(n) + sw[:, None] * K * sw[None, :]
        L_w = np.linalg.cholesky(M)

        self.f_mode_, self.W_, self.sw_ = f, W, sw
        self.X_train, self.y_train = X, y
        self.K_, self.L_w_ = K, L_w
        lml = ll - 0.5 * float(f @ np.linalg.solve(K, f)) \
            - float(np.log(np.diag(L_w)).sum())
        self.log_marginal_likelihood_ = float(lml)
        return self

    def predict(self, X_test, return_std=False):
        """Class probabilities (and latent std when ``return_std``)."""
        X_test = _as_2d(X_test)
        Ksx = self.kernel(X_test, self.X_train)
        _, d_ll_at_mode, _ = self._lik_terms(self.y_train, self.f_mode_)
        mean = Ksx @ d_ll_at_mode
        v = np.linalg.solve(self.L_w_, self.sw_[:, None] * Ksx.T)
        var = np.clip(self.kernel.diag(X_test) - np.sum(v**2, axis=0), 1e-12, None)
        std = np.sqrt(var)
        if self.link == "logit":
            kappa = 1.0 / np.sqrt(1.0 + np.pi * var / 8.0)
            probs = _sigmoid(kappa * mean)
        else:
            probs = _norm_cdf(mean / np.sqrt(1.0 + var))
        if return_std:
            return probs, std
        return probs

    def log_marginal_likelihood(self):
        if not hasattr(self, "log_marginal_likelihood_"):
            raise RuntimeError("fit() must be called first")
        return self.log_marginal_likelihood_


class ExpectationPropagation:
    """Expectation propagation for probit-binary GP classification (RW Algorithms 3.5/3.6).

    Sites are updated one at a time from their cavity distributions with the closed-form
    probit tilted moments, the posterior covariance is updated by a rank-one formula after each
    site and refactored by Cholesky after each sweep. ``damping=1`` is the undamped algorithm;
    ``0 < damping < 1`` damps the natural-parameter update. ``predict_proba`` integrates the
    latent Gaussian through the probit, ``log_marginal_likelihood()`` is the EP evidence
    (RW 3.65).
    """

    def __init__(self, kernel, damping=1.0, max_iter=100, tol=1e-6):
        if not 0.0 < damping <= 1.0:
            raise ValueError("damping must lie in (0, 1]")
        self.kernel = kernel
        self.damping = float(damping)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def fit(self, X, y):
        X = _as_2d(X)
        y = np.asarray(y, dtype=float).ravel()
        if set(np.unique(y)) - {0.0, 1.0}:
            raise ValueError("classification targets must be 0/1")
        ys = 2.0 * y - 1.0
        n = len(y)
        K = self.kernel(X) + _JITTER * np.eye(n)
        tau = np.zeros(n)
        nu = np.zeros(n)
        Sigma = K.copy()
        mu = np.zeros(n)
        converged = False
        sweep = 0
        for sweep in range(1, self.max_iter + 1):
            tau_old, nu_old = tau.copy(), nu.copy()
            for i in range(n):
                s_ii = Sigma[i, i]
                tau_c = 1.0 / s_ii - tau[i]
                if tau_c <= 1e-12:
                    continue
                nu_c = mu[i] / s_ii - nu[i]
                v_c = 1.0 / tau_c
                m_c = nu_c * v_c
                root = np.sqrt(1.0 + v_c)
                z = ys[i] * m_c / root
                r = np.exp(-0.5 * z * z - _LOG_SQRT_2PI - special.log_ndtr(z))
                m_hat = m_c + ys[i] * v_c * r / root
                v_hat = max(v_c - v_c * v_c * r * (z + r) / (1.0 + v_c), 1e-12)
                d_tau = self.damping * (1.0 / v_hat - tau_c - tau[i])
                tau_new = max(tau[i] + d_tau, 0.0)
                d_tau = tau_new - tau[i]
                nu[i] += self.damping * (m_hat / v_hat - nu_c - nu[i])
                if d_tau != 0.0:
                    tau[i] = tau_new
                    s_i = Sigma[:, i].copy()
                    Sigma -= np.outer(s_i, s_i) / (1.0 / d_tau + s_i[i])
                mu = Sigma @ nu
            sw = np.sqrt(tau)
            L = np.linalg.cholesky(np.eye(n) + sw[:, None] * K * sw[None, :])
            V = np.linalg.solve(L, sw[:, None] * K)
            Sigma = K - V.T @ V
            mu = Sigma @ nu
            if max(np.max(np.abs(tau - tau_old)), np.max(np.abs(nu - nu_old))) < self.tol:
                converged = True
                break

        sw = np.sqrt(tau)
        L = np.linalg.cholesky(np.eye(n) + sw[:, None] * K * sw[None, :])
        sig_d = np.diag(Sigma)
        tau_n = 1.0 / sig_d - tau
        nu_n = mu / sig_d - nu
        ok = tau_n > 1e-12
        tau_n_safe = np.where(ok, tau_n, 1.0)
        m_c = nu_n / tau_n_safe
        z = ys * m_c / np.sqrt(1.0 + 1.0 / tau_n_safe)
        lz = np.where(ok, special.log_ndtr(z), 0.0)
        denom = tau + tau_n_safe
        lml = (-np.sum(np.log(np.diag(L))) + np.sum(lz) + 0.5 * float(nu @ Sigma @ nu)
               + 0.5 * float(nu_n @ ((tau / tau_n_safe * nu_n - 2.0 * nu) / denom))
               - 0.5 * float(np.sum(nu ** 2 / denom))
               + 0.5 * float(np.sum(np.log1p(tau / tau_n_safe))))
        self.tau_, self.nu_, self.sw_, self.L_, self.K_ = tau, nu, sw, L, K
        self.f_post_mean_, self.f_post_cov_ = mu, Sigma
        self.X_train, self.y_train = X, y
        self.n_iter_, self.converged_ = sweep, converged
        self.log_marginal_likelihood_ = float(lml)
        return self

    def _latent(self, X_test):
        X_test = _as_2d(X_test)
        Ks = self.kernel(X_test, self.X_train)
        sw = self.sw_
        z = sw * np.linalg.solve(self.L_.T, np.linalg.solve(self.L_, sw * (self.K_ @ self.nu_)))
        mean = Ks @ (self.nu_ - z)
        v = np.linalg.solve(self.L_, sw[:, None] * Ks.T)
        var = np.clip(self.kernel.diag(X_test) - np.sum(v ** 2, axis=0), 1e-12, None)
        return mean, var

    def predict_proba(self, X_test):
        """Posterior P(y*=1 | x*) = Phi(m* / sqrt(1 + v*)) (RW Algorithm 3.6)."""
        mean, var = self._latent(X_test)
        return _norm_cdf(mean / np.sqrt(1.0 + var))

    def predict(self, X_test, return_std=False):
        """Class probabilities (and latent std when ``return_std``)."""
        mean, var = self._latent(X_test)
        probs = _norm_cdf(mean / np.sqrt(1.0 + var))
        return (probs, np.sqrt(var)) if return_std else probs

    def log_marginal_likelihood(self):
        if not hasattr(self, "log_marginal_likelihood_"):
            raise RuntimeError("fit() must be called first")
        return self.log_marginal_likelihood_


class VariationalInference:
    """Jaakkola-Jordan bound for LOGIT-link binary GP classification (documented).

    Coordinate ascent: given xi, the Gaussian posterior is ``C = (K^-1 + diag(lam))^-1``,
    ``mu = C y/2`` with ``lam = tanh(xi/2)/(2 xi)``, then ``xi_i = sqrt(mu_i^2 + C_ii)``.
    ``log_marginal_likelihood_`` is the bound at the final xi (a lower bound on the evidence)
    and ``elbo_history_`` its value per iteration.
    """

    def __init__(self, kernel, max_iter=100, tol=1e-6):
        self.kernel = kernel
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def _posterior(self, K, b, xi):
        n = len(b)
        lam = 0.5 * np.tanh(xi / 2.0) / xi
        sw = np.sqrt(lam)
        L = np.linalg.cholesky(np.eye(n) + sw[:, None] * K * sw[None, :])
        V = np.linalg.solve(L, sw[:, None] * K)
        C = K - V.T @ V
        mu = C @ b
        logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
        elbo = (float(np.sum(np.log(special.expit(xi)) - xi / 2.0 + lam / 2.0 * xi ** 2))
                - 0.5 * logdet + 0.5 * float(b @ mu))
        return lam, sw, L, C, mu, elbo

    def fit(self, X, y):
        X = _as_2d(X)
        y = np.asarray(y, dtype=float).ravel()
        if set(np.unique(y)) - {0.0, 1.0}:
            raise ValueError("classification targets must be 0/1")
        b = (2.0 * y - 1.0) / 2.0
        n = len(y)
        K = self.kernel(X) + _JITTER * np.eye(n)
        xi = np.ones(n)
        history = []
        converged = False
        it = 0
        for it in range(1, self.max_iter + 1):
            lam, sw, L, C, mu, elbo = self._posterior(K, b, xi)
            history.append(elbo)
            new_xi = np.sqrt(np.maximum(mu ** 2 + np.diag(C), 1e-12))
            if np.max(np.abs(new_xi - xi)) < self.tol:
                converged = True
                xi = new_xi
                break
            xi = new_xi
        lam, sw, L, C, mu, elbo = self._posterior(K, b, xi)
        history.append(elbo)
        self.xi_, self.lam_, self.sw_, self.L_, self.K_ = xi, lam, sw, L, K
        self.f_post_mean_, self.f_post_cov_ = mu, C
        self._alpha = b - lam * mu
        self.elbo_history_ = np.array(history)
        self.log_marginal_likelihood_ = float(elbo)
        self.converged_, self.n_iter_ = converged, it
        self.X_train, self.y_train = X, y
        return self

    def _latent(self, X_test):
        X_test = _as_2d(X_test)
        Ks = self.kernel(X_test, self.X_train)
        mean = Ks @ self._alpha
        v = np.linalg.solve(self.L_, self.sw_[:, None] * Ks.T)
        var = np.clip(self.kernel.diag(X_test) - np.sum(v ** 2, axis=0), 1e-12, None)
        return mean, var

    def predict_proba(self, X_test):
        """Posterior P(y*=1 | x*) with the MacKay predictive correction for the logistic."""
        mean, var = self._latent(X_test)
        return _sigmoid(mean / np.sqrt(1.0 + np.pi * var / 8.0))

    def predict(self, X_test, return_std=False):
        mean, var = self._latent(X_test)
        probs = _sigmoid(mean / np.sqrt(1.0 + np.pi * var / 8.0))
        return (probs, np.sqrt(var)) if return_std else probs

    def log_marginal_likelihood(self):
        if not hasattr(self, "log_marginal_likelihood_"):
            raise RuntimeError("fit() must be called first")
        return self.log_marginal_likelihood_

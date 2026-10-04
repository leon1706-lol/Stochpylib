"""Sparse GP regression engines: FITC and VFE/SGPR (Titsias 2009).

Both engines share one fit/predict surface and are implemented in the **whitened
parameterization**: with ``u ~ N(0, Kuu)`` the inducing values are transformed to
``u~ = Luu^-1 u`` so every subsequent object is well-conditioned by construction
(``A = I + V Lam^-1 V^T`` has eigenvalues >= 1). All linear algebra runs through
jittered Cholesky solves — no raw inverses of near-singular kernel matrices.

``inducing_points="auto"`` picks the inducing set by greedy pivoted Cholesky on the training
inputs (Fine & Scheinberg 2001) until the residual trace ``tr(Kff - Qff) / tr(Kff)`` drops
below ``trace_tol``; a user-supplied set whose residual stays above 5% emits a
``RuntimeWarning`` (``trace_residual_`` is always reported).
"""

import warnings

import numpy as np

from stochpylib.gaussian_processes._utils import _as_2d, cholesky_with_jitter

__all__ = ["FITC", "VFE", "SparseVFE", "InducingPointGP", "SparseGaussianProcess"]

_LOG_2PI = np.log(2.0 * np.pi)


def _pivoted_cholesky_select(kernel, X, max_inducing, trace_tol):
    """Indices of a greedy pivoted-Cholesky subset of the rows of ``X``."""
    n = len(X)
    resid = np.asarray(kernel.diag(X), dtype=float).copy()
    total = float(resid.sum())
    cap = min(int(max_inducing), n)
    factors = np.zeros((cap, n))
    chosen = []
    while len(chosen) < cap and resid.sum() > trace_tol * total:
        j = int(np.argmax(resid))
        if resid[j] <= 1e-12 * max(total, 1.0):
            break
        m = len(chosen)
        col = np.asarray(kernel(X, X[j:j + 1]), dtype=float)[:, 0]
        if m:
            col = col - factors[:m].T @ factors[:m, j]
        factors[m] = col / np.sqrt(resid[j])
        resid = np.maximum(resid - factors[m] ** 2, 0.0)
        resid[j] = 0.0
        chosen.append(j)
    return np.array(chosen, dtype=int)


class _SparseRegressionBase:
    objective = "vfe"

    def __init__(self, kernel, inducing_points="auto", noise=0.1, max_inducing=200,
                 trace_tol=1e-3):
        self.kernel = kernel
        self.noise = float(noise)
        self.max_inducing = int(max_inducing)
        self.trace_tol = float(trace_tol)
        self._auto = isinstance(inducing_points, str)
        if self._auto and inducing_points != "auto":
            raise ValueError("inducing_points must be an array or 'auto'")
        self.Z = None if self._auto else _as_2d(inducing_points)

    def fit(self, X, y):
        X = _as_2d(X)
        y = np.asarray(y, dtype=float).ravel()
        if len(y) != len(X):
            raise ValueError("X and y must have equal length")
        sigma2 = max(self.noise, 1e-10)

        if self._auto:
            self.Z = X[_pivoted_cholesky_select(self.kernel, X, self.max_inducing,
                                                self.trace_tol)]
        Z = self.Z
        M = len(Z)
        Luu, jitter_u = cholesky_with_jitter(self.kernel(Z))
        Kuf = self.kernel(Z, X)

        # Whitened cross-covariance V = Luu^-1 Kuf; diag(Kff) = colsums(V^2) and Qff = V^T V
        # exactly.
        V = np.linalg.solve(Luu, Kuf)
        Qff_diag = np.sum(V**2, axis=0)
        kdiag = self.kernel.diag(X)
        resid = np.maximum(kdiag - Qff_diag, 0.0)
        self.trace_residual_ = float(resid.sum() / max(float(kdiag.sum()), 1e-300))
        if not self._auto and self.trace_residual_ > 0.05:
            warnings.warn(
                f"{M} inducing points leave {100 * self.trace_residual_:.1f}% of the kernel "
                "trace unexplained; the sparse fit may underfit (use inducing_points='auto' "
                "or add points)", RuntimeWarning, stacklevel=2)

        if self.objective == "fitc":
            lam_diag = sigma2 + np.maximum(resid, 1e-10)
        else:
            lam_diag = np.full(len(X), sigma2)

        # Posterior over whitened inducing values u~ = Luu^-1 u: q(u~) = N(m~, S~), S~ = (I + V
        # Lam^-1 V^T)^-1, m~ = S~ V Lam^-1 y.
        A = np.eye(M) + (V / lam_diag[None, :]) @ V.T
        LA, _ = cholesky_with_jitter(A)
        b = V @ (y / lam_diag)
        self.m_tilde_ = np.linalg.solve(LA.T, np.linalg.solve(LA, b))

        self.Luu_, self._LA_, self.jitter_used_ = Luu, LA, jitter_u
        self.X_train = X
        self.y_train = y

        # Both bounds are log N(y | 0, Qff + Lambda) with Lambda = sigma2 I (VFE) or sigma2 I +
        # diag(Kff - Qff) (FITC); VFE adds Titsias' trace penalty.
        quad = float((y / lam_diag) @ y) - float(b @ self.m_tilde_)
        logdet = float(np.sum(np.log(lam_diag))) + 2.0 * float(np.sum(np.log(np.diag(LA))))
        lml = -0.5 * (len(y) * _LOG_2PI + logdet + quad)
        if self.objective != "fitc":
            lml -= 0.5 * float(resid.sum()) / sigma2
        self.log_marginal_likelihood_ = float(lml)
        self.inducing_points_ = Z
        return self

    def predict(self, X_test, return_std=True, full_cov=False):
        X_test = _as_2d(X_test)
        k_zt = self.kernel(self.Z, X_test)
        Vz = np.linalg.solve(self.Luu_, k_zt)
        mean = Vz.T @ self.m_tilde_
        W = np.linalg.solve(self._LA_, Vz)
        var = self.kernel.diag(X_test) \
            - np.sum(Vz**2, axis=0) + np.sum(W**2, axis=0)
        var = np.clip(var, 0.0, None)
        if full_cov:
            second = np.diag(var)
        else:
            second = np.sqrt(var)
        if not (return_std or full_cov):
            return mean
        return mean, second

    def log_marginal_likelihood(self):
        if self.log_marginal_likelihood_ is None:
            raise RuntimeError("fit() must be called first")
        return self.log_marginal_likelihood_


class FITC(_SparseRegressionBase):
    """Fully independent training conditional (Snelson & Ghahramani, 2006)."""

    objective = "fitc"


class VFE(_SparseRegressionBase):
    """Variational free-energy bound (Titsias, 2009)."""

    objective = "vfe"


class SparseVFE(VFE):
    """Spec-facing alias of the VFE engine."""


class InducingPointGP(FITC):
    """Spec name for the inducing-point (pseudo-input) regression approximation.

    Thin alias of :class:`FITC` — the Snelson & Ghahramani pseudo-point method that
    augments the effective noise with the low-rank residual ``diag(K - Qff)``.
    """


class SparseGaussianProcess(VFE):
    """Spec name for sparse GP regression via variational induction.

    Thin alias of :class:`VFE` — Titsias' SGPR bound, the standard "sparse GP".
    """

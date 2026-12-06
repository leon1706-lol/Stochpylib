"""Deep Gaussian process: a MAP latent-variable stack of GP layers (Lawrence & Moore 2007;
the MAP variant of Damianou & Lawrence 2013).

Layer ``l`` maps ``H_{l-1} -> H_l`` through its own GP (``H_0 = X``, the last layer's output is
``y``); the hidden matrices ``H_1 .. H_{L-1}`` and every layer's ``(length_scale, variance)`` are
free parameters, jointly maximised on

    sum_l log N(H_l | 0, K_l(H_{l-1}) + noise_l I)

with analytic (GPLVM-style) gradients. Prediction propagates test inputs through the layers by
Monte Carlo and moment-matches the final mixture.
"""

import numpy as np
from stochpylib._lazy import optimize

from stochpylib._rng import as_generator as _rng
from stochpylib.gaussian_processes._utils import _as_2d, cholesky_with_jitter
from stochpylib.gaussian_processes.kernels import MaternKernel, RBFKernel

__all__ = ["DeepGP"]

_LOG_2PI = np.log(2.0 * np.pi)
_FAIL = 1e12


def _spec(kernel):
    """``(kind, length_scale, variance)`` of a stationary RBF/Matern kernel."""
    if kernel is None:
        return "rbf", 1.0, 1.0
    if isinstance(kernel, RBFKernel):
        kind = "rbf"
    elif isinstance(kernel, MaternKernel) and kernel.nu in (0.5, 1.5, 2.5):
        kind = {0.5: "m12", 1.5: "m32", 2.5: "m52"}[kernel.nu]
    else:
        raise ValueError("DeepGP layers support RBFKernel and MaternKernel (nu 0.5/1.5/2.5)")
    ls = np.atleast_1d(np.asarray(kernel.length_scale, dtype=float))
    if ls.size != 1:
        raise ValueError("DeepGP layers use an isotropic length scale")
    return kind, float(ls[0]), float(kernel.variance)


def _shape(kind, u):
    """Kernel shape ``phi(u)`` and ``dphi/du`` as functions of the squared scaled distance."""
    if kind == "rbf":
        phi = np.exp(-0.5 * u)
        return phi, -0.5 * phi
    r = np.sqrt(np.maximum(u, 1e-300))
    if kind == "m12":
        e = np.exp(-r)
        return e, -e / (2.0 * r)
    if kind == "m32":
        e = np.exp(-np.sqrt(3.0) * r)
        return (1.0 + np.sqrt(3.0) * r) * e, -1.5 * e
    e = np.exp(-np.sqrt(5.0) * r)
    return (1.0 + np.sqrt(5.0) * r + 5.0 * u / 3.0) * e, -(5.0 / 6.0) * (1.0 + np.sqrt(5.0) * r) * e


def _sqdist(A, B=None):
    B = A if B is None else B
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
    return np.maximum(d2, 0.0)


def _standardise(R):
    """Column-standardised copy of ``R`` plus the centred columns and their std (for the
    chain rule): the hidden layers live on a fixed scale, which removes the scale ambiguity
    between ``H_l`` and the next layer's length scale (the collapse mode of MAP deep GPs)."""
    mu = R.mean(axis=0)
    sd = np.maximum(R.std(axis=0), 1e-8)
    return (R - mu) / sd, sd


def _standardise_grad(g_hs, Hs, sd):
    return (g_hs - g_hs.mean(axis=0) - Hs * (g_hs * Hs).mean(axis=0)) / sd


def _kernel_from(kind, ls, var):
    if kind == "rbf":
        return RBFKernel(length_scale=ls, variance=var)
    return MaternKernel(nu={"m12": 0.5, "m32": 1.5, "m52": 2.5}[kind], length_scale=ls,
                        variance=var)


class DeepGP:
    """Deep GP regression with ``n_layers`` independently parameterised GP layers.

    ``kernels`` is a list of one kernel per layer (``RBFKernel`` / ``MaternKernel``; ``None``
    means RBF). ``noise`` is the observation noise of the last layer and ``layer_noise`` the
    jitter of the hidden layers. ``kernel_latent``/``kernel_observed``/``noise_obs``/
    ``noise_latent`` are the two-layer spelling of ``kernels``/``noise``/``layer_noise``;
    ``n_inducing`` is accepted for backward compatibility and unused.
    ``fit`` keeps the best of ``n_restarts`` seeded initialisations; ``hidden_``, ``kernels_``,
    ``objective_`` and ``n_iter_`` describe the fit. ``predict(X, return_std=True)`` returns the
    latent mean and standard deviation (MC with ``n_mc`` draws through the hidden layers).
    Inputs and outputs are standardised internally (``x_mean_``/``x_std_``/``y_mean_``/
    ``y_std_``), so ``noise`` is in the units of ``y`` and the fitted layer kernels live on the
    standardised scale.
    """

    def __init__(self, kernels=None, n_layers=2, hidden_dim=1, noise=0.05, layer_noise=0.01,
                 n_restarts=2, max_iter=300, n_mc=200, random_state=None,
                 kernel_latent=None, kernel_observed=None, n_inducing=None,
                 noise_obs=None, noise_latent=None):
        if noise_obs is not None:
            noise = noise_obs
        if noise_latent is not None:
            layer_noise = noise_latent
        if kernels is None and (kernel_latent is not None or kernel_observed is not None):
            kernels = [kernel_latent, kernel_observed]
        if kernels is not None:
            kernels = list(kernels)
            n_layers = len(kernels)
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        self.n_layers = int(n_layers)
        self.kernels = kernels if kernels is not None else [None] * self.n_layers
        self.hidden_dim = int(hidden_dim)
        self.noise = float(noise)
        self.layer_noise = float(layer_noise)
        self.n_restarts = int(n_restarts)
        self.max_iter = int(max_iter)
        self.n_mc = int(n_mc)
        self.random_state = random_state
        self.n_inducing = n_inducing

    def _init_hidden(self, Xs, rng, jitter):
        n = Xs.shape[0]
        hidden = []
        cur = Xs
        for _ in range(self.n_layers - 1):
            centred = cur - cur.mean(axis=0)
            if cur.shape[1] >= self.hidden_dim:
                _, _, vt = np.linalg.svd(centred, full_matrices=False)
                H = centred @ vt[:self.hidden_dim].T
            else:
                H = np.hstack([centred, rng.normal(size=(n, self.hidden_dim - cur.shape[1]))])
            H = H / np.maximum(H.std(axis=0), 1e-12)
            H = H + jitter * rng.normal(size=H.shape)
            hidden.append(H)
            cur = H
        return hidden

    def _objective(self, theta, Xs, Y, specs, noises):
        """Negative joint log likelihood and its gradient."""
        L = self.n_layers
        n = Xs.shape[0]
        hd = self.hidden_dim
        n_hidden = (L - 1) * n * hd
        raw = [theta[l * n * hd:(l + 1) * n * hd].reshape(n, hd) for l in range(L - 1)]
        std = [_standardise(r) for r in raw]
        hidden = [h for h, _ in std]
        logs = theta[n_hidden:]
        inputs = [Xs] + hidden
        outputs = hidden + [Y]
        total = 0.0
        g_hidden = [np.zeros_like(h) for h in hidden]
        g_logs = np.zeros_like(logs)
        for l in range(L):
            ls, var = np.exp(logs[2 * l]), np.exp(logs[2 * l + 1])
            u = _sqdist(inputs[l]) / ls ** 2
            phi, dphi = _shape(specs[l][0], u)
            np.fill_diagonal(dphi, 0.0)
            K = var * phi + noises[l] * np.eye(n)
            try:
                Lc = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                return _FAIL, np.zeros_like(theta)
            Yl = outputs[l]
            d_out = Yl.shape[1]
            alpha = np.linalg.solve(Lc.T, np.linalg.solve(Lc, Yl))
            total += (-0.5 * float(np.sum(Yl * alpha)) - d_out * float(np.sum(np.log(np.diag(Lc))))
                      - 0.5 * n * d_out * _LOG_2PI)
            Kinv = np.linalg.solve(Lc.T, np.linalg.solve(Lc, np.eye(n)))
            G = 0.5 * (alpha @ alpha.T - d_out * Kinv)
            g_logs[2 * l + 1] += float(np.sum(G * var * phi))
            gphi = G * var * dphi
            g_logs[2 * l] += float(np.sum(gphi * (-2.0 * u)))
            if l >= 1:
                M = 4.0 * gphi / ls ** 2
                g_hidden[l - 1] += M.sum(axis=1)[:, None] * inputs[l] - M @ inputs[l]
            if l < L - 1:
                g_hidden[l] += -alpha
        if not np.isfinite(total):
            return _FAIL, np.zeros_like(theta)
        g_raw = [_standardise_grad(g, h, sd) for g, (h, sd) in zip(g_hidden, std)]
        grad = np.concatenate([g.ravel() for g in g_raw] + [g_logs])
        return -total, -grad

    def fit(self, X, y):
        X = _as_2d(X)
        y = np.asarray(y, dtype=float).ravel()
        if len(y) != len(X):
            raise ValueError("X and y must have equal length")
        n = len(y)
        rng = _rng(self.random_state)
        specs = [_spec(k) for k in self.kernels]
        L = self.n_layers
        self.y_mean_, self.y_std_ = float(y.mean()), float(max(y.std(), 1e-12))
        Y = ((y - self.y_mean_) / self.y_std_)[:, None]
        self.x_mean_ = X.mean(axis=0)
        self.x_std_ = np.maximum(X.std(axis=0), 1e-12)
        Xs = (X - self.x_mean_) / self.x_std_
        noises = [self.layer_noise] * (L - 1) + [self.noise / self.y_std_ ** 2]
        hd = self.hidden_dim
        n_hidden = (L - 1) * n * hd

        best = None
        n_iter = 0
        for r in range(max(self.n_restarts, 1)):
            hidden0 = self._init_hidden(Xs, rng, 0.0 if r == 0 else 0.3)
            logs0 = []
            for kind, ls, var in specs:
                scale = 1.0 if r == 0 else float(np.exp(rng.normal(0.0, 0.3)))
                logs0 += [np.log(ls * scale), np.log(var)]
            theta0 = np.concatenate([h.ravel() for h in hidden0] + [np.asarray(logs0)])
            res = optimize.minimize(self._objective, theta0, args=(Xs, Y, specs, noises),
                                    jac=True, method="L-BFGS-B",
                                    options={"maxiter": self.max_iter})
            n_iter += int(res.nit)
            if best is None or res.fun < best.fun:
                best = res
        theta = best.x
        self.hidden_ = [_standardise(theta[l * n * hd:(l + 1) * n * hd].reshape(n, hd))[0]
                        for l in range(L - 1)]
        logs = theta[n_hidden:]
        self.kernels_ = [_kernel_from(specs[l][0], float(np.exp(logs[2 * l])),
                                      float(np.exp(logs[2 * l + 1]))) for l in range(L)]
        self.objective_ = float(-best.fun)
        self.n_iter_ = n_iter
        self._inputs = [Xs] + self.hidden_
        self._outputs = self.hidden_ + [Y]
        self._chol = []
        self._alpha = []
        for l in range(L):
            K = self.kernels_[l](self._inputs[l]) + noises[l] * np.eye(n)
            Lc, _ = cholesky_with_jitter(K)
            self._chol.append(Lc)
            self._alpha.append(np.linalg.solve(Lc.T, np.linalg.solve(Lc, self._outputs[l])))
        self.X_train, self.y_train = X, y
        return self

    def _layer_predict(self, l, A):
        Ks = self.kernels_[l](A, self._inputs[l])
        mean = Ks @ self._alpha[l]
        v = np.linalg.solve(self._chol[l], Ks.T)
        var = np.clip(self.kernels_[l].diag(A) - np.sum(v ** 2, axis=0), 1e-12, None)
        return mean, var

    def predict(self, X_test, return_std=False):
        if not hasattr(self, "kernels_"):
            raise RuntimeError("fit() must be called first")
        Xs = (_as_2d(X_test) - self.x_mean_) / self.x_std_
        L = self.n_layers
        if L == 1:
            mean, var = self._layer_predict(0, Xs)
            mean = mean[:, 0] * self.y_std_ + self.y_mean_
            std = np.sqrt(var) * self.y_std_
            return (mean, std) if return_std else mean
        rng = _rng(self.random_state)
        m = Xs.shape[0]
        draws = self.n_mc
        cur = np.broadcast_to(Xs, (draws,) + Xs.shape).reshape(draws * m, -1)
        for l in range(L - 1):
            mean, var = self._layer_predict(l, cur)
            cur = mean + np.sqrt(var)[:, None] * rng.standard_normal(mean.shape)
        mean, var = self._layer_predict(L - 1, cur)
        mean = mean[:, 0].reshape(draws, m)
        var = var.reshape(draws, m)
        mu = mean.mean(axis=0) * self.y_std_ + self.y_mean_
        std = np.sqrt(var.mean(axis=0) + mean.var(axis=0)) * self.y_std_
        return (mu, std) if return_std else mu

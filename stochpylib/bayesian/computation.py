"""Posterior approximations: Laplace, expectation propagation, mean-field/full-rank
variational inference (delegating to :mod:`stochpylib.advanced_mcmc.variational`), and
Pareto-smoothed self-normalized importance sampling.

VI here is a thin wrapper, not a reimplementation: per the vault's design-scorecard note
(``bayesian.computation`` was thinner than the rest of the module), ``MFVariational``
delegates straight to ``advanced_mcmc.MeanFieldVI``/``ADVI`` rather than duplicating them.
"""

import numpy as np
from stochpylib._lazy import optimize

from stochpylib.bayesian._common import _as_log_density, _cholesky_psd, _rng
from stochpylib.bayesian._result import PosteriorApproximation

__all__ = ["LaplacePosterior", "EP_Posterior", "MFVariational", "ImportanceSamplingPosterior"]


def LaplacePosterior(target, theta0, *, grad=None, hessian=None, method="BFGS", maxiter=500):
    """Gaussian approximation to the posterior at its mode: mean = MAP estimate, cov =
    the inverse negative Hessian of the log-density there."""
    ld = _as_log_density(target)
    theta0 = np.atleast_1d(np.asarray(theta0, dtype=float))
    dim = len(theta0)

    def neg_log(theta):
        return -ld(theta)

    def neg_grad(theta):
        return -ld.grad(theta)

    jac = neg_grad if (grad is not None or ld.has_gradient) else None
    res = optimize.minimize(neg_log, theta0, method=method, jac=jac,
                             options={"maxiter": maxiter})
    theta_hat = res.x
    success = bool(res.success) and np.all(np.isfinite(theta_hat)) and np.isfinite(res.fun)
    if not success:
        res2 = optimize.minimize(neg_log, theta0, method="Nelder-Mead",
                                  options={"maxiter": maxiter * 4, "xatol": 1e-8, "fatol": 1e-8})
        if res2.fun < res.fun:
            res, theta_hat = res2, res2.x

    H = hessian(theta_hat) if hessian is not None else ld.hessian(theta_hat)
    H = np.atleast_2d(np.asarray(H, dtype=float))
    neg_H = -H
    jitter_used = 0.0
    try:
        L = _cholesky_psd(neg_H, jitter=1e-10)
    except np.linalg.LinAlgError:
        neg_H = neg_H + 1e-6 * np.eye(dim)
        jitter_used = 1e-6
        L = _cholesky_psd(neg_H)
    cov = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(dim)))
    cov = 0.5 * (cov + cov.T)

    logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
    log_evidence = float(ld(theta_hat) + dim / 2.0 * np.log(2.0 * np.pi) - 0.5 * logdet)

    return PosteriorApproximation(
        "laplace", theta_hat, cov, log_evidence_=log_evidence,
        extras={"hessian": H, "n_evals": ld.n_evals, "optimizer_success": bool(res.success),
                "jitter": jitter_used, "mode": theta_hat})


def EP_Posterior(prior_mean, prior_cov, A, log_site, *, n_iter=50, damping=0.8, tol=1e-6,
                  quad_points=40):
    """Gaussian expectation propagation for ``p(theta) propto N(theta|m0,V0) *
    prod_i t_i(A_i theta)``, with sites ``t_i(f) = exp(log_site(f, i))``.

    ``A`` is ``(n, d)`` for scalar sites ``t_i(a_i^T theta)`` -- ``log_site(f, i)`` is vectorized
    over a 1-D array of cavity-quadrature nodes -- or ``(n, q, d)`` for ``q``-dimensional sites
    (``q <= 3``, e.g. multinomial-logit class scores): ``log_site(F, i)`` then receives nodes ``F``
    of shape ``(m, q)`` and returns ``m`` log-values. Moments of each tilted site use a tensor
    Gauss-Hermite rule (``quad_points`` per axis, reduced to 24/12 for ``q`` = 2/3).
    """
    from stochpylib.numerical_methods import GaussHermite

    m0 = np.atleast_1d(np.asarray(prior_mean, dtype=float))
    V0 = np.atleast_2d(np.asarray(prior_cov, dtype=float))
    A = np.asarray(A, dtype=float)
    scalar_sites = A.ndim == 2
    A3 = A[:, None, :] if scalar_sites else A
    if A3.ndim != 3:
        raise ValueError("A must be (n, d) or (n, q, d)")
    n, q, d = A3.shape
    if q > 3:
        raise ValueError("EP supports site dimension q <= 3")
    pts = quad_points if q == 1 else (24 if q == 2 else 12)
    gh = GaussHermite(pts, kind="probabilists")
    grids = np.meshgrid(*([gh.nodes_] * q), indexing="ij")
    Z_nodes = np.stack([g.ravel() for g in grids], axis=1)
    w_nodes = np.ones(len(Z_nodes))
    for k in range(q):
        w_nodes = w_nodes * np.take(gh.weights_, np.indices([pts] * q)[k].ravel())

    T = np.zeros((n, q, q))
    nu = np.zeros((n, q))
    V0inv = np.linalg.inv(V0)

    def refresh_posterior():
        prec = V0inv + sum(A3[i].T @ T[i] @ A3[i] for i in range(n))
        L = _cholesky_psd(prec)
        Vn = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(d)))
        Vn = 0.5 * (Vn + Vn.T)
        mn = Vn @ (V0inv @ m0 + sum(A3[i].T @ nu[i] for i in range(n)))
        return mn, Vn

    def tilted_moments(cav_mean, cav_cov, i):
        """(Z0, log Z0, m_hat, cov_hat) of the tilted distribution q_{-i}(f) t_i(f)."""
        Lc = np.linalg.cholesky(cav_cov)
        nodes = cav_mean + Z_nodes @ Lc.T
        vals = np.asarray(log_site(nodes[:, 0] if scalar_sites else nodes, i), dtype=float)
        site_max = np.max(vals)
        w = np.exp(vals - site_max) * w_nodes
        Z0 = np.sum(w)
        if Z0 <= 1e-300:
            return Z0, -np.inf, cav_mean, cav_cov
        m_hat = (w[:, None] * nodes).sum(axis=0) / Z0
        diff = nodes - m_hat
        cov_hat = (diff * w[:, None]).T @ diff / Z0
        cov_hat = 0.5 * (cov_hat + cov_hat.T) + 1e-10 * np.eye(q)
        return Z0, float(np.log(Z0) + site_max), m_hat, cov_hat

    def cavity(i, m, V):
        Ai = A3[i]
        S = Ai @ V @ Ai.T + 1e-12 * np.eye(q)
        Sinv = np.linalg.inv(S)
        lam = Sinv - T[i]
        eta = Sinv @ (Ai @ m) - nu[i]
        return lam, eta

    m, V = refresh_posterior()
    n_iter_run = 0
    for it in range(n_iter):
        max_change = 0.0
        n_iter_run = it + 1
        for i in range(n):
            lam, eta = cavity(i, m, V)
            if np.min(np.linalg.eigvalsh(0.5 * (lam + lam.T))) <= 1e-10:
                continue
            cav_cov = np.linalg.inv(lam)
            cav_cov = 0.5 * (cav_cov + cav_cov.T)
            cav_mean = cav_cov @ eta
            Z0, _, m_hat, cov_hat = tilted_moments(cav_mean, cav_cov, i)
            if Z0 <= 1e-300:
                continue
            Shat_inv = np.linalg.inv(cov_hat)
            new_T = T[i] + damping * ((Shat_inv - lam) - T[i])
            new_T = 0.5 * (new_T + new_T.T)
            new_nu = nu[i] + damping * ((Shat_inv @ m_hat - eta) - nu[i])
            max_change = max(max_change, float(np.max(np.abs(new_T - T[i]))),
                             float(np.max(np.abs(new_nu - nu[i]))))
            T[i], nu[i] = new_T, new_nu
            m, V = refresh_posterior()
        if max_change < tol:
            break

    # EP log-evidence with a Gaussian-site correction so approximate sites aren't double-counted.
    prec = V0inv + sum(A3[i].T @ T[i] @ A3[i] for i in range(n))
    L = _cholesky_psd(prec)
    logdet_prec = 2.0 * np.sum(np.log(np.diag(L)))
    _, logdet_V0inv = np.linalg.slogdet(V0inv)
    gauss_term = -0.5 * logdet_prec + 0.5 * logdet_V0inv + 0.5 * m @ np.linalg.solve(V, m) \
        - 0.5 * m0 @ V0inv @ m0
    site_correction = 0.0
    for i in range(n):
        lam, eta = cavity(i, m, V)
        cav_cov = np.linalg.inv(lam + 1e-12 * np.eye(q))
        cav_cov = 0.5 * (cav_cov + cav_cov.T)
        cav_mean = cav_cov @ eta
        _, logZ_i, m_hat, cov_hat = tilted_moments(cav_mean, cav_cov, i)
        log_site_norm = (0.5 * (np.linalg.slogdet(cov_hat)[1] - np.linalg.slogdet(cav_cov)[1])
                         + 0.5 * (m_hat @ np.linalg.solve(cov_hat, m_hat)
                                  - cav_mean @ np.linalg.solve(cav_cov, cav_mean)))
        site_correction += logZ_i - log_site_norm
    log_evidence = float(gauss_term + site_correction)

    site_tau = T[:, 0, 0] if scalar_sites else T
    site_nu = nu[:, 0] if scalar_sites else nu
    return PosteriorApproximation(
        "ep", m, V, log_evidence_=log_evidence,
        extras={"site_tau": site_tau, "site_nu": site_nu, "n_iter_": n_iter_run})


def MFVariational(target, dim, *, rank="mean-field", lower=None, upper=None, n_iter=2000,
                   n_mc=10, lr=0.05, init_mean=None, random_state=None, grad_log_prob=None):
    """Gaussian variational posterior via ``advanced_mcmc.MeanFieldVI``/``ADVI``.

    ``grad_log_prob`` supplies an analytic gradient (otherwise autodiff, then finite differences).
    ``log_evidence_`` is the ELBO averaged over the last 10% of iterations, which removes the
    Monte Carlo noise of a single final estimate; it is a lower bound on ``log p(data)``.
    """
    from stochpylib.advanced_mcmc import LogDensity, MeanFieldVI, ADVI

    ld = _as_log_density(target)
    if grad_log_prob is not None:
        ld = LogDensity(ld.log_prob, grad_log_prob)
    log_prob = ld.log_prob if hasattr(ld, "log_prob") else ld
    grad_log_prob = ld.grad_log_prob if ld.has_gradient else None

    if rank == "full" or lower is not None or upper is not None:
        engine = ADVI(log_prob, dim, grad_log_prob=grad_log_prob, rank=rank, lower=lower,
                       upper=upper, n_iter=n_iter, n_mc=n_mc, lr=lr, init_mean=init_mean)
        engine.fit(random_state=random_state)
        mean_ = engine.mean_
        if rank == "full" and getattr(engine, "scale_tril_", None) is not None:
            cov_ = engine.scale_tril_ @ engine.scale_tril_.T
        else:
            cov_ = np.diag(engine.std_ ** 2)
    else:
        engine = MeanFieldVI(log_prob, dim, grad_log_prob=grad_log_prob, n_iter=n_iter,
                              n_mc=n_mc, lr=lr, init_mean=init_mean)
        engine.fit(random_state=random_state)
        mean_ = engine.mean_
        cov_ = np.diag(engine.std_ ** 2)

    elbo_hist = engine.elbo_history_
    tail = max(1, len(elbo_hist) // 10)
    return PosteriorApproximation(
        "vi", mean_, cov_, log_evidence_=float(np.mean(elbo_hist[-tail:])),
        n_iter_=engine.n_iter_, converged_=engine.converged_,
        extras={"engine": engine, "elbo_history": elbo_hist,
                "evidence_is_lower_bound": True})


def ImportanceSamplingPosterior(target, proposal=None, n=4000, *, theta0=None, df=5,
                                 scale=1.5, smooth="psis", random_state=None):
    """Self-normalized importance sampling posterior. Default proposal: a Laplace fit
    widened into a multivariate-t (``df``, ``scale``x the Laplace covariance)."""
    from stochpylib.bayesian._common import _psis
    from stochpylib.distributions import MultivariateT, Normal

    ld = _as_log_density(target)
    rng = _rng(random_state)

    if proposal is None:
        t0 = theta0 if theta0 is not None else np.zeros(1)
        lap = LaplacePosterior(target, t0)
        dim = lap.dim
        shape = scale ** 2 * lap.cov_
        if dim == 1:
            prop_dist = Normal(float(lap.mean_[0]), float(np.sqrt(shape[0, 0])))

            def log_q(theta):
                return float(np.log(np.clip(prop_dist.pdf(theta[0]), 1e-300, None)))

            def sample_q(m, rng2):
                return prop_dist.rvs(m, random_state=rng2)[:, None]
        else:
            prop_dist = MultivariateT(df, lap.mean_, shape)

            def log_q(theta):
                return float(np.log(max(prop_dist.pdf(theta), 1e-300)))

            def sample_q(m, rng2):
                return prop_dist.rvs(m, random_state=rng2)
    else:
        if hasattr(proposal, "sample") and hasattr(proposal, "logpdf"):
            dim = proposal.dim

            def sample_q(m, rng2):
                return proposal.sample(m, random_state=rng2)

            def log_q(theta):
                return proposal.logpdf(theta)
        else:
            sampler, logpdf_fn = proposal
            dim = np.atleast_1d(np.asarray(theta0)).size if theta0 is not None else 1
            sample_q, log_q = sampler, logpdf_fn

    thetas = sample_q(n, rng)
    thetas = np.atleast_2d(thetas)
    log_p = np.array([ld(th) for th in thetas])
    log_q_vals = np.array([log_q(th) for th in thetas])
    log_w = log_p - log_q_vals

    log_evidence = float(np.log(np.sum(np.exp(log_w - log_w.max()))) + log_w.max() - np.log(n))

    if smooth == "psis":
        log_w_smooth, k = _psis(log_w)
    else:
        log_w_smooth, k = log_w - np.log(np.sum(np.exp(log_w - log_w.max()))) - log_w.max(), None
    w = np.exp(log_w_smooth)
    w = w / w.sum()
    mean = np.sum(thetas * w[:, None], axis=0)
    diff = thetas - mean
    cov = (diff * w[:, None]).T @ diff
    ess = float(1.0 / np.sum(w ** 2))

    return PosteriorApproximation(
        "importance", mean, cov, log_evidence_=log_evidence, samples_=thetas,
        weights_=w, extras={"ess": ess, "pareto_k": k, "n": n})


def _iwae_log_evidence(log_post, mean, cov, n=1000, random_state=None):
    """Importance-weighted bound ``log (1/K) sum p(theta_k) / q(theta_k)`` with ``q`` the fitted
    Gaussian (Burda et al. 2016); tighter than the ELBO and consistent as ``K`` grows."""
    rng = _rng(random_state)
    mean = np.atleast_1d(mean)
    cov = np.atleast_2d(cov)
    L = np.linalg.cholesky(cov + 1e-12 * np.eye(len(mean)))
    z = rng.standard_normal((int(n), len(mean)))
    theta = mean + z @ L.T
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    log_q = -0.5 * np.sum(z ** 2, axis=1) - 0.5 * len(mean) * np.log(2 * np.pi) - 0.5 * logdet
    log_w = np.array([log_post(t) for t in theta]) - log_q
    m = np.max(log_w)
    return float(m + np.log(np.mean(np.exp(log_w - m))))


def _bridge_log_evidence(log_post, draws, n_iter=500, tol=1e-10, random_state=None):
    """Bridge-sampling log evidence (Meng & Wong 1996): a Gaussian proposal is fitted to the first
    half of the posterior draws, the second half and fresh proposal draws feed the optimal-bridge
    fixed-point iteration (Gronau et al. 2017), run in log space."""
    rng = _rng(random_state)
    draws = np.atleast_2d(draws)
    if draws.shape[0] == 1:
        draws = draws.T
    n = len(draws)
    fit, use = draws[: n // 2], draws[n // 2:]
    mu = fit.mean(axis=0)
    cov = np.atleast_2d(np.cov(fit, rowvar=False)) + 1e-10 * np.eye(draws.shape[1])
    L = np.linalg.cholesky(cov)
    d = draws.shape[1]
    logdet = 2.0 * np.sum(np.log(np.diag(L)))

    def log_g(x):
        z = np.linalg.solve(L, (x - mu).T).T
        return -0.5 * np.sum(z ** 2, axis=1) - 0.5 * d * np.log(2 * np.pi) - 0.5 * logdet

    n2 = len(use)
    prop = mu + rng.standard_normal((n2, d)) @ L.T
    l2 = np.array([log_post(t) for t in use]) - log_g(use)
    l1 = np.array([log_post(t) for t in prop]) - log_g(prop)
    s1 = s2 = 0.5
    shift = float(np.median(l2))
    a1, a2 = l1 - shift, l2 - shift
    log_r = 0.0
    for _ in range(int(n_iter)):
        den2 = np.logaddexp(np.log(s1) + a2, np.log(s2) + log_r)
        num = np.logaddexp.reduce(a2 - den2) - np.log(n2)
        den1 = np.logaddexp(np.log(s1) + a1, np.log(s2) + log_r)
        den = np.logaddexp.reduce(-den1) - np.log(n2)
        new = num - den
        if abs(new - log_r) < tol:
            log_r = new
            break
        log_r = new
    return float(log_r + shift)

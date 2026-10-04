"""Bayesian models: linear/logistic regression, naive Bayes, hierarchical normal
models, finite mixtures, discrete Bayesian networks, Dirichlet-process mixtures."""

import numpy as np
from scipy import special

from stochpylib.bayesian._common import _as_1d, _as_2d, _cholesky_psd, _rng
from stochpylib.bayesian._common import _LocScaleT

__all__ = ["BayesianLinear", "BayesianLogistic", "NaiveBayes", "HierarchicalModel",
           "MixtureModel", "BayesianNetwork", "DirichletProcess"]


class BayesianLinear:
    """Conjugate Normal-Inverse-Gamma Bayesian linear regression:
    ``beta | sigma2 ~ N(m0, sigma2*V0)``, ``sigma2 ~ InvGamma(a0, b0)``."""

    def __init__(self, prior_precision=1e-6, prior_mean=None, prior_cov=None, a0=1e-2,
                 b0=1e-2, fit_intercept=True):
        self.prior_precision = float(prior_precision)
        self.prior_mean = prior_mean
        self.prior_cov = prior_cov
        self.a0 = float(a0)
        self.b0 = float(b0)
        self.fit_intercept = bool(fit_intercept)

    def _design(self, X):
        X = _as_2d(X, "X")
        if self.fit_intercept:
            return np.column_stack([np.ones(X.shape[0]), X])
        return X

    def fit(self, X, y):
        Xd = self._design(X)
        y = _as_1d(y, "y")
        n, p = Xd.shape
        V0 = (np.eye(p) / self.prior_precision if self.prior_cov is None
              else np.atleast_2d(np.asarray(self.prior_cov, dtype=float)))
        m0 = np.zeros(p) if self.prior_mean is None else np.asarray(self.prior_mean, dtype=float)
        V0inv = np.linalg.inv(V0)

        XtX = Xd.T @ Xd
        Vn_inv = V0inv + XtX
        L = _cholesky_psd(Vn_inv)
        Vn = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(p)))
        Vn = 0.5 * (Vn + Vn.T)
        mn = Vn @ (V0inv @ m0 + Xd.T @ y)
        an = self.a0 + n / 2.0
        bn = self.b0 + 0.5 * (y @ y + m0 @ V0inv @ m0 - mn @ Vn_inv @ mn)

        self.V0_, self.m0_ = V0, m0
        self.V_n_, self.a_n_, self.b_n_ = Vn, an, bn
        self.coef_ = mn
        self.mean_ = mn
        self.sigma2_ = bn / (an - 1.0) if an > 1 else np.inf
        self.cov_params_ = self.sigma2_ * Vn
        self.std_errors_ = np.sqrt(np.diag(self.cov_params_))
        self.n_obs_ = n
        self.p_ = p
        self._Xd_, self._y_ = Xd, y

        _, logdet_Vn = np.linalg.slogdet(Vn)
        _, logdet_V0 = np.linalg.slogdet(V0)
        self.log_evidence_ = float(
            special.gammaln(an) - special.gammaln(self.a0) + self.a0 * np.log(self.b0)
            - an * np.log(bn) + 0.5 * (logdet_Vn - logdet_V0) - n / 2.0 * np.log(2 * np.pi))
        self.loglik_ = self.log_likelihood_at_mean(Xd, y)
        return self

    def log_likelihood_at_mean(self, Xd, y):
        resid = y - Xd @ self.coef_
        sigma2 = self.sigma2_
        n = len(y)
        return float(-n / 2.0 * np.log(2 * np.pi * sigma2) - np.sum(resid ** 2) / (2 * sigma2))

    def predictive(self, X_new):
        Xd = self._design(X_new)
        mean = Xd @ self.coef_
        scale2 = (self.b_n_ / self.a_n_) * (1.0 + np.einsum("ij,jk,ik->i", Xd, self.V_n_, Xd))
        return [_LocScaleT(2 * self.a_n_, float(mean[i]), float(np.sqrt(scale2[i])))
                for i in range(Xd.shape[0])]

    def predict(self, X_new, return_std=False):
        Xd = self._design(X_new)
        mean = Xd @ self.coef_
        if not return_std:
            return mean
        scale2 = (self.b_n_ / self.a_n_) * (1.0 + np.einsum("ij,jk,ik->i", Xd, self.V_n_, Xd))
        df = 2 * self.a_n_
        var = scale2 * (df / (df - 2)) if df > 2 else np.full_like(scale2, np.inf)
        return mean, np.sqrt(var)

    def predict_interval(self, X_new, level=0.95):
        preds = self.predictive(X_new)
        alpha2 = (1 - level) / 2
        return [(float(p.ppf(alpha2)), float(p.ppf(1 - alpha2))) for p in preds]

    def credible_interval(self, level=0.95):
        alpha2 = (1 - level) / 2
        se = self.std_errors_
        df = 2 * self.a_n_
        from stochpylib.distributions import Student_t
        tcrit = float(Student_t(df).ppf(1 - alpha2))
        return [(float(self.coef_[j] - tcrit * se[j]), float(self.coef_[j] + tcrit * se[j]))
                for j in range(len(self.coef_))]

    def sample(self, n=1, random_state=None):
        rng = _rng(random_state)
        sigma2 = self.b_n_ / rng.gamma(self.a_n_, 1.0, size=n)
        L = _cholesky_psd(self.V_n_)
        z = rng.standard_normal((n, self.p_))
        beta = self.coef_[None, :] + np.sqrt(sigma2)[:, None] * (z @ L.T)
        return beta, sigma2

    def pointwise_log_lik(self, samples):
        """``(S, n)`` pointwise log-likelihood on the training data for WAIC/LOO, from
        ``sample()``'s ``(beta, sigma2)`` draws (or a bare ``(S, p)`` beta array at the
        fitted ``sigma2_``)."""
        if isinstance(samples, tuple):
            beta, sigma2 = samples
        else:
            beta = np.atleast_2d(samples)
            sigma2 = np.full(len(beta), self.sigma2_)
        resid = self._y_[None, :] - beta @ self._Xd_.T
        return -0.5 * np.log(2 * np.pi * sigma2)[:, None] - 0.5 * resid ** 2 / sigma2[:, None]

    def summary(self):
        se = self.std_errors_
        return {"coef": self.coef_.tolist(), "std_errors": se.tolist(),
                "sigma2": float(self.sigma2_), "log_evidence": self.log_evidence_,
                "credible_interval_95": self.credible_interval(0.95)}

    def __repr__(self):
        return f"BayesianLinear(p={getattr(self, 'p_', '?')}, fit_intercept={self.fit_intercept})"


def _sigmoid(z):
    return special.expit(z)


class BayesianLogistic:
    """Bayesian logistic regression with a Gaussian prior ``N(m0, prior_var*I)`` on the
    coefficients. ``method``: ``"laplace"`` (default, MAP + Gaussian curvature),
    ``"ep"`` (expectation propagation via :func:`~stochpylib.bayesian.computation.EP_Posterior`
    on the probit link -- the closest tractable EP site to a logistic one), ``"mcmc"``
    (NUTS with the analytic gradient), or ``"vi"``."""

    def __init__(self, prior_var=1.0, prior_mean=None, fit_intercept=True, method="laplace",
                 n_samples=2000, n_warmup=1000, random_state=None, max_iter=100, tol=1e-8):
        self.prior_var = float(prior_var)
        self.prior_mean = prior_mean
        self.fit_intercept = bool(fit_intercept)
        self.method = method
        self.n_samples = int(n_samples)
        self.n_warmup = int(n_warmup)
        self.random_state = random_state
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def _design(self, X):
        X = _as_2d(X, "X")
        return np.column_stack([np.ones(X.shape[0]), X]) if self.fit_intercept else X

    def _log_post_and_grad(self, Xd, y, m0, prior_prec):
        def log_post(beta):
            z = Xd @ beta
            ll = np.sum(y * z - np.logaddexp(0.0, z))
            lp = -0.5 * prior_prec * np.sum((beta - m0) ** 2)
            return ll + lp

        def grad(beta):
            p = _sigmoid(Xd @ beta)
            return Xd.T @ (y - p) - prior_prec * (beta - m0)

        return log_post, grad

    def _map_newton(self, Xd, y, m0, prior_prec):
        beta = m0.copy()
        p_dim = Xd.shape[1]
        for _ in range(self.max_iter):
            p = _sigmoid(Xd @ beta)
            grad = Xd.T @ (y - p) - prior_prec * (beta - m0)
            W = p * (1 - p)
            H = -(Xd.T * W) @ Xd - prior_prec * np.eye(p_dim)
            step = np.linalg.solve(-H, grad)
            beta_new = beta + step
            if np.max(np.abs(step)) < self.tol:
                beta = beta_new
                break
            beta = beta_new
        p = _sigmoid(Xd @ beta)
        W = p * (1 - p)
        H = -(Xd.T * W) @ Xd - prior_prec * np.eye(p_dim)
        return beta, H

    def fit(self, X, y):
        Xd = self._design(X)
        y = _as_1d(y, "y")
        self.classes_ = np.unique(y)
        if not set(self.classes_.tolist()) <= {0.0, 1.0}:
            raise ValueError("y must be binary in {0, 1}")
        n, p = Xd.shape
        m0 = np.zeros(p) if self.prior_mean is None else np.asarray(self.prior_mean, dtype=float)
        prior_prec = 1.0 / self.prior_var

        beta_hat, H = self._map_newton(Xd, y, m0, prior_prec)
        cov_laplace = np.linalg.inv(-H)
        cov_laplace = 0.5 * (cov_laplace + cov_laplace.T)
        log_post, grad = self._log_post_and_grad(Xd, y, m0, prior_prec)
        _, logdet_negH = np.linalg.slogdet(-H)
        self.map_ = beta_hat
        self.log_evidence_laplace_ = float(
            log_post(beta_hat) + p / 2.0 * np.log(2 * np.pi) - 0.5 * logdet_negH)

        if self.method == "laplace":
            self.coef_, self.cov_ = beta_hat, cov_laplace
            self.log_evidence_ = self.log_evidence_laplace_
            self.samples_ = None
        elif self.method == "ep":
            from stochpylib.bayesian.computation import EP_Posterior
            signed = np.where(y == 1, 1.0, -1.0)

            def log_site(f, i):
                # True logistic site (not a probit stand-in): EP's Gauss-Hermite moment matching
                # works against any analytic site.
                return -np.logaddexp(0.0, -signed[i] * f)

            ep = EP_Posterior(m0, np.eye(p) * self.prior_var, Xd, log_site)
            self.coef_, self.cov_ = ep.mean_, ep.cov_
            self.log_evidence_ = ep.log_evidence_
            self.samples_ = None
            self._ep_ = ep
        elif self.method == "mcmc":
            from stochpylib.advanced_mcmc import NoUTurnSampler
            nuts = NoUTurnSampler(log_post, grad, n_samples=self.n_samples,
                                   n_warmup=self.n_warmup)
            nuts.sample(beta_hat, random_state=self.random_state)
            self.samples_ = nuts.get_samples()
            self.coef_ = self.samples_.mean(axis=0)
            self.cov_ = np.atleast_2d(np.cov(self.samples_, rowvar=False))
            self.log_evidence_ = None
            self._mcmc_ = nuts
        elif self.method == "vi":
            from stochpylib.bayesian.computation import MFVariational
            vi = MFVariational(log_post, p, grad_log_prob=grad, random_state=self.random_state)
            self.coef_, self.cov_ = vi.mean_, vi.cov_
            self.log_evidence_ = vi.log_evidence_
            self.samples_ = None
            self._vi_ = vi
        else:
            raise ValueError("method must be 'laplace', 'ep', 'mcmc', or 'vi'")

        self.n_obs_, self.p_ = n, p
        self._Xd_, self._y_ = Xd, y
        self.n_iter_ = self.max_iter
        return self

    def _linear_predictor_stats(self, Xd):
        mean = Xd @ self.coef_
        var = np.einsum("ij,jk,ik->i", Xd, self.cov_, Xd)
        return mean, var

    def predict_proba(self, X_new, method="probit", random_state=0):
        Xd = self._design(X_new)
        if method == "mc" or self.samples_ is not None:
            samples = self.samples_ if self.samples_ is not None else \
                _rng(random_state).multivariate_normal(self.coef_, self.cov_, size=2000)
            probs = _sigmoid(samples @ Xd.T).mean(axis=0)
            return np.column_stack([1 - probs, probs])
        mean, var = self._linear_predictor_stats(Xd)
        kappa = 1.0 / np.sqrt(1.0 + np.pi * var / 8.0)
        probs = _sigmoid(kappa * mean)
        return np.column_stack([1 - probs, probs])

    def predict(self, X_new):
        return (self.predict_proba(X_new)[:, 1] >= 0.5).astype(float)

    def credible_interval(self, level=0.95):
        alpha2 = (1 - level) / 2
        z = float(special.ndtri(1 - alpha2))
        se = np.sqrt(np.diag(self.cov_))
        return [(float(self.coef_[j] - z * se[j]), float(self.coef_[j] + z * se[j]))
                for j in range(len(self.coef_))]

    def sample(self, n=1, random_state=None):
        if self.samples_ is not None:
            rng = _rng(random_state)
            idx = rng.integers(0, len(self.samples_), size=n)
            return self.samples_[idx]
        rng = _rng(random_state)
        L = _cholesky_psd(self.cov_)
        return self.coef_ + rng.standard_normal((n, self.p_)) @ L.T

    def pointwise_log_lik(self, samples):
        z = np.atleast_2d(samples) @ self._Xd_.T
        y = self._y_[None, :]
        return y * z - np.logaddexp(0.0, z)

    def summary(self):
        return {"coef": self.coef_.tolist(), "std_errors": np.sqrt(np.diag(self.cov_)).tolist(),
                "log_evidence": self.log_evidence_, "method": self.method,
                "credible_interval_95": self.credible_interval(0.95)}

    def __repr__(self):
        return f"BayesianLogistic(method={self.method!r})"


class NaiveBayes:
    """Naive Bayes with a Bayesian (posterior-mean) point estimate of every parameter:
    Dirichlet(alpha) class prior, and per-feature conjugate posteriors --
    Beta(alpha,alpha) for ``"bernoulli"``, Dirichlet(alpha) for ``"multinomial"``, a
    variance-floored empirical mean/var for ``"gaussian"``."""

    def __init__(self, distribution="gaussian", alpha=1.0, class_prior=None, var_smoothing=1e-9):
        if distribution not in ("gaussian", "bernoulli", "multinomial"):
            raise ValueError("distribution must be 'gaussian', 'bernoulli', or 'multinomial'")
        self.distribution = distribution
        self.alpha = float(alpha)
        self.class_prior = class_prior
        self.var_smoothing = float(var_smoothing)

    def fit(self, X, y):
        X = _as_2d(X, "X")
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n, d = X.shape
        counts = np.array([np.sum(y == c) for c in self.classes_], dtype=float)

        if self.class_prior is not None:
            self.class_log_prior_ = np.log(np.asarray(self.class_prior, dtype=float))
        else:
            self.class_log_prior_ = np.log((counts + self.alpha) / (n + self.alpha * n_classes))

        if self.distribution == "gaussian":
            self.theta_ = np.zeros((n_classes, d))
            self.var_ = np.zeros((n_classes, d))
            global_var = X.var(axis=0) * self.var_smoothing
            for ci, c in enumerate(self.classes_):
                Xc = X[y == c]
                self.theta_[ci] = Xc.mean(axis=0) if len(Xc) else X.mean(axis=0)
                v = Xc.var(axis=0, ddof=0) if len(Xc) > 1 else np.zeros(d)
                self.var_[ci] = v + global_var
        elif self.distribution == "bernoulli":
            self.theta_ = np.zeros((n_classes, d))
            for ci, c in enumerate(self.classes_):
                Xc = X[y == c]
                self.theta_[ci] = (Xc.sum(axis=0) + self.alpha) / (len(Xc) + 2 * self.alpha)
        else:
            self.theta_ = np.zeros((n_classes, d))
            for ci, c in enumerate(self.classes_):
                Xc = X[y == c]
                totals = Xc.sum()
                self.theta_[ci] = (Xc.sum(axis=0) + self.alpha) / (totals + self.alpha * d)

        self.feature_log_prob_ = np.log(np.clip(self.theta_, 1e-300, None)) \
            if self.distribution != "gaussian" else None
        self.class_count_ = counts
        self.n_features_ = d
        return self

    def _joint_log_likelihood(self, X):
        X = _as_2d(X, "X")
        n_classes = len(self.classes_)
        jll = np.tile(self.class_log_prior_, (X.shape[0], 1))
        if self.distribution == "gaussian":
            for ci in range(n_classes):
                var = self.var_[ci]
                diff = X - self.theta_[ci]
                jll[:, ci] += -0.5 * np.sum(np.log(2 * np.pi * var)) - 0.5 * np.sum(diff ** 2 / var, axis=1)
        elif self.distribution == "bernoulli":
            for ci in range(n_classes):
                p = self.theta_[ci]
                jll[:, ci] += np.sum(X * np.log(p) + (1 - X) * np.log(1 - p), axis=1)
        else:
            for ci in range(n_classes):
                lp = self.feature_log_prob_[ci]
                jll[:, ci] += X @ lp
        return jll

    def predict_log_proba(self, X):
        jll = self._joint_log_likelihood(X)
        from stochpylib.bayesian._common import _logsumexp
        norm = _logsumexp(jll, axis=1)
        return jll - norm[:, None]

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        jll = self._joint_log_likelihood(X)
        return self.classes_[np.argmax(jll, axis=1)]

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))

    def __repr__(self):
        return f"NaiveBayes(distribution={self.distribution!r})"


class HierarchicalModel:
    """Two-level normal-normal hierarchy: ``theta_j ~ N(mu, tau^2)``, ``mu ~ N(mu0,
    tau_mu^2)``. Mode A (``sigma=`` known per group, ``y`` = group effects, e.g. the
    eight-schools problem): Gibbs over ``(theta, mu, tau)``. Mode B (``groups=`` labels,
    raw observations, unknown shared ``sigma^2``): adds a conjugate ``sigma^2`` Gibbs step.
    ``tau_prior``: ``"half_cauchy"`` (default, slice-sampled), ``"inv_gamma"`` (conjugate
    Gibbs), or ``"fixed"`` (``tau=`` kwarg, no tau sampling).

    ``likelihood="poisson"`` (counts, ``theta_j`` on the log-rate scale) or ``"binomial"`` (successes
    out of ``n_trials=``, ``theta_j`` on the logit scale) keep the same group hierarchy but sample
    ``(mu, log tau, z)`` (non-centred, ``theta_j = mu + tau z_j``) with NUTS and native autodiff;
    ``groups=`` is required. ``levels=3`` (normal likelihood, raw data with ``groups=`` and
    ``parent=`` mapping each group to a super-group) adds a level ``phi_g ~ N(mu, kappa^2)``,
    ``theta_j ~ N(phi_g(j), tau^2)`` with conjugate Gibbs steps for every mean and variance
    (``tau_prior="fixed"`` keeps ``tau`` at ``tau=``).
    """

    def __init__(self, mu0=0.0, tau_mu=100.0, tau_prior="half_cauchy", tau_scale=5.0,
                 sigma_prior=(1e-2, 1e-2), n_samples=4000, n_warmup=1000, random_state=None,
                 likelihood="normal", levels=2):
        if likelihood not in ("normal", "poisson", "binomial"):
            raise ValueError("likelihood must be 'normal', 'poisson' or 'binomial'")
        if levels not in (2, 3):
            raise ValueError("levels must be 2 or 3")
        if levels == 3 and likelihood != "normal":
            raise ValueError("levels=3 is available for the normal likelihood")
        self.likelihood = likelihood
        self.levels = int(levels)
        self.mu0 = float(mu0)
        self.tau_mu = float(tau_mu)
        self.tau_prior = tau_prior
        self.tau_scale = float(tau_scale)
        self.sigma_prior = sigma_prior
        self.n_samples = int(n_samples)
        self.n_warmup = int(n_warmup)
        self.random_state = random_state

    def _fit_glm(self, y, groups, n_trials, tau):
        from stochpylib.advanced_mcmc import NoUTurnSampler
        if groups is None:
            raise ValueError("the poisson/binomial hierarchy needs groups=")
        y = _as_1d(y, "y")
        groups = np.asarray(groups)
        uniq = np.unique(groups)
        J = len(uniq)
        gi = np.searchsorted(uniq, groups)
        binom = self.likelihood == "binomial"
        if binom:
            if n_trials is None:
                raise ValueError("binomial likelihood needs n_trials=")
            trials = np.broadcast_to(np.asarray(n_trials, dtype=float), y.shape).copy()
        fixed_tau = tau if self.tau_prior == "fixed" else None
        onehot = np.zeros((len(y), J))
        onehot[np.arange(len(y)), gi] = 1.0

        def log_post(w):
            mu, log_tau, z = w[0], w[1], w[2:]
            t = np.exp(log_tau) if fixed_tau is None else fixed_tau
            theta = mu + t * z
            eta = onehot @ theta
            if binom:
                ll = (y * eta - trials * np.logaddexp(0.0, eta)).sum()
            else:
                ll = (y * eta - np.exp(eta)).sum()
            lp = -0.5 * (z * z).sum() - 0.5 * (mu - self.mu0) ** 2 / self.tau_mu ** 2
            if fixed_tau is None:
                lp = lp - np.log(self.tau_scale ** 2 + t * t) + log_tau
            return ll + lp

        w0 = np.zeros(J + 2)
        w0[1] = np.log(max(tau if tau is not None else 0.5, 1e-3))
        nuts = NoUTurnSampler(log_post, n_samples=self.n_samples, n_warmup=self.n_warmup)
        nuts.sample(w0, random_state=self.random_state)
        draws = nuts.get_samples()
        mu = draws[:, 0]
        tau_s = np.exp(draws[:, 1]) if fixed_tau is None else np.full(len(draws), float(fixed_tau))
        theta = mu[:, None] + tau_s[:, None] * draws[:, 2:]
        self.theta_samples_, self.mu_samples_, self.tau_samples_ = theta, mu, tau_s
        self.sigma_samples_ = None
        self.theta_mean_ = theta.mean(axis=0)
        self.theta_std_ = theta.std(axis=0, ddof=1)
        self.mu_mean_ = float(mu.mean())
        self.tau_mean_ = float(tau_s.mean())
        self.groups_ = uniq
        self.shrinkage_ = None
        self.divergences_ = int(getattr(nuts, "divergences_", 0))
        self._group_of_, self._y_, self._mode_b_ = gi, y, True
        self._trials_ = trials if binom else None
        return self

    def _fit_three_level(self, y, groups, parent, tau, tau_a0, tau_b0):
        rng = _rng(self.random_state)
        if groups is None or parent is None:
            raise ValueError("levels=3 needs groups= (observation -> group) and parent= "
                             "(group -> super-group)")
        y = _as_1d(y, "y")
        uniq = np.unique(groups)
        J = len(uniq)
        gi = np.searchsorted(uniq, np.asarray(groups))
        parent = np.asarray(parent)
        if len(parent) != J:
            raise ValueError("parent must have one entry per group")
        up = np.unique(parent)
        G = len(up)
        pi = np.searchsorted(up, parent)
        counts = np.bincount(gi, minlength=J).astype(float)
        sums = np.bincount(gi, weights=y, minlength=J)
        gcounts = np.bincount(pi, minlength=G).astype(float)
        fixed_tau = tau if self.tau_prior == "fixed" else None
        theta = sums / counts
        phi = np.array([theta[pi == g].mean() for g in range(G)])
        mu = float(phi.mean())
        tau_v = float(fixed_tau) if fixed_tau is not None else float(np.std(theta - phi[pi])) + 1e-3
        kappa = float(np.std(phi)) + 1e-3
        sigma2 = float(np.var(y)) + 1e-3
        a0s, b0s = self.sigma_prior
        n_total = self.n_warmup + self.n_samples
        hist = {k: [] for k in ("theta", "phi", "mu", "tau", "kappa", "sigma2")}
        for it in range(n_total):
            prec = counts / sigma2 + 1.0 / tau_v ** 2
            theta = (sums / sigma2 + phi[pi] / tau_v ** 2) / prec + rng.standard_normal(J) / np.sqrt(prec)
            tsum = np.bincount(pi, weights=theta, minlength=G)
            precp = gcounts / tau_v ** 2 + 1.0 / kappa ** 2
            phi = (tsum / tau_v ** 2 + mu / kappa ** 2) / precp + rng.standard_normal(G) / np.sqrt(precp)
            precm = G / kappa ** 2 + 1.0 / self.tau_mu ** 2
            mu = ((phi.sum() / kappa ** 2 + self.mu0 / self.tau_mu ** 2) / precm
                  + rng.standard_normal() / np.sqrt(precm))
            if fixed_tau is None:
                tau_v = float(np.sqrt((tau_b0 + 0.5 * np.sum((theta - phi[pi]) ** 2))
                                      / rng.gamma(tau_a0 + J / 2.0, 1.0)))
            kappa = float(np.sqrt((tau_b0 + 0.5 * np.sum((phi - mu) ** 2))
                                  / rng.gamma(tau_a0 + G / 2.0, 1.0)))
            sigma2 = float((b0s + 0.5 * np.sum((y - theta[gi]) ** 2))
                           / rng.gamma(a0s + len(y) / 2.0, 1.0))
            if it >= self.n_warmup:
                for key, val in (("theta", theta), ("phi", phi), ("mu", mu), ("tau", tau_v),
                                 ("kappa", kappa), ("sigma2", sigma2)):
                    hist[key].append(np.copy(val))
        self.theta_samples_ = np.array(hist["theta"])
        self.phi_samples_ = np.array(hist["phi"])
        self.mu_samples_ = np.array(hist["mu"])
        self.tau_samples_ = np.array(hist["tau"])
        self.kappa_samples_ = np.array(hist["kappa"])
        self.sigma_samples_ = np.array(hist["sigma2"])
        self.theta_mean_ = self.theta_samples_.mean(axis=0)
        self.theta_std_ = self.theta_samples_.std(axis=0, ddof=1)
        self.mu_mean_ = float(self.mu_samples_.mean())
        self.tau_mean_ = float(self.tau_samples_.mean())
        self.groups_ = uniq
        self.parent_ = pi
        eff = self.sigma_samples_.mean() / counts
        self.shrinkage_ = eff / (eff + self.tau_mean_ ** 2)
        self._group_of_, self._y_, self._mode_b_ = gi, y, True
        return self

    def fit(self, y, sigma=None, groups=None, tau=None, tau_a0=1e-2, tau_b0=1e-2,
            n_trials=None, parent=None):
        from stochpylib.bayesian._common import _slice_step_1d
        if self.likelihood != "normal":
            return self._fit_glm(y, groups, n_trials, tau)
        if self.levels == 3:
            return self._fit_three_level(y, groups, parent, tau, tau_a0, tau_b0)
        rng = _rng(self.random_state)

        if groups is None:
            y = _as_1d(y, "y")
            if sigma is None:
                raise ValueError("mode A (no groups=) requires known sigma= per group")
            sigma = np.broadcast_to(np.asarray(sigma, dtype=float), y.shape).copy()
            J = len(y)
            group_of = np.arange(J)
            counts = np.ones(J)
            ybar = y
            mode_b = False
        else:
            y = _as_1d(y, "y")
            groups = np.asarray(groups)
            uniq = np.unique(groups)
            J = len(uniq)
            group_of = np.searchsorted(uniq, groups)
            counts = np.array([(group_of == j).sum() for j in range(J)], dtype=float)
            ybar = np.array([y[group_of == j].mean() for j in range(J)])
            mode_b = True

        theta = ybar.copy()
        mu = float(np.mean(theta))
        tau_val = float(np.std(theta)) + 1e-3 if tau is None else float(tau)
        sigma2_shared = float(np.var(y)) + 1e-3 if mode_b else None

        n_total = self.n_warmup + self.n_samples
        theta_hist = np.empty((self.n_samples, J))
        mu_hist = np.empty(self.n_samples)
        tau_hist = np.empty(self.n_samples)
        sigma_hist = np.empty(self.n_samples) if mode_b else None

        for it in range(n_total):
            if mode_b:
                sig = np.sqrt(sigma2_shared)
                sigma_j = sig / np.sqrt(counts)
            else:
                sigma_j = sigma
            prec_j = 1.0 / sigma_j ** 2
            prec_theta = prec_j + 1.0 / tau_val ** 2
            mean_theta = (ybar * prec_j + mu / tau_val ** 2) / prec_theta
            theta = mean_theta + rng.standard_normal(J) / np.sqrt(prec_theta)

            prec_mu = J / tau_val ** 2 + 1.0 / self.tau_mu ** 2
            mean_mu = (np.sum(theta) / tau_val ** 2 + self.mu0 / self.tau_mu ** 2) / prec_mu
            mu = mean_mu + rng.standard_normal() / np.sqrt(prec_mu)

            if self.tau_prior == "fixed":
                pass
            elif self.tau_prior == "inv_gamma":
                a_n = tau_a0 + J / 2.0
                b_n = tau_b0 + 0.5 * np.sum((theta - mu) ** 2)
                tau2 = b_n / rng.gamma(a_n, 1.0)
                tau_val = float(np.sqrt(tau2))
            else:
                def log_tau_post(log_t):
                    t = np.exp(log_t)
                    ll = -J * log_t - 0.5 * np.sum((theta - mu) ** 2) / t ** 2
                    lp = -np.log(self.tau_scale ** 2 + t ** 2) + log_t
                    return ll + lp

                log_tau = _slice_step_1d(log_tau_post, np.log(max(tau_val, 1e-6)), w=1.0, rng=rng)
                tau_val = float(np.exp(log_tau))

            if mode_b:
                resid2 = np.sum((y - theta[group_of]) ** 2)
                a0s, b0s = self.sigma_prior
                a_n = a0s + len(y) / 2.0
                b_n = b0s + 0.5 * resid2
                sigma2_shared = float(b_n / rng.gamma(a_n, 1.0))

            if it >= self.n_warmup:
                k = it - self.n_warmup
                theta_hist[k] = theta
                mu_hist[k] = mu
                tau_hist[k] = tau_val
                if mode_b:
                    sigma_hist[k] = sigma2_shared

        self.theta_samples_ = theta_hist
        self.mu_samples_ = mu_hist
        self.tau_samples_ = tau_hist
        self.sigma_samples_ = sigma_hist
        self.theta_mean_ = theta_hist.mean(axis=0)
        self.theta_std_ = theta_hist.std(axis=0, ddof=1)
        self.mu_mean_ = float(mu_hist.mean())
        self.tau_mean_ = float(tau_hist.mean())
        self.groups_ = np.unique(groups) if groups is not None else None
        self._group_of_, self._y_, self._mode_b_ = group_of, y, mode_b
        self._sigma_known_ = None if mode_b else sigma
        if mode_b:
            eff_sigma2 = np.array([self.sigma_samples_.mean() / c for c in counts])
        else:
            eff_sigma2 = sigma ** 2
        self.shrinkage_ = eff_sigma2 / (eff_sigma2 + self.tau_mean_ ** 2)
        return self

    def summary(self):
        from stochpylib.advanced_mcmc import ESS
        out = {}
        for j in range(self.theta_samples_.shape[1]):
            col = self.theta_samples_[:, j]
            ess = float(ESS(col[None, :, None], method="mean"))
            out[f"theta_{j}"] = {"mean": float(col.mean()), "std": float(col.std(ddof=1)),
                                  "ci_95": (float(np.quantile(col, 0.025)), float(np.quantile(col, 0.975))),
                                  "ess": ess}
        out["mu"] = {"mean": self.mu_mean_, "std": float(self.mu_samples_.std(ddof=1))}
        out["tau"] = {"mean": self.tau_mean_, "std": float(self.tau_samples_.std(ddof=1))}
        return out

    def credible_interval(self, level=0.95):
        alpha2 = (1 - level) / 2
        out = [(float(np.quantile(self.theta_samples_[:, j], alpha2)),
                float(np.quantile(self.theta_samples_[:, j], 1 - alpha2)))
               for j in range(self.theta_samples_.shape[1])]
        return out

    def predict_new_group(self, n, random_state=None):
        rng = _rng(random_state)
        idx = rng.integers(0, len(self.mu_samples_), size=n)
        return self.mu_samples_[idx] + self.tau_samples_[idx] * rng.standard_normal(n)

    def pooled_estimate(self):
        return float(self.mu_mean_)

    def pointwise_log_lik(self):
        theta = self.theta_samples_[:, self._group_of_]
        if self.likelihood == "poisson":
            return self._y_[None, :] * theta - np.exp(theta) - special.gammaln(self._y_[None, :] + 1.0)
        if self.likelihood == "binomial":
            y, nt = self._y_[None, :], self._trials_[None, :]
            return (special.gammaln(nt + 1.0) - special.gammaln(y + 1.0) - special.gammaln(nt - y + 1.0)
                    + y * theta - nt * np.logaddexp(0.0, theta))
        if self._mode_b_:
            sig2 = self.sigma_samples_[:, None]
            resid = self._y_[None, :] - theta
            return -0.5 * np.log(2 * np.pi * sig2) - 0.5 * resid ** 2 / sig2
        sig2 = self._sigma_known_[None, :] ** 2
        resid = self._y_[None, :] - theta
        return -0.5 * np.log(2 * np.pi * sig2) - 0.5 * resid ** 2 / sig2

    def __repr__(self):
        return f"HierarchicalModel(J={self.theta_samples_.shape[1] if hasattr(self, 'theta_samples_') else '?'})"


_DISCRETE_FAMILIES = {
    # name: (posterior draw of the per-feature parameter given sum(x) s and count n,
    #        per-feature log-likelihood, sampler, ordering key used to relabel components)
    "poisson": (lambda s, n, rng: rng.gamma(1.0 + s, 1.0 / (1.0 + n)),
                lambda x, th: x * np.log(th) - th - special.gammaln(x + 1.0),
                lambda th, rng: rng.poisson(th)),
    "bernoulli": (lambda s, n, rng: rng.beta(1.0 + s, 1.0 + n - s),
                  lambda x, th: x * np.log(th) + (1.0 - x) * np.log1p(-th),
                  lambda th, rng: (rng.random(th.shape) < th).astype(int)),
    "exponential": (lambda s, n, rng: rng.gamma(1.0 + n, 1.0 / (1.0 + s)),
                    lambda x, th: np.log(th) - th * x,
                    lambda th, rng: rng.exponential(1.0 / th)),
}


def _draw_labels(p, rng):
    """Vectorised categorical draw per row of the (n, K) responsibility matrix."""
    u = rng.random(len(p))
    return np.minimum((np.cumsum(p, axis=1) > u[:, None]).argmax(axis=1), p.shape[1] - 1)


class MixtureModel:
    """Bayesian finite mixture model fit by Gibbs sampling (component parameters and labels
    alternate; the label step is vectorised). ``family="gaussian"``: Normal-Inverse-(Chi-squared/
    Wishart) base measure (1-D uses the NIG conjugate path, multi-D the NIW path);
    ``"poisson"``, ``"bernoulli"`` and ``"exponential"``: independent features per component with
    a Gamma / Beta / Gamma prior on each rate or probability (1-D or ``(n, d)`` data;
    ``means_`` holds the rate/probability, shape ``(K,)`` for 1-D data else ``(K, d)``). An unknown
    ``family`` raises ``ValueError``. ``relabel="order"`` sorts components by their mean's first
    coordinate each draw (a documented mitigation of label switching)."""

    def __init__(self, n_components, family="gaussian", alpha=1.0, n_samples=2000,
                 n_warmup=500, random_state=None, relabel="order"):
        if family != "gaussian" and family not in _DISCRETE_FAMILIES:
            raise ValueError("family must be 'gaussian', 'poisson', 'bernoulli' or 'exponential'")
        self.n_components = int(n_components)
        self.family = family
        self.alpha = float(alpha)
        self.n_samples = int(n_samples)
        self.n_warmup = int(n_warmup)
        self.random_state = random_state
        self.relabel = relabel

    def _fit_discrete(self, X, rng):
        draw, loglik, _ = _DISCRETE_FAMILIES[self.family]
        K = self.n_components
        one_d = np.ndim(X) == 1
        x = np.asarray(X, dtype=float)
        x = x[:, None] if one_d else _as_2d(x, "X")
        n, d = x.shape
        labels = _rng(0).integers(0, K, size=n) if K > 1 else np.zeros(n, dtype=int)
        weight_hist = np.empty((self.n_samples, K))
        param_hist = np.empty((self.n_samples, K, d))
        ll_hist = np.empty((self.n_samples, n))
        for it in range(self.n_warmup + self.n_samples):
            counts = np.bincount(labels, minlength=K)
            pi = rng.dirichlet(self.alpha / K + counts)
            theta = np.empty((K, d))
            for k in range(K):
                sel = labels == k
                theta[k] = draw(x[sel].sum(axis=0), int(sel.sum()), rng)
            theta = np.clip(theta, 1e-300, None) if self.family != "bernoulli" else \
                np.clip(theta, 1e-12, 1.0 - 1e-12)
            log_p = np.log(np.clip(pi, 1e-300, None))[None, :] + np.stack(
                [loglik(x, theta[k][None, :]).sum(axis=1) for k in range(K)], axis=1)
            mx = log_p.max(axis=1, keepdims=True)
            p = np.exp(log_p - mx)
            norm = p.sum(axis=1, keepdims=True)
            labels = _draw_labels(p / norm, rng)
            if it >= self.n_warmup:
                k_idx = it - self.n_warmup
                order = np.argsort(theta[:, 0]) if self.relabel == "order" else np.arange(K)
                weight_hist[k_idx] = pi[order]
                param_hist[k_idx] = theta[order]
                ll_hist[k_idx] = (mx + np.log(norm))[:, 0]
        squeeze = (lambda a: a[..., 0]) if one_d else (lambda a: a)
        self.weights_ = weight_hist.mean(axis=0)
        self.means_ = squeeze(param_hist.mean(axis=0))
        self.covariances_ = None
        self.weight_samples_ = weight_hist
        self.mean_samples_ = squeeze(param_hist)
        self.pointwise_log_lik_ = ll_hist
        self.log_lik_samples_ = ll_hist.sum(axis=1)
        self.labels_ = labels
        self._X_ = x[:, 0] if one_d else x
        self._one_d_ = one_d
        return self

    def _discrete_log_joint(self, X):
        _, loglik, _ = _DISCRETE_FAMILIES[self.family]
        x = np.asarray(X, dtype=float)
        x = x[:, None] if self._one_d_ else _as_2d(x, "X")
        theta = np.asarray(self.means_, dtype=float)
        theta = theta[:, None] if self._one_d_ else theta
        return np.log(np.clip(self.weights_, 1e-300, None))[None, :] + np.stack(
            [loglik(x, theta[k][None, :]).sum(axis=1) for k in range(self.n_components)], axis=1)

    def fit(self, X):
        from stochpylib.statistics import cluster_analysis
        rng = _rng(self.random_state)
        K = self.n_components

        if self.family != "gaussian":
            return self._fit_discrete(X, rng)

        X = _as_2d(X, "X")
        n, d = X.shape
        labels = cluster_analysis(X, K, method="kmeans", random_state=0).labels_ if K > 1 \
            else np.zeros(n, dtype=int)
        m0 = X.mean(axis=0)
        kappa0 = 0.01
        if d == 1:
            a0, b0 = 2.0, float(X.var()) + 1e-6
        else:
            nu0 = d + 2
            Psi0 = np.atleast_2d(np.cov(X, rowvar=False)) * (nu0 - d - 1) + 1e-6 * np.eye(d)

        weight_hist = np.empty((self.n_samples, K))
        mean_hist = np.empty((self.n_samples, K, d))
        cov_hist = np.empty((self.n_samples, K, d, d))
        ll_hist = np.empty((self.n_samples, n))
        means, covs = np.zeros((K, d)), np.array([np.eye(d)] * K)

        for it in range(self.n_warmup + self.n_samples):
            counts = np.array([(labels == k).sum() for k in range(K)])
            pi = rng.dirichlet(self.alpha / K + counts)
            for k in range(K):
                Xk = X[labels == k]
                nk = len(Xk)
                if d == 1:
                    xbar = Xk.mean() if nk else m0[0]
                    kn = kappa0 + nk
                    mn = (kappa0 * m0[0] + nk * xbar) / kn
                    an = a0 + nk / 2.0
                    ss = np.sum((Xk[:, 0] - xbar) ** 2) if nk else 0.0
                    bn = b0 + 0.5 * ss + kappa0 * nk * (xbar - m0[0]) ** 2 / (2 * kn)
                    sigma2 = bn / rng.gamma(an, 1.0)
                    mu = mn + rng.standard_normal() * np.sqrt(sigma2 / kn)
                    means[k] = [mu]
                    covs[k] = np.array([[sigma2]])
                else:
                    xbar = Xk.mean(axis=0) if nk else m0
                    kn = kappa0 + nk
                    mn = (kappa0 * m0 + nk * xbar) / kn
                    nun = nu0 + nk
                    S = (Xk - xbar).T @ (Xk - xbar) if nk else np.zeros((d, d))
                    Psin = Psi0 + S + (kappa0 * nk / kn) * np.outer(xbar - m0, xbar - m0)
                    from stochpylib.distributions import InverseWishart
                    Sigma_k = InverseWishart(nun, Psin).rvs(1, random_state=rng)
                    L = _cholesky_psd(Sigma_k / kn)
                    mu = mn + L @ rng.standard_normal(d)
                    means[k], covs[k] = mu, Sigma_k

            log_p = np.empty((n, K))
            for k in range(K):
                L = _cholesky_psd(covs[k])
                diff = X - means[k]
                y = np.linalg.solve(L, diff.T).T
                logdet = 2 * np.sum(np.log(np.diag(L)))
                log_p[:, k] = np.log(max(pi[k], 1e-300)) - 0.5 * (d * np.log(2 * np.pi) + logdet
                                                                    + np.sum(y ** 2, axis=1))
            log_p -= log_p.max(axis=1, keepdims=True)
            p = np.exp(log_p)
            p /= p.sum(axis=1, keepdims=True)
            labels = _draw_labels(p, rng)

            if it >= self.n_warmup:
                k_idx = it - self.n_warmup
                order = np.argsort(means[:, 0]) if self.relabel == "order" else np.arange(K)
                weight_hist[k_idx] = pi[order]
                mean_hist[k_idx] = means[order]
                cov_hist[k_idx] = covs[order]
                mix_ll = np.empty(n)
                lp2 = np.empty((n, K))
                for kk, k in enumerate(order):
                    L = _cholesky_psd(covs[k])
                    diff = X - means[k]
                    yv = np.linalg.solve(L, diff.T).T
                    logdet = 2 * np.sum(np.log(np.diag(L)))
                    lp2[:, kk] = np.log(max(pi[k], 1e-300)) - 0.5 * (d * np.log(2 * np.pi) + logdet
                                                                       + np.sum(yv ** 2, axis=1))
                m = lp2.max(axis=1)
                mix_ll = m + np.log(np.sum(np.exp(lp2 - m[:, None]), axis=1))
                ll_hist[k_idx] = mix_ll

        self.weights_ = weight_hist.mean(axis=0)
        self.means_ = mean_hist.mean(axis=0)
        self.covariances_ = cov_hist.mean(axis=0)
        self.weight_samples_ = weight_hist
        self.mean_samples_ = mean_hist
        self.log_lik_samples_ = ll_hist.sum(axis=1)
        self.pointwise_log_lik_ = ll_hist
        self.labels_ = labels
        self._X_ = X
        return self

    def predict_proba(self, X):
        if self.covariances_ is None:
            log_p = self._discrete_log_joint(X)
        else:
            X = _as_2d(X, "X")
            n, K = X.shape[0], self.n_components
            log_p = np.empty((n, K))
            for k in range(K):
                d = X.shape[1]
                L = _cholesky_psd(self.covariances_[k])
                diff = X - self.means_[k]
                y = np.linalg.solve(L, diff.T).T
                logdet = 2 * np.sum(np.log(np.diag(L)))
                log_p[:, k] = np.log(max(self.weights_[k], 1e-300)) - 0.5 * (
                    d * np.log(2 * np.pi) + logdet + np.sum(y ** 2, axis=1))
        log_p -= log_p.max(axis=1, keepdims=True)
        p = np.exp(log_p)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def score_samples(self, X):
        from stochpylib.bayesian._common import _logsumexp
        if self.covariances_ is None:
            return _logsumexp(self._discrete_log_joint(X), axis=1)
        X2 = _as_2d(X, "X")
        n, K = X2.shape[0], self.n_components
        log_p = np.empty((n, K))
        for k in range(K):
            d = X2.shape[1]
            L = _cholesky_psd(self.covariances_[k])
            diff = X2 - self.means_[k]
            y = np.linalg.solve(L, diff.T).T
            logdet = 2 * np.sum(np.log(np.diag(L)))
            log_p[:, k] = np.log(max(self.weights_[k], 1e-300)) - 0.5 * (
                d * np.log(2 * np.pi) + logdet + np.sum(y ** 2, axis=1))
        return _logsumexp(log_p, axis=1)

    def sample(self, n=1, random_state=None):
        rng = _rng(random_state)
        z = rng.choice(self.n_components, size=n, p=self.weights_)
        if self.covariances_ is None:
            return _DISCRETE_FAMILIES[self.family][2](np.asarray(self.means_)[z], rng)
        d = self.means_.shape[1]
        out = np.empty((n, d))
        for k in np.unique(z):
            idx = z == k
            L = _cholesky_psd(self.covariances_[k])
            out[idx] = self.means_[k] + rng.standard_normal((idx.sum(), d)) @ L.T
        return out

    def waic(self):
        from stochpylib.bayesian.selection import WAIC
        return WAIC(self.pointwise_log_lik_)

    def loo(self):
        from stochpylib.bayesian.selection import LOO_CV
        return LOO_CV(self.pointwise_log_lik_)

    def __repr__(self):
        return f"MixtureModel(n_components={self.n_components}, family={self.family!r})"


class GaussianQueryResult:
    """Posterior of Gaussian nodes: ``mean``/``cov`` (the mixture's total moments), plus the
    ``components`` as ``(weight, mean, cov)`` triples (one per discrete-parent configuration)."""

    def __init__(self, variables, components):
        self.variables = list(variables)
        self.components = components
        w = np.array([c[0] for c in components])
        means = np.array([c[1] for c in components])
        self.weights = w
        self.mean = w @ means
        diff = means - self.mean
        self.cov = sum(wi * (c[2] + np.outer(di, di)) for wi, c, di in zip(w, components, diff))

    def __repr__(self):
        return f"GaussianQueryResult(variables={self.variables}, mean={np.round(self.mean, 4)})"


class BayesianNetwork:
    """A Bayesian network with exact inference: discrete nodes (CPTs, variable elimination with a
    min-fill order, Dirichlet(alpha)-smoothed MLE fit) and linear-Gaussian nodes
    (``add_node(name, kind="gaussian")`` + :meth:`set_linear_gaussian`; all-Gaussian networks give
    an exact joint multivariate normal, Gaussian nodes with discrete parents give a conditional-
    linear-Gaussian mixture enumerated over the discrete configurations, at most 1e5 of them).
    Discrete nodes may not have Gaussian parents. Query variables may also be evidence."""

    def __init__(self):
        self.nodes = []
        self._states = {}
        self._parents = {}
        self._children = {}
        self._kind = {}
        self._gauss = {}
        self.cpts_ = {}

    def add_node(self, name, states=None, kind="discrete"):
        if name in self._states:
            raise ValueError(f"node {name!r} already exists")
        if kind not in ("discrete", "gaussian"):
            raise ValueError("kind must be 'discrete' or 'gaussian'")
        if kind == "discrete" and states is None:
            raise ValueError("a discrete node needs its states")
        self.nodes.append(name)
        self._kind[name] = kind
        self._states[name] = list(states) if kind == "discrete" else None
        self._parents[name] = []
        self._children[name] = []

    def _dnodes(self):
        return [n for n in self.nodes if self._kind[n] == "discrete"]

    def _gnodes(self):
        return [n for n in self.nodes if self._kind[n] == "gaussian"]

    def add_edge(self, parent, child):
        if parent not in self._states or child not in self._states:
            raise ValueError("both nodes must be added first")
        if self._kind[child] == "discrete" and self._kind[parent] == "gaussian":
            raise ValueError("a discrete node cannot have a Gaussian parent")
        self._parents[child].append(parent)
        self._children[parent].append(child)
        try:
            self.topological_order()
        except ValueError:
            self._parents[child].remove(parent)
            self._children[parent].remove(child)
            raise ValueError(f"adding edge {parent}->{child} creates a cycle")

    def parents(self, node):
        return list(self._parents[node])

    def children(self, node):
        return list(self._children[node])

    def topological_order(self):
        visited, order, temp = set(), [], set()

        def visit(n):
            if n in visited:
                return
            if n in temp:
                raise ValueError("graph has a cycle")
            temp.add(n)
            for p in self._parents[n]:
                visit(p)
            temp.discard(n)
            visited.add(n)
            order.append(n)

        for n in self.nodes:
            visit(n)
        return order

    def markov_blanket(self, node):
        mb = set(self._parents[node])
        for c in self._children[node]:
            mb.add(c)
            mb.update(self._parents[c])
        mb.discard(node)
        return sorted(mb)

    def set_cpt(self, node, table):
        table = np.asarray(table, dtype=float)
        expected_shape = tuple(len(self._states[p]) for p in self._parents[node]) + \
            (len(self._states[node]),)
        if table.shape != expected_shape:
            raise ValueError(f"CPT for {node!r} must have shape {expected_shape}, got {table.shape}")
        if not np.allclose(table.sum(axis=-1), 1.0, atol=1e-6):
            raise ValueError(f"CPT rows for {node!r} must sum to 1")
        self.cpts_[node] = table

    def _state_index(self, node, value):
        return self._states[node].index(value)

    def joint_probability(self, assignment):
        p = 1.0
        for node in self._dnodes():
            table = self.cpts_[node]
            pa_idx = tuple(self._state_index(pa, assignment[pa]) for pa in self._parents[node])
            p *= table[pa_idx + (self._state_index(node, assignment[node]),)]
        return float(p)

    def _factor_for(self, node):
        return (tuple(self._parents[node]) + (node,), self.cpts_[node].copy())

    def _min_fill_order(self, factors, eliminate):
        """Greedy min-fill elimination order over the interaction graph of ``factors``."""
        adj = {v: set() for v in eliminate}
        for vars_, _ in factors:
            for u in vars_:
                adj.setdefault(u, set()).update(w for w in vars_ if w != u)
        remaining, order = list(eliminate), []
        while remaining:
            def cost(v):
                nb = [u for u in adj[v] if u in adj]
                fill = sum(1 for i, x in enumerate(nb) for y in nb[i + 1:] if y not in adj[x])
                return (fill, len(nb), self.nodes.index(v))

            v = min(remaining, key=cost)
            order.append(v)
            remaining.remove(v)
            nb = [u for u in adj[v] if u != v]
            for x in nb:
                adj[x].update(y for y in nb if y != x)
                adj[x].discard(v)
            del adj[v]
        return order

    def query(self, variables, evidence=None):
        evidence = dict(evidence or {})
        variables = list(variables)
        if any(self._kind[v] == "gaussian" for v in variables):
            raise ValueError("use query_gaussian for Gaussian variables")
        if any(self._kind[k] == "gaussian" for k in evidence):
            return self._discrete_given_gaussian_evidence(variables, evidence)
        free = [v for v in variables if v not in evidence]
        factors = [self._factor_for(n) for n in self._dnodes()]
        restricted = []
        for vars_, table in factors:
            for ev_var, ev_val in evidence.items():
                if ev_var in vars_:
                    axis = vars_.index(ev_var)
                    idx = self._state_index(ev_var, ev_val)
                    table = np.take(table, idx, axis=axis)
                    vars_ = tuple(v for v in vars_ if v != ev_var)
            restricted.append((vars_, table))

        elim = [n for n in self._dnodes() if n not in free and n not in evidence]
        for var in self._min_fill_order(restricted, elim):
            involved = [(v, t) for v, t in restricted if var in v]
            rest = [(v, t) for v, t in restricted if var not in v]
            if not involved:
                continue
            merged_vars = []
            for v, _ in involved:
                for name in v:
                    if name not in merged_vars:
                        merged_vars.append(name)
            merged = None
            for v, t in involved:
                shape = [len(self._states[name]) if name in v else 1 for name in merged_vars]
                t_full = np.reshape(np.transpose(t, [v.index(name) for name in merged_vars if name in v]), shape)
                merged = t_full if merged is None else merged * t_full
            sum_axis = merged_vars.index(var)
            new_table = np.sum(merged, axis=sum_axis)
            new_vars = tuple(name for name in merged_vars if name != var)
            restricted = rest + [(new_vars, new_table)]

        merged_vars = []
        for v, _ in restricted:
            for name in v:
                if name not in merged_vars:
                    merged_vars.append(name)
        merged = None
        for v, t in restricted:
            shape = [len(self._states[name]) if name in v else 1 for name in merged_vars]
            t_full = np.reshape(np.transpose(t, [v.index(name) for name in merged_vars if name in v]), shape)
            merged = t_full if merged is None else merged * t_full
        if free:
            order = [merged_vars.index(v) for v in free]
            table = np.transpose(merged, order + [i for i in range(len(merged_vars)) if i not in order])
            table = table.reshape([len(self._states[v]) for v in free])
            table = table / table.sum()
        else:
            table = np.ones(())
        full = np.zeros([len(self._states[v]) for v in variables])
        index = tuple(self._state_index(v, evidence[v]) if v in evidence else slice(None)
                      for v in variables)
        full[index] = table
        return _CPTResult(full, [self._states[v] for v in variables])

    def set_linear_gaussian(self, node, intercept=0.0, coefs=None, sigma=1.0):
        """Linear-Gaussian CPD ``x = intercept + sum_j coefs[j] * parent_j + N(0, sigma^2)``
        over the node's Gaussian parents. For a node with discrete parents each of
        ``intercept``/``coefs[j]``/``sigma`` may be a dict keyed by the tuple of discrete-parent
        states (in parent order) instead of a scalar."""
        if self._kind[node] != "gaussian":
            raise ValueError(f"{node!r} is not a Gaussian node")
        coefs = dict(coefs or {})
        gpar = [p for p in self._parents[node] if self._kind[p] == "gaussian"]
        if set(coefs) - set(gpar):
            raise ValueError("coefs must be keyed by the node's Gaussian parents")
        self._gauss[node] = {"intercept": intercept, "coefs": coefs, "sigma": sigma}

    def _gparam(self, node, key, cfg, parent=None):
        spec = self._gauss[node]
        val = spec["coefs"].get(parent, 0.0) if key == "coefs" else spec[key]
        if isinstance(val, dict):
            return float(val[cfg])
        return float(val)

    def _discrete_configs(self, evidence):
        free = [n for n in self._dnodes() if n not in evidence]
        total = int(np.prod([len(self._states[n]) for n in free])) if free else 1
        if total > 100_000:
            raise ValueError("more than 1e5 discrete configurations to enumerate")
        return free, total

    def _joint_gaussian(self, cfg_map):
        """Mean/covariance of all Gaussian nodes under a fixed discrete configuration."""
        gn = [n for n in self.topological_order() if self._kind[n] == "gaussian"]
        k = len(gn)
        pos = {n: i for i, n in enumerate(gn)}
        B = np.zeros((k, k))
        a = np.zeros(k)
        sig = np.zeros(k)
        for n in gn:
            if n not in self._gauss:
                raise ValueError(f"set_linear_gaussian was not called for {n!r}")
            dpar = tuple(cfg_map[p] for p in self._parents[n] if self._kind[p] == "discrete")
            a[pos[n]] = self._gparam(n, "intercept", dpar)
            sig[pos[n]] = self._gparam(n, "sigma", dpar)
            for pnode in self._parents[n]:
                if self._kind[pnode] == "gaussian":
                    B[pos[n], pos[pnode]] = self._gparam(n, "coefs", dpar, pnode)
        inv = np.linalg.inv(np.eye(k) - B)
        mean = inv @ a
        cov = inv @ np.diag(sig ** 2) @ inv.T
        return gn, mean, 0.5 * (cov + cov.T)

    def _gaussian_components(self, evidence):
        """Per discrete configuration: (log weight, gaussian nodes, mean, cov) with the continuous
        evidence's marginal likelihood folded into the weight."""
        free, _ = self._discrete_configs(evidence)
        gev = {k: float(v) for k, v in evidence.items() if self._kind[k] == "gaussian"}
        dev = {k: v for k, v in evidence.items() if self._kind[k] == "discrete"}
        out = []
        import itertools
        for combo in itertools.product(*[self._states[n] for n in free]):
            cfg = dict(dev)
            cfg.update(zip(free, combo))
            log_prior = 0.0
            for n in self._dnodes():
                pa_idx = tuple(self._state_index(pa, cfg[pa]) for pa in self._parents[n])
                log_prior += np.log(max(self.cpts_[n][pa_idx + (self._state_index(n, cfg[n]),)], 1e-300))
            gn, mean, cov = self._joint_gaussian(cfg) if self._gnodes() else ([], np.zeros(0), np.zeros((0, 0)))
            ev_idx = [gn.index(k) for k in gev]
            logw = log_prior
            if ev_idx:
                y = np.array([gev[k] for k in gev])
                S = cov[np.ix_(ev_idx, ev_idx)]
                diff = y - mean[ev_idx]
                _, ld = np.linalg.slogdet(S)
                logw += -0.5 * (len(y) * np.log(2 * np.pi) + ld + diff @ np.linalg.solve(S, diff))
            out.append((logw, cfg, gn, mean, cov, ev_idx, gev))
        return out

    def query_gaussian(self, variables, evidence=None):
        """Exact posterior of Gaussian ``variables`` given ``evidence`` (Gaussian values and/or
        discrete states): a :class:`GaussianQueryResult` (a single component for an all-Gaussian
        network or when every discrete parent is observed)."""
        evidence = dict(evidence or {})
        variables = list(variables)
        if any(self._kind[v] != "gaussian" for v in variables):
            raise ValueError("query_gaussian takes Gaussian variables")
        comps = self._gaussian_components(evidence)
        logw = np.array([c[0] for c in comps])
        w = np.exp(logw - logw.max())
        w /= w.sum()
        parts = []
        for wi, (_, cfg, gn, mean, cov, ev_idx, gev) in zip(w, comps):
            q_idx = [gn.index(v) for v in variables]
            if ev_idx:
                y = np.array([gev[k] for k in gev])
                S = cov[np.ix_(ev_idx, ev_idx)]
                K = cov[np.ix_(q_idx, ev_idx)] @ np.linalg.inv(S)
                m = mean[q_idx] + K @ (y - mean[ev_idx])
                C = cov[np.ix_(q_idx, q_idx)] - K @ cov[np.ix_(ev_idx, q_idx)]
            else:
                m, C = mean[q_idx], cov[np.ix_(q_idx, q_idx)]
            parts.append((float(wi), m, 0.5 * (C + C.T)))
        return GaussianQueryResult(variables, parts)

    def _discrete_given_gaussian_evidence(self, variables, evidence):
        comps = self._gaussian_components(evidence)
        dvars = [v for v in variables]
        shape = [len(self._states[v]) for v in dvars]
        table = np.zeros(shape)
        for logw, cfg, *_ in comps:
            table[tuple(self._state_index(v, cfg[v]) for v in dvars)] += np.exp(logw)
        table = table / table.sum()
        return _CPTResult(table, [self._states[v] for v in dvars])

    def sample_gaussian(self, n, random_state=None):
        """Ancestral samples of a mixed network as a dict ``{node: array of length n}``."""
        rng = _rng(random_state)
        out = {}
        for node in self.topological_order():
            if self._kind[node] == "discrete":
                table = self.cpts_[node]
                idx = np.empty(n, dtype=int)
                pa = self._parents[node]
                for i in range(n):
                    row = table[tuple(self._state_index(p, out[p][i]) for p in pa)]
                    idx[i] = rng.choice(len(row), p=row)
                out[node] = np.array([self._states[node][j] for j in idx], dtype=object)
            else:
                vals = np.empty(n)
                dpar = [p for p in self._parents[node] if self._kind[p] == "discrete"]
                for i in range(n):
                    cfg = tuple(out[p][i] for p in dpar)
                    mu = self._gparam(node, "intercept", cfg)
                    for p in self._parents[node]:
                        if self._kind[p] == "gaussian":
                            mu += self._gparam(node, "coefs", cfg, p) * out[p][i]
                    vals[i] = mu + self._gparam(node, "sigma", cfg) * rng.standard_normal()
                out[node] = vals
        return out

    def map_query(self, variables, evidence=None):
        table = self.query(variables, evidence)
        idx = np.unravel_index(np.argmax(table), table.shape)
        return {v: self._states[v][i] for v, i in zip(variables, idx)}

    def sample(self, n, random_state=None):
        rng = _rng(random_state)
        if self._gnodes():
            raise ValueError("sample() is for discrete networks; use sample_gaussian()")
        order = self.topological_order()
        col = {node: i for i, node in enumerate(self.nodes)}
        assign_idx = np.empty((n, len(self.nodes)), dtype=int)
        for node in order:
            table = self.cpts_[node]
            pa = self._parents[node]
            if not pa:
                p = table
                assign_idx[:, col[node]] = rng.choice(len(self._states[node]), size=n, p=p)
            else:
                pa_cols = [col[p] for p in pa]
                for i in range(n):
                    idx = tuple(assign_idx[i, c] for c in pa_cols)
                    p = table[idx]
                    assign_idx[i, col[node]] = rng.choice(len(self._states[node]), p=p)
        return assign_idx

    def fit(self, data, alpha=1.0, nodes=None):
        data = np.asarray(data, dtype=int)
        nodes = nodes or self.nodes
        col = {node: i for i, node in enumerate(nodes)}
        for node in self._dnodes():
            pa = self._parents[node]
            r = len(self._states[node])
            pa_sizes = [len(self._states[p]) for p in pa]
            q = int(np.prod(pa_sizes)) if pa_sizes else 1
            counts = np.zeros(tuple(pa_sizes) + (r,))
            node_col = col[node]
            pa_cols = [col[p] for p in pa]
            for row in data:
                idx = tuple(row[c] for c in pa_cols) + (row[node_col],)
                counts[idx] += 1
            table = (counts + alpha / (q * r)) / (counts.sum(axis=-1, keepdims=True) + alpha / q)
            self.cpts_[node] = table
        return self

    def log_likelihood(self, data):
        data = np.asarray(data, dtype=int)
        col = {node: i for i, node in enumerate(self.nodes)}
        total = 0.0
        for row in data:
            p = 1.0
            for node in self._dnodes():
                pa = self._parents[node]
                pa_idx = tuple(row[col[p_]] for p_ in pa)
                p *= self.cpts_[node][pa_idx + (row[col[node]],)]
            total += np.log(max(p, 1e-300))
        return float(total)

    def log_marginal_likelihood(self, data, alpha=1.0):
        """BDeu score: sum over nodes of the Dirichlet-multinomial marginal likelihood
        for that node's local CPT, integrating out the CPT parameters."""
        from stochpylib.bayesian._common import _log_multibeta
        data = np.asarray(data, dtype=int)
        col = {node: i for i, node in enumerate(self.nodes)}
        total = 0.0
        for node in self._dnodes():
            pa = self._parents[node]
            r = len(self._states[node])
            pa_sizes = [len(self._states[p]) for p in pa]
            q = int(np.prod(pa_sizes)) if pa_sizes else 1
            counts = np.zeros(tuple(pa_sizes) + (r,))
            node_col = col[node]
            pa_cols = [col[p] for p in pa]
            for row in data:
                idx = tuple(row[c] for c in pa_cols) + (row[node_col],)
                counts[idx] += 1
            counts_flat = counts.reshape(q, r)
            for j in range(q):
                a_j = np.full(r, alpha / (q * r))
                total += _log_multibeta(a_j + counts_flat[j]) - _log_multibeta(a_j)
        return float(total)

    def __repr__(self):
        return f"BayesianNetwork(nodes={self.nodes})"


class _CPTResult(np.ndarray):
    """A probability table over named discrete variables (thin ndarray subclass so
    ``query()`` results can be indexed like a plain array but still remember the state
    labels via ``.states``)."""

    def __new__(cls, array, states):
        obj = np.asarray(array, dtype=float).view(cls)
        obj.states = states
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.states = getattr(obj, "states", None)


class DirichletProcess:
    """A Dirichlet process ``DP(alpha, base)`` -- stick-breaking, the Chinese restaurant
    process, and (via ``fit``) a collapsed Gibbs (Neal 2000, Algorithm 3) DP mixture whose
    cluster sufficient statistics are updated incrementally as points move. ``family``:
    ``"gaussian"`` (conjugate Normal-Inverse-Gamma/-Wishart base measure), ``"poisson"``
    (Gamma(1, 1) rate prior, negative-binomial predictive), ``"bernoulli"`` (Beta(1, 1), Beta-
    Bernoulli predictive) or ``"exponential"`` (Gamma(1, 1) rate); the discrete/positive families
    treat the columns of ``X`` as independent features. An unknown ``family`` raises."""

    def __init__(self, alpha=1.0, base=None, truncation=100, family="gaussian"):
        if family not in ("gaussian", "poisson", "bernoulli", "exponential"):
            raise ValueError("family must be 'gaussian', 'poisson', 'bernoulli' or 'exponential'")
        self.family = family
        self.alpha = float(alpha)
        from stochpylib.distributions import Normal
        self.base = base if base is not None else Normal(0.0, 1.0)
        self.truncation = int(truncation)

    def stick_breaking(self, random_state=None, n_atoms=None):
        rng = _rng(random_state)
        K = n_atoms or self.truncation
        beta = rng.beta(1.0, self.alpha, size=K)
        remaining = np.cumprod(np.concatenate([[1.0], 1 - beta[:-1]]))
        weights = beta * remaining
        weights[-1] += max(0.0, 1.0 - weights.sum())
        atoms = np.atleast_1d(self.base.rvs(K, random_state=rng))
        return weights, atoms

    def crp(self, n, random_state=None):
        rng = _rng(random_state)
        labels = np.zeros(n, dtype=int)
        counts = [1]
        labels[0] = 0
        for i in range(1, n):
            probs = np.array(counts + [self.alpha], dtype=float)
            probs /= probs.sum()
            k = rng.choice(len(probs), p=probs)
            if k == len(counts):
                counts.append(1)
            else:
                counts[k] += 1
            labels[i] = k
        return labels

    def expected_clusters(self, n):
        return float(np.sum(self.alpha / (self.alpha + np.arange(n))))

    def sample_prior(self, n, random_state=None):
        rng = _rng(random_state)
        labels = self.crp(n, random_state=rng)
        K = labels.max() + 1
        atoms = np.atleast_1d(self.base.rvs(K, random_state=rng))
        return atoms[labels], labels

    def fit(self, X, n_samples=1000, n_warmup=500, learn_alpha=False, alpha_prior=(1.0, 1.0),
            random_state=None):
        rng = _rng(random_state)
        X = np.asarray(X, dtype=float)
        d = 1 if X.ndim == 1 else X.shape[1]
        X2 = X[:, None] if X.ndim == 1 else X
        n = X2.shape[0]
        m0 = X2.mean(axis=0)
        kappa0 = 0.01
        if d == 1:
            a0, b0 = 2.0, float(X2.var()) + 1e-6
        else:
            nu0 = d + 2
            Psi0 = np.atleast_2d(np.cov(X2, rowvar=False)) * (nu0 - d - 1) + 1e-6 * np.eye(d)

        labels = np.zeros(n, dtype=int)
        alpha = self.alpha
        label_hist = np.empty((n_samples, n), dtype=int)
        k_hist = np.empty(n_samples, dtype=int)
        alpha_hist = np.empty(n_samples) if learn_alpha else None
        family = self.family

        def marginal_logpdf(x, st):
            """log p(x | cluster with sufficient statistics ``st`` = (count, sum, sum of squares)),
            integrating out the cluster parameters under the conjugate base measure."""
            nk, sx, sxx = st
            if family == "poisson":
                a, b = 1.0 + sx, 1.0 + nk
                return float(np.sum(special.gammaln(a + x) - special.gammaln(a)
                                    - special.gammaln(x + 1.0) + a * np.log(b / (b + 1.0))
                                    - x * np.log(b + 1.0)))
            if family == "bernoulli":
                p1 = (1.0 + sx) / (2.0 + nk)
                return float(np.sum(x * np.log(p1) + (1.0 - x) * np.log1p(-p1)))
            if family == "exponential":
                a, b = 1.0 + nk, 1.0 + sx
                return float(np.sum(np.log(a) + a * np.log(b) - (a + 1.0) * np.log(b + x)))
            xbar = sx / nk if nk else m0
            kn = kappa0 + nk
            mn = (kappa0 * m0 + sx) / kn
            if d == 1:
                x0 = float(x[0]) if np.ndim(x) else float(x)
                an = a0 + nk / 2.0
                ss = float(sxx[0, 0] - nk * xbar[0] ** 2) if nk else 0.0
                bn = b0 + 0.5 * ss + kappa0 * nk * (xbar[0] - m0[0]) ** 2 / (2 * kn)
                t_dist = _LocScaleT(2 * an, mn[0], float(np.sqrt(bn * (kn + 1) / (an * kn))))
                return float(np.log(max(float(t_dist.pdf(x0)), 1e-300)))
            nun = nu0 + nk
            S = sxx - nk * np.outer(xbar, xbar) if nk else np.zeros((d, d))
            Psin = Psi0 + S + (kappa0 * nk / kn) * np.outer(xbar - m0, xbar - m0)
            from stochpylib.distributions import MultivariateT
            df = nun - d + 1
            shape = Psin * (kn + 1) / (kn * df)
            mt = MultivariateT(df, mn, 0.5 * (shape + shape.T))
            return float(np.log(max(float(mt.pdf(x)), 1e-300)))

        empty = (0, np.zeros(d), np.zeros((d, d)))
        stats = {0: [n, X2.sum(axis=0), X2.T @ X2]}
        for it in range(n_warmup + n_samples):
            for i in range(n):
                xi = X2[i]
                old = labels[i]
                st = stats[old]
                st[0] -= 1
                st[1] = st[1] - xi
                st[2] = st[2] - np.outer(xi, xi)
                if st[0] == 0:
                    del stats[old]
                cand = list(stats)
                logw = np.array([np.log(stats[k][0]) + marginal_logpdf(xi, stats[k]) for k in cand]
                                + [np.log(alpha) + marginal_logpdf(xi, empty)])
                logw -= logw.max()
                w = np.exp(logw)
                w /= w.sum()
                choice = rng.choice(len(w), p=w)
                if choice == len(cand):
                    new_k = 0
                    while new_k in stats:
                        new_k += 1
                    stats[new_k] = [0, np.zeros(d), np.zeros((d, d))]
                    choice_k = new_k
                else:
                    choice_k = cand[choice]
                st = stats[choice_k]
                st[0] += 1
                st[1] = st[1] + xi
                st[2] = st[2] + np.outer(xi, xi)
                labels[i] = choice_k

            if learn_alpha:
                K = len(np.unique(labels))
                eta = rng.beta(alpha + 1, n)
                a_pr, b_pr = alpha_prior
                pi_mix = (a_pr + K - 1) / (a_pr + K - 1 + n * (b_pr - np.log(eta)))
                if rng.uniform() < pi_mix:
                    alpha = rng.gamma(a_pr + K, 1.0 / (b_pr - np.log(eta)))
                else:
                    alpha = rng.gamma(a_pr + K - 1, 1.0 / (b_pr - np.log(eta)))

            if it >= n_warmup:
                k_idx = it - n_warmup
                remap, next_id = {}, 0
                relabeled = np.empty(n, dtype=int)
                for i in range(n):
                    if labels[i] not in remap:
                        remap[labels[i]] = next_id
                        next_id += 1
                    relabeled[i] = remap[labels[i]]
                label_hist[k_idx] = relabeled
                k_hist[k_idx] = next_id
                if learn_alpha:
                    alpha_hist[k_idx] = alpha

        self.label_samples_ = label_hist
        self.n_clusters_samples_ = k_hist
        self.n_clusters_ = int(np.bincount(k_hist).argmax())
        self.labels_ = label_hist[-1]
        self.alpha_samples_ = alpha_hist
        co_occur = np.zeros((n, n))
        for row in label_hist:
            co_occur += (row[:, None] == row[None, :])
        co_occur /= len(label_hist)
        self._co_matrix_ = co_occur

        Kf = self.labels_.max() + 1
        means = np.empty((Kf, d))
        for k in range(Kf):
            members = X2[self.labels_ == k]
            means[k] = members.mean(axis=0) if len(members) else m0
        self.cluster_means_ = means if d > 1 else means[:, 0]
        self._X_, self._d_ = X2, d
        return self

    def co_clustering_matrix(self):
        return self._co_matrix_

    def predict(self, X_new):
        X_new = np.atleast_1d(np.asarray(X_new, dtype=float))
        if self._d_ == 1 and X_new.ndim == 1:
            X_new = X_new[:, None]
        out = []
        for x in X_new:
            best_k, best_d = None, np.inf
            for k in range(self.labels_.max() + 1):
                dist = np.sum((self.cluster_means_[k] - x) ** 2) if self._d_ > 1 else \
                    (self.cluster_means_[k] - x[0]) ** 2
                if dist < best_d:
                    best_d, best_k = dist, k
            out.append(best_k)
        return np.array(out)

    def predictive_density(self, x_grid):
        if self._d_ != 1:
            raise NotImplementedError("predictive_density is only available for 1-D data")
        x_grid = np.asarray(x_grid, dtype=float)
        dens = np.zeros_like(x_grid)
        S = min(len(self.label_samples_), 200)
        for s in range(S):
            labels = self.label_samples_[-(s + 1)]
            K = labels.max() + 1
            for k in range(K):
                members = self._X_[labels == k, 0]
                w = len(members) / len(labels)
                mu, sd = members.mean(), max(members.std(), 1e-2)
                dens += w * np.exp(-0.5 * ((x_grid - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
        return dens / S

    def __repr__(self):
        return f"DirichletProcess(alpha={self.alpha}, truncation={self.truncation})"

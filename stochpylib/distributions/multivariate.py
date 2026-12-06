"""Multivariate distributions, implemented from scratch on top of
:mod:`stochpylib.distributions._base`. See ``MultivariateDistribution`` for the shared
``NotImplementedError`` convention on ``ppf``/``skewness``/``kurtosis``/``ks_test``.
"""

import numpy as np
from scipy import special
from stochpylib._lazy import integrate

from stochpylib.distributions._base import MultivariateDistribution, _ks_from_cdf
from stochpylib._rng import as_generator as _rng


class MultivariateNormal(MultivariateDistribution):
    def __init__(self, mean, cov):
        self.mean_vec = np.asarray(mean, dtype=float)
        self.cov_matrix = np.asarray(cov, dtype=float)
        self.k = len(self.mean_vec)
        self._L = np.linalg.cholesky(self.cov_matrix)

    def pdf(self, x):
        x = np.asarray(x, dtype=float)
        diff = x - self.mean_vec
        inv = np.linalg.inv(self.cov_matrix)
        det = np.linalg.det(self.cov_matrix)
        exponent = -0.5 * diff @ inv @ diff
        return float(np.exp(exponent) / np.sqrt((2 * np.pi) ** self.k * det))

    def mean(self):
        return self.mean_vec

    def var(self):
        return self.cov_matrix

    def rvs(self, size=1, random_state=None):
        rng = _rng(random_state)
        n = size if isinstance(size, int) else int(np.prod(size))
        z = rng.normal(size=(n, self.k))
        out = self.mean_vec + z @ self._L.T
        return out[0] if size == 1 else out

    def entropy(self):
        det = np.linalg.det(self.cov_matrix)
        return 0.5 * np.log((2 * np.pi * np.e) ** self.k * det)

    def mgf(self, t):
        t, single = self._batch(t, 1)
        out = np.exp(t @ self.mean_vec + 0.5 * np.einsum("mi,ij,mj->m", t, self.cov_matrix, t))
        return float(out[0]) if single else out

    def cf(self, t):
        t, single = self._batch(t, 1)
        out = np.exp(1j * (t @ self.mean_vec)
                     - 0.5 * np.einsum("mi,ij,mj->m", t, self.cov_matrix, t))
        return complex(out[0]) if single else out

    def skewness(self):
        return np.zeros(self.k)

    def kurtosis(self):
        return np.zeros(self.k)

    def ks_test(self, data):
        """Radial KS test: squared Mahalanobis distances against ``Chi2(k)``."""
        from stochpylib.distributions.continuous import Chi2
        x = np.atleast_2d(np.asarray(data, dtype=float)) - self.mean_vec
        d2 = np.sort(np.einsum("ni,ij,nj->n", x, np.linalg.inv(self.cov_matrix), x))
        ref = Chi2(self.k)
        return _ks_from_cdf(np.array([ref.cdf(v) for v in d2]))

    @classmethod
    def fit(cls, data):
        data = np.asarray(data, dtype=float)
        return cls(np.mean(data, axis=0), np.cov(data, rowvar=False))


class Dirichlet(MultivariateDistribution):
    def __init__(self, alpha):
        self.alpha = np.asarray(alpha, dtype=float)
        if np.any(self.alpha <= 0):
            raise ValueError("all alpha must be > 0")

    def pdf(self, x):
        x = np.asarray(x, dtype=float)
        a = self.alpha
        B = np.prod(special.gamma(a)) / special.gamma(np.sum(a))
        return float(np.prod(x ** (a - 1)) / B)

    def mean(self):
        return self.alpha / np.sum(self.alpha)

    def var(self):
        a0 = np.sum(self.alpha)
        a = self.alpha
        cov = -np.outer(a, a) / (a0**2 * (a0 + 1))
        np.fill_diagonal(cov, a * (a0 - a) / (a0**2 * (a0 + 1)))
        return cov

    def rvs(self, size=1, random_state=None):
        rng = _rng(random_state)
        return rng.dirichlet(self.alpha, size=size)

    def entropy(self):
        a = self.alpha
        a0 = np.sum(a)
        log_B = np.sum(special.gammaln(a)) - special.gammaln(a0)
        return float(
            log_B
            + (a0 - len(a)) * special.digamma(a0)
            - np.sum((a - 1) * special.digamma(a))
        )

    def _marginals(self):
        from stochpylib.distributions.continuous import Beta
        a0 = float(np.sum(self.alpha))
        return [Beta(float(a), a0 - float(a)) for a in self.alpha]

    def skewness(self):
        return np.array([m.skewness() for m in self._marginals()])

    def kurtosis(self):
        return np.array([m.kurtosis() for m in self._marginals()])

    def ks_test(self, data):
        """Bonferroni KS over the ``Beta(alpha_i, alpha_0 - alpha_i)`` marginals."""
        return self._bonferroni_ks(data, [m.cdf for m in self._marginals()])

    def _series(self, t, dtype, n_terms=4000):
        """``sum_n h_n / (alpha_0)_n`` with ``h`` the convolution of the coordinate series
        ``(alpha_i)_k t_i^k / k!`` (the confluent Lauricella function). Each ``t_i`` is rescaled by
        ``m = max |t_i|`` so the convolution stays bounded, and ``m^n / (alpha_0)_n`` is applied in
        log space; the truncation (4000 terms) is exact to double precision for ``|t| <~ 100``."""
        t = np.asarray(t, dtype=dtype)
        a = self.alpha
        a0 = float(a.sum())
        n_terms = int(n_terms)
        k = np.arange(n_terms)
        m = float(np.max(np.abs(t)))
        if m == 0.0:
            return dtype(1.0)
        h = None
        for ai, ti in zip(a, t):
            log_poch = special.gammaln(ai + k) - special.gammaln(ai)
            log_fact = special.gammaln(k + 1.0)
            if ti == 0:
                term = np.zeros(n_terms, dtype=dtype)
                term[0] = 1.0
            else:
                mag = np.exp(log_poch - log_fact + k * np.log(abs(ti) / m))
                phase = ti / abs(ti)
                term = mag * (phase ** k) if dtype == complex else mag * np.where(
                    (phase < 0) & (k % 2 == 1), -1.0, 1.0)
            h = term if h is None else np.convolve(h, term)[:n_terms]
        log_w = k * np.log(m) - (special.gammaln(a0 + k) - special.gammaln(a0))
        total = np.sum(h * np.exp(log_w))
        return complex(total) if dtype == complex else float(total)

    def mgf(self, t):
        t, single = self._batch(t, 1)
        out = np.array([self._series(ti, float) for ti in t])
        return float(out[0]) if single else out

    def cf(self, t):
        t, single = self._batch(t, 1)
        out = np.array([self._series(1j * np.asarray(ti, dtype=float), complex) for ti in t])
        return complex(out[0]) if single else out

    @classmethod
    def fit(cls, data):
        data = np.asarray(data, dtype=float)
        m = np.mean(data, axis=0)
        v = np.mean(np.var(data, axis=0))
        a0 = np.mean(m * (1 - m)) / v - 1 if v > 0 else 1.0
        a0 = max(a0, 1e-3)
        return cls(m * a0)


class Wishart(MultivariateDistribution):
    """Wishart(df, scale). ``var()`` returns the per-entry variance matrix
    ``Var(W_ij) = df * (scale_ij^2 + scale_ii * scale_jj)`` — a documented simplification, not
    the full 4-index covariance tensor (which is not represented as a 2D array)."""

    def __init__(self, df, scale):
        self.df = float(df)
        self.scale = np.asarray(scale, dtype=float)
        self.p = self.scale.shape[0]

    def pdf(self, x):
        x = np.asarray(x, dtype=float)
        n, V, p = self.df, self.scale, self.p
        Vinv = np.linalg.inv(V)
        detV, detX = np.linalg.det(V), np.linalg.det(x)
        log_pdf = (
            ((n - p - 1) / 2) * np.log(detX)
            - 0.5 * np.trace(Vinv @ x)
            - (n * p / 2) * np.log(2)
            - (n / 2) * np.log(detV)
            - special.multigammaln(n / 2, p)
        )
        return float(np.exp(log_pdf))

    def mean(self):
        return self.df * self.scale

    def var(self):
        V, n = self.scale, self.df
        diag = np.diag(V)
        return n * (V**2 + np.outer(diag, diag))

    def entropy(self):
        n, p = self.df, self.p
        _, logdet = np.linalg.slogdet(self.scale)
        psi = np.sum(special.digamma((n - np.arange(p)) / 2.0))
        return float(0.5 * (p + 1) * logdet + 0.5 * p * (p + 1) * np.log(2.0)
                     + special.multigammaln(n / 2.0, p) - 0.5 * (n - p - 1) * psi + 0.5 * n * p)

    def _sym_eig(self, T):
        L = np.linalg.cholesky(self.scale)
        return np.linalg.eigvalsh(L.T @ T @ L)

    def mgf(self, T):
        """``E exp(tr(T W)) = det(I - 2 scale T)^(-df/2)``; ``+inf`` outside the domain of
        convergence (``I - 2 scale T`` not positive definite)."""
        T, single = self._batch(T, 2)
        out = np.empty(len(T))
        for i, Ti in enumerate(T):
            lam = self._sym_eig(0.5 * (Ti + Ti.T))
            out[i] = np.inf if np.any(1.0 - 2.0 * lam <= 0) else float(
                np.prod(1.0 - 2.0 * lam) ** (-self.df / 2.0))
        return float(out[0]) if single else out

    def cf(self, T):
        """``E exp(i tr(T W)) = det(I - 2i scale T)^(-df/2)`` (principal branch per eigenvalue)."""
        T, single = self._batch(T, 2)
        out = np.empty(len(T), dtype=complex)
        for i, Ti in enumerate(T):
            lam = self._sym_eig(0.5 * (Ti + Ti.T))
            out[i] = np.prod((1.0 - 2j * lam) ** (-self.df / 2.0))
        return complex(out[0]) if single else out

    def rvs(self, size=1, random_state=None):
        rng = _rng(random_state)
        n = size if isinstance(size, int) else int(np.prod(size))
        out = np.empty((n, self.p, self.p))
        for i in range(n):
            x = rng.multivariate_normal(np.zeros(self.p), self.scale, size=int(self.df))
            out[i] = x.T @ x
        return out[0] if size == 1 else out

    @classmethod
    def fit(cls, data, df=None):
        data = np.asarray(data, dtype=float)
        if df is None:
            raise ValueError("Wishart.fit requires the degrees of freedom df")
        mean_matrix = np.mean(data, axis=0)
        return cls(df, mean_matrix / df)


class InverseWishart(MultivariateDistribution):
    def __init__(self, df, scale):
        self.df = float(df)
        self.scale = np.asarray(scale, dtype=float)
        self.p = self.scale.shape[0]

    def pdf(self, x):
        x = np.asarray(x, dtype=float)
        n, Psi, p = self.df, self.scale, self.p
        detPsi, detX = np.linalg.det(Psi), np.linalg.det(x)
        log_pdf = (
            (n / 2) * np.log(detPsi)
            - ((n + p + 1) / 2) * np.log(detX)
            - 0.5 * np.trace(Psi @ np.linalg.inv(x))
            - (n * p / 2) * np.log(2)
            - special.multigammaln(n / 2, p)
        )
        return float(np.exp(log_pdf))

    def entropy(self):
        n, p = self.df, self.p
        _, logdet = np.linalg.slogdet(self.scale)
        psi = np.sum(special.digamma((n - np.arange(p)) / 2.0))
        return float(0.5 * (p + 1) * logdet - 0.5 * p * (p + 1) * np.log(2.0)
                     + special.multigammaln(n / 2.0, p) - 0.5 * (n + p + 1) * psi + 0.5 * n * p)

    def mgf(self, T):
        raise ValueError("the moment generating function of an inverse Wishart does not exist")

    def cf(self, T):
        raise NotImplementedError("the InverseWishart characteristic function (a matrix Bessel "
                                  "function) has no closed form here")

    def mean(self):
        p = self.p
        return self.scale / (self.df - p - 1) if self.df > p + 1 else np.full_like(self.scale, np.inf)

    def var(self):
        return self.scale**2 / max(self.df - self.p - 1, 1e-6) ** 2

    def rvs(self, size=1, random_state=None):
        rng = _rng(random_state)
        n = size if isinstance(size, int) else int(np.prod(size))
        out = np.empty((n, self.p, self.p))
        scale_inv = np.linalg.inv(self.scale)
        for i in range(n):
            x = rng.multivariate_normal(np.zeros(self.p), scale_inv, size=int(self.df))
            w = x.T @ x
            out[i] = np.linalg.inv(w)
        return out[0] if size == 1 else out

    @classmethod
    def fit(cls, data, df=None):
        data = np.asarray(data, dtype=float)
        if df is None:
            raise ValueError("InverseWishart.fit requires the degrees of freedom df")
        p = data.shape[-1]
        mean_matrix = np.mean(data, axis=0)
        return cls(df, mean_matrix * (df - p - 1))


class MultivariateT(MultivariateDistribution):
    def __init__(self, df, loc, shape):
        self.df = float(df)
        self.loc = np.asarray(loc, dtype=float)
        self.shape_matrix = np.asarray(shape, dtype=float)
        self.k = len(self.loc)

    def pdf(self, x):
        x = np.asarray(x, dtype=float)
        v, mu, Sigma, p = self.df, self.loc, self.shape_matrix, self.k
        diff = x - mu
        inv = np.linalg.inv(Sigma)
        det = np.linalg.det(Sigma)
        quad = diff @ inv @ diff
        num = special.gamma((v + p) / 2)
        den = special.gamma(v / 2) * (v * np.pi) ** (p / 2) * np.sqrt(det) * (1 + quad / v) ** ((v + p) / 2)
        return float(num / den)

    def mean(self):
        return self.loc if self.df > 1 else np.full(self.k, np.nan)

    def var(self):
        return self.shape_matrix * self.df / (self.df - 2) if self.df > 2 else np.full_like(self.shape_matrix, np.inf)

    def mgf(self, t):
        """``1`` at ``t = 0`` and ``+inf`` elsewhere (a Student-t has no finite mgf), the same
        convention as ``Student_t.mgf``."""
        t, single = self._batch(t, 1)
        out = np.where(np.all(t == 0, axis=1), 1.0, np.inf)
        return float(out[0]) if single else out

    def cf(self, t):
        t, single = self._batch(t, 1)
        nu = self.df
        q = np.einsum("mi,ij,mj->m", t, self.shape_matrix, t)
        z = np.sqrt(nu * q)
        with np.errstate(invalid="ignore"):
            core = np.where(z > 0, special.kv(nu / 2.0, z) * z ** (nu / 2.0)
                            / (special.gamma(nu / 2.0) * 2.0 ** (nu / 2.0 - 1.0)), 1.0)
        out = np.exp(1j * (t @ self.loc)) * core
        return complex(out[0]) if single else out

    def skewness(self):
        from stochpylib.distributions.continuous import Student_t
        return np.full(self.k, Student_t(self.df).skewness())

    def kurtosis(self):
        from stochpylib.distributions.continuous import Student_t
        return np.full(self.k, Student_t(self.df).kurtosis())

    def ks_test(self, data):
        """Radial KS test: ``d^2 / k`` (Mahalanobis, shape matrix) against ``F(k, df)``."""
        from stochpylib.distributions.continuous import F
        x = np.atleast_2d(np.asarray(data, dtype=float)) - self.loc
        d2 = np.sort(np.einsum("ni,ij,nj->n", x, np.linalg.inv(self.shape_matrix), x)) / self.k
        ref = F(self.k, self.df)
        return _ks_from_cdf(np.array([ref.cdf(v) for v in d2]))

    def rvs(self, size=1, random_state=None):
        rng = _rng(random_state)
        n = size if isinstance(size, int) else int(np.prod(size))
        L = np.linalg.cholesky(self.shape_matrix)
        z = rng.normal(size=(n, self.k)) @ L.T
        u = rng.chisquare(self.df, size=n) / self.df
        out = self.loc + z / np.sqrt(u)[:, None]
        return out[0] if size == 1 else out

    @classmethod
    def fit(cls, data, df=None):
        data = np.asarray(data, dtype=float)
        if df is None:
            df = 5.0
        loc = np.mean(data, axis=0)
        shape = np.cov(data, rowvar=False) * (df - 2) / df if df > 2 else np.cov(data, rowvar=False)
        return cls(df, loc, shape)


class MultivariatePareto(MultivariateDistribution):
    """Mardia Type II multivariate Pareto: joint survival
    ``S(x) = (1 + sum((x_i - loc_i) / scale_i))^-alpha`` for ``x_i >= loc_i``.

    This is a specific, named, standard formulation chosen for "MultivariatePareto" — it isn't a
    single universal definition in the literature.
    """

    def __init__(self, alpha, loc, scale):
        self.alpha = float(alpha)
        self.loc = np.asarray(loc, dtype=float)
        self.scale = np.asarray(scale, dtype=float)
        self.d = len(self.loc)

    def pdf(self, x):
        x = np.asarray(x, dtype=float)
        a, mu, theta, d = self.alpha, self.loc, self.scale, self.d
        if np.any(x < mu):
            return 0.0
        z = 1 + np.sum((x - mu) / theta)
        coef = np.prod([a + i for i in range(d)]) / np.prod(theta)
        return float(coef * z ** (-(a + d)))

    def mean(self):
        return self.loc + self.scale / (self.alpha - 1) if self.alpha > 1 else np.full(self.d, np.inf)

    def var(self):
        a = self.alpha
        if a <= 2:
            return np.full((self.d, self.d), np.inf)
        theta = self.scale
        cov = np.outer(theta, theta) / ((a - 1) ** 2 * (a - 2))
        np.fill_diagonal(cov, theta**2 * a / ((a - 1) ** 2 * (a - 2)))
        return cov

    def rvs(self, size=1, random_state=None):
        rng = _rng(random_state)
        n = size if isinstance(size, int) else int(np.prod(size))
        g = rng.gamma(self.alpha, 1.0, size=n)
        e = rng.exponential(1.0, size=(n, self.d))
        out = self.loc + self.scale * (e / g[:, None])
        return out[0] if size == 1 else out

    def _gamma_mixture(self, s, complex_arg):
        """``E_g prod_i g / (g + s_i)`` (real ``s_i >= 0``) or ``prod_i g / (g - i s_i)``, with
        ``g ~ Gamma(alpha)``: the Laplace/characteristic transform of the exponential mixture."""
        a = self.alpha

        def integrand(g, part):
            ratio = np.prod(g / ((g - 1j * s) if complex_arg else (g + s)))
            val = np.exp((a - 1) * np.log(g) - g - special.gammaln(a)) * ratio
            return float(np.real(val) if part == 0 else np.imag(val))

        re = integrate.quad(integrand, 0, np.inf, args=(0,), limit=200)[0]
        if not complex_arg:
            return re
        return complex(re, integrate.quad(integrand, 0, np.inf, args=(1,), limit=200)[0])

    def mgf(self, t):
        """Finite only for ``t <= 0`` componentwise (``+inf`` otherwise, since the marginals are
        heavy-tailed); computed by quadrature over the Gamma mixing variable."""
        t, single = self._batch(t, 1)
        out = np.empty(len(t))
        for i, ti in enumerate(t):
            out[i] = np.inf if np.any(ti > 0) else float(
                np.exp(ti @ self.loc) * self._gamma_mixture(-ti * self.scale, False))
        return float(out[0]) if single else out

    def cf(self, t):
        t, single = self._batch(t, 1)
        out = np.array([np.exp(1j * (ti @ self.loc)) * self._gamma_mixture(ti * self.scale, True)
                        for ti in t], dtype=complex)
        return complex(out[0]) if single else out

    def _marginal_cdf(self, j):
        a, th, mu = self.alpha, self.scale[j], self.loc[j]
        return lambda x: 1.0 - (1.0 + np.maximum(np.asarray(x) - mu, 0.0) / th) ** (-a)

    def skewness(self):
        a = self.alpha
        val = 2.0 * (1.0 + a) / (a - 3.0) * np.sqrt((a - 2.0) / a) if a > 3 else np.nan
        return np.full(self.d, val)

    def kurtosis(self):
        a = self.alpha
        val = 6.0 * (a**3 + a**2 - 6.0 * a - 2.0) / (a * (a - 3.0) * (a - 4.0)) if a > 4 else np.nan
        return np.full(self.d, val)

    def ks_test(self, data):
        """Bonferroni KS over the Lomax marginals ``1 - (1 + (x - loc_i)/scale_i)^-alpha``."""
        return self._bonferroni_ks(data, [self._marginal_cdf(j) for j in range(self.d)])

    @classmethod
    def fit(cls, data):
        data = np.asarray(data, dtype=float)
        loc = np.min(data, axis=0)
        m = np.mean(data - loc, axis=0)
        v = np.var(data - loc, axis=0)
        alpha = np.mean(m**2 / v) + 2
        scale = m * (alpha - 1)
        return cls(float(alpha), loc, scale)

"""Spectral statistics: spacings, level repulsion, empirical spectral distributions, and
edge (largest / smallest eigenvalue) fluctuations.

Every comparison returns :class:`stochpylib.statistics.TestResult`. The unfolding-free
mean adjacent-gap ratio ``<r>`` (Atas et al. 2013) is the primary spacing statistic; the
Wigner surmise comparisons use a polynomial unfolding of the empirical staircase.
"""

import numpy as np
from scipy import special
from stochpylib._lazy import integrate

from stochpylib.random_matrix._common import (
    _MEAN_RATIO_REFERENCE,
    _as_1d,
    _rng,
    _wigner_surmise,
    _wigner_surmise_cdf,
)
from stochpylib.random_matrix.empirical_spectra import BetaEnsemble, TracyWidomDistribution
from stochpylib.random_matrix.ensembles import InverseWishart as _InverseWishartEnsemble
from stochpylib.random_matrix.ensembles import MatrixEnsemble, WishartMatrix

__all__ = [
    "BulkSpectrum",
    "EigenvalueDistribution",
    "EigenvalueSpacing",
    "LargestEigenvalue",
    "LevelRepulsion",
    "SpectralEdge",
]


def _test_result(statistic, pvalue, null, method, **extras):
    from stochpylib.statistics import TestResult

    return TestResult(statistic=float(statistic), pvalue=float(pvalue), null=null,
                      method=method, extras=dict(extras))


def _ks_against_cdf(sample, cdf):
    """One-sample KS statistic + asymptotic p-value for a continuous ``cdf`` callable."""
    x = np.sort(np.asarray(sample, dtype=float))
    n = x.size
    F = np.asarray(cdf(x), dtype=float)
    i = np.arange(1, n + 1)
    d = max(float(np.max(i / n - F)), float(np.max(F - (i - 1) / n)))
    lam = (np.sqrt(n) + 0.12 + 0.11 / np.sqrt(n)) * d
    p = 2.0 * sum((-1) ** (k - 1) * np.exp(-2.0 * k ** 2 * lam ** 2) for k in range(1, 101))
    return d, float(np.clip(p, 0.0, 1.0))


def _real_sorted(eigenvalues):
    e = _as_1d(eigenvalues)
    if np.iscomplexobj(e):
        if np.max(np.abs(e.imag)) > 1e-8 * max(1.0, float(np.max(np.abs(e)))):
            raise ValueError("expected real eigenvalues (use eigenangles for unitary spectra)")
        e = e.real
    return np.sort(np.asarray(e, dtype=float))


def _resolve(source, random_state):
    """Eigenvalue array from either an array or an ensemble (one draw)."""
    if isinstance(source, (MatrixEnsemble, BetaEnsemble)):
        return _real_sorted(source.eigenvalues(random_state)), source
    return _real_sorted(source), None


class EigenvalueSpacing:
    """Nearest-neighbour spacing statistics of one spectrum.

    ``unfold="polynomial"`` maps eigenvalues through a degree-``degree`` polynomial fit of
    the empirical staircase (so the mean local spacing is 1 everywhere); ``"none"`` only
    rescales raw spacings to unit mean. ``ratios``/``mean_ratio`` need no unfolding.
    """

    def __init__(self, eigenvalues, unfold="polynomial", degree=7, trim=0.05):
        self.eigenvalues = _real_sorted(eigenvalues)
        if self.eigenvalues.size < 4:
            raise ValueError("need at least 4 eigenvalues")
        if unfold not in ("polynomial", "none"):
            raise ValueError("unfold must be 'polynomial' or 'none'")
        self.unfold = unfold
        self.degree = int(degree)
        self.trim = float(trim)

    def unfolded(self):
        """Unfolded levels ``xi_i`` (mean spacing 1)."""
        e = self.eigenvalues
        n = e.size
        if self.unfold == "none":
            return (e - e[0]) / np.mean(np.diff(e))
        staircase = np.arange(1, n + 1, dtype=float)
        x = (e - e.mean()) / (e.std() or 1.0)
        coef = np.polynomial.polynomial.polyfit(x, staircase, self.degree)
        xi = np.polynomial.polynomial.polyval(x, coef)
        return xi

    def spacings(self):
        """Unfolded nearest-neighbour spacings with the outer ``trim`` fraction removed."""
        xi = self.unfolded()
        s = np.diff(xi)
        k = int(self.trim * s.size)
        if k > 0:
            s = s[k:-k]
        s = s[s > 0]
        return s / s.mean()

    def ratios(self):
        """Adjacent-gap ratios ``min(s_i, s_{i+1}) / max(s_i, s_{i+1})`` (unfolding-free)."""
        s = np.diff(self.eigenvalues)
        s = s[s > 0]
        a, b = s[:-1], s[1:]
        return np.minimum(a, b) / np.maximum(a, b)

    def mean_ratio(self):
        return float(np.mean(self.ratios()))

    @staticmethod
    def surmise(s, beta):
        """Wigner surmise density for ``beta`` in {1, 2, 4} (0 / 'poisson' -> exp(-s))."""
        return _wigner_surmise(s, beta)

    @staticmethod
    def mean_ratio_reference(beta):
        """Large-N ``<r>`` for ``beta`` in {1, 2, 4} or ``'poisson'``."""
        key = "poisson" if beta in (0, "poisson") else beta
        return float(_MEAN_RATIO_REFERENCE[key])

    def compare(self, beta):
        """KS test of the unfolded spacings against the Wigner surmise (or Poisson)."""
        s = self.spacings()
        d, p = _ks_against_cdf(s, lambda t: _wigner_surmise_cdf(t, beta))
        return _test_result(d, p, f"spacings follow the beta={beta} surmise",
                            "Kolmogorov-Smirnov", n=int(s.size), mean_ratio=self.mean_ratio())

    def classify(self):
        """Nearest ensemble by mean gap ratio: 'poisson', 'GOE', 'GUE' or 'GSE'."""
        r = self.mean_ratio()
        labels = {"poisson": "poisson", 1: "GOE", 2: "GUE", 4: "GSE"}
        key = min(_MEAN_RATIO_REFERENCE, key=lambda k: abs(_MEAN_RATIO_REFERENCE[k] - r))
        return labels[key]


class LevelRepulsion:
    """Level-repulsion exponent ``beta`` in ``P(s) ~ s^beta`` (``s -> 0``) of one spectrum.

    ``method="mle"`` (default) fits ``beta`` by maximum likelihood in the generalized
    Wigner family ``P_beta(s) = a s^beta exp(-b s^2)`` (``a, b`` fixed by normalization and
    unit mean), which contains the exact surmises for ``beta`` = 1, 2, 4 and uses every
    unfolded spacing. ``method="smallgap"`` is the classical log-log slope of the empirical
    spacing CDF over the lowest ``fraction`` of spacings (``P(S < s) ~ s^(beta+1)``).
    ``exponent_`` is the fitted ``beta`` (0 for Poisson, 1/2/4 for GOE/GUE/GSE).
    """

    def __init__(self, eigenvalues, method="mle", fraction=0.1, unfold="polynomial"):
        if method not in ("mle", "smallgap"):
            raise ValueError("method must be 'mle' or 'smallgap'")
        self.spacing = EigenvalueSpacing(eigenvalues, unfold=unfold)
        self.method = method
        self.fraction = float(fraction)
        s = np.sort(self.spacing.spacings())
        if method == "mle":
            self.exponent_ = self._fit_mle(s)
            self.n_used_ = int(s.size)
        else:
            self.exponent_, self.n_used_ = self._fit_smallgap(s)

    @staticmethod
    def _neg_loglik(beta, s):
        # unit-mean generalized surmise: b = [Gamma((beta+2)/2) / Gamma((beta+1)/2)]^2,
        # a = 2 b^((beta+1)/2) / Gamma((beta+1)/2)
        g1 = special.gammaln((beta + 1.0) / 2.0)
        g2 = special.gammaln((beta + 2.0) / 2.0)
        log_b = 2.0 * (g2 - g1)
        log_a = np.log(2.0) + (beta + 1.0) / 2.0 * log_b - g1
        return -float(np.sum(log_a + beta * np.log(s) - np.exp(log_b) * s * s))

    def _fit_mle(self, s):
        from scipy import optimize

        res = optimize.minimize_scalar(self._neg_loglik, bounds=(0.0, 8.0), args=(s,),
                                       method="bounded")
        return float(res.x)

    def _fit_smallgap(self, s):
        n = s.size
        k = max(5, int(self.fraction * n))
        small = s[:k]
        F = np.arange(1, k + 1) / n
        A = np.column_stack([np.ones(k), np.log(small)])
        coef, *_ = np.linalg.lstsq(A, np.log(F), rcond=None)
        return float(coef[1] - 1.0), int(k)

    def surmise(self, s):
        """The fitted generalized-surmise density evaluated at ``s``."""
        s = np.asarray(s, dtype=float)
        beta = self.exponent_
        g1 = special.gammaln((beta + 1.0) / 2.0)
        g2 = special.gammaln((beta + 2.0) / 2.0)
        b = np.exp(2.0 * (g2 - g1))
        a = 2.0 * b ** ((beta + 1.0) / 2.0) / np.exp(g1)
        return a * s ** beta * np.exp(-b * s * s)

    def classify(self):
        targets = {"poisson": 0.0, "GOE": 1.0, "GUE": 2.0, "GSE": 4.0}
        return min(targets, key=lambda k: abs(targets[k] - self.exponent_))


class EigenvalueDistribution:
    """Empirical spectral distribution of one spectrum: ``cdf``, KDE ``pdf``, moments,
    and a KS ``compare(law)`` against any distribution object with a ``cdf``."""

    def __init__(self, eigenvalues):
        self.eigenvalues = _real_sorted(eigenvalues)
        self.n = int(self.eigenvalues.size)
        self.mean_ = float(np.mean(self.eigenvalues))
        self.var_ = float(np.var(self.eigenvalues))

    def cdf(self, x):
        x = np.asarray(x, dtype=float)
        out = np.searchsorted(self.eigenvalues, x, side="right") / self.n
        return out if out.ndim else float(out)

    def pdf(self, x, bandwidth=None):
        """Gaussian kernel density (Silverman's rule by default)."""
        x = np.asarray(x, dtype=float)
        e = self.eigenvalues
        if bandwidth is None:
            iqr = np.subtract(*np.percentile(e, [75, 25]))
            sd = min(e.std(), iqr / 1.349) if iqr > 0 else e.std()
            bandwidth = 0.9 * (sd or 1.0) * self.n ** (-0.2)
        z = (x[..., None] - e) / bandwidth
        out = np.mean(np.exp(-0.5 * z * z), axis=-1) / (bandwidth * np.sqrt(2.0 * np.pi))
        return out if out.ndim else float(out)

    def moments(self, k):
        """Raw moment(s) ``mean(lambda^k)`` for an int or a sequence of ints."""
        ks = np.atleast_1d(np.asarray(k, dtype=int))
        out = np.array([np.mean(self.eigenvalues ** kk) for kk in ks])
        return out if np.ndim(k) else float(out[0])

    def compare(self, law):
        d, p = law.ks_test(self.eigenvalues) if hasattr(law, "ks_test") else \
            _ks_against_cdf(self.eigenvalues, law.cdf)
        return _test_result(d, p, f"spectrum follows {type(law).__name__}",
                            "Kolmogorov-Smirnov", n=self.n)

    def support(self):
        return float(self.eigenvalues[0]), float(self.eigenvalues[-1])


class LargestEigenvalue:
    """Largest-eigenvalue fluctuations of an ensemble and their Tracy-Widom scaling.

    ``sample(k)`` draws ``k`` largest eigenvalues; ``scaled(samples)`` applies the
    ensemble's soft-edge centering/scaling so the result converges to ``TracyWidom(beta)``:
    Hermitian Gaussian/Wigner/beta-Hermite ensembles use ``(lambda/sqrt(n) - 2) n^(2/3)``
    (Ramirez-Rider-Virag; times ``2^(1/6)`` for beta=4). Real Wishart / beta-Laguerre(1) use Johnstone's
    (2001) ``mu = (sqrt(n') + sqrt(p'))^2``, ``sigma = (sqrt(n') + sqrt(p')) (1/sqrt(n') + 1/sqrt(p'))^(1/3)``
    with Ma's (2012) ``n' = n - 1/2``, ``p' = p - 1/2``; complex Wishart (``WishartMatrix(beta=2)``) uses
    the same formulas with ``n' = n``, ``p' = p`` (El Karoui 2006); beta-Laguerre with ``beta`` in
    {2, 4} uses ``(lambda - beta mu) / (beta sigma)`` (times ``2^(1/6)`` for ``beta = 4``).
    ``InverseWishart(p, n)`` (``n > p``): the largest eigenvalue is ``1 / lambda_min(W)``, whose lower
    soft edge ``(sqrt(n') - sqrt(p'))^2`` gives ``scaled = (mu_- - 1/lambda) / sigma_-`` ->
    ``TracyWidom(1)``. A Wishart ensemble with a single spiked covariance eigenvalue ``l`` above the BBP
    threshold ``1 + sqrt(p/n)`` (``bbp_threshold_``) has Gaussian rather than Tracy-Widom fluctuations
    around ``n l (1 + gamma / (l - 1))`` (Baik-Ben Arous-Peche; Paul 2007); at or below the threshold the
    null scaling applies. ``limit_law()`` returns the matching limit (``TracyWidomDistribution`` or
    ``Normal(0, 1)``). Explicit ``center``/``scale``/``beta`` override the defaults.
    """

    def __init__(self, ensemble, beta=None, center=None, scale=None):
        self.ensemble = ensemble
        self.beta = beta
        self.center = center
        self.scale = scale
        self.bbp_threshold_ = None
        self._infer()

    def _infer(self):
        e = self.ensemble
        if self.center is not None and self.scale is not None:
            if self.beta is None:
                raise ValueError("beta is required with explicit center/scale")
            self.kind_ = "custom"
            return
        if isinstance(e, _InverseWishartEnsemble):
            if not np.allclose(e.sigma, np.eye(e.p)):
                raise ValueError("Tracy-Widom scaling needs an identity covariance")
            if e.n <= e.p:
                raise ValueError("InverseWishart edge scaling needs n > p")
            a, b = e.n - 0.5, e.p - 0.5
            self.beta = 1
            self.center = float((np.sqrt(a) - np.sqrt(b)) ** 2)
            self.scale = float((np.sqrt(a) - np.sqrt(b)) * (1.0 / np.sqrt(b) - 1.0 / np.sqrt(a)) ** (1.0 / 3.0))
            self.kind_ = "inverse_wishart"
            return
        if isinstance(e, WishartMatrix):
            eig = np.linalg.eigvalsh(e.sigma)
            spikes = eig[~np.isclose(eig, 1.0)]
            gamma = e.p / e.n
            self.beta = e.beta if self.beta is None else self.beta
            if spikes.size == 0:
                shift = 0.5 if e.beta == 1 else 0.0
                self.center, self.scale = self._wishart_edge(e.p, e.n, shift)
                self.kind_ = "wishart"
                return
            ell = float(eig[-1])
            if spikes.size != 1 or ell <= 1.0:
                raise ValueError("Tracy-Widom scaling needs an identity covariance or one spike above 1")
            self.bbp_threshold_ = 1.0 + float(np.sqrt(gamma))
            if ell <= self.bbp_threshold_:
                shift = 0.5 if e.beta == 1 else 0.0
                self.center, self.scale = self._wishart_edge(e.p, e.n, shift)
                self.kind_ = "wishart"
                return
            self.center = float(e.n * ell * (1.0 + gamma / (ell - 1.0)))
            self.scale = float(e.n * ell * np.sqrt((2.0 / (e.beta * e.n)) * (1.0 - gamma / (ell - 1.0) ** 2)))
            self.kind_ = "spiked"
            return
        if isinstance(e, BetaEnsemble) and e.kind == "laguerre":
            if e.beta not in (1, 2, 4):
                raise ValueError("Laguerre edge scaling is implemented for beta in {1, 2, 4}")
            self.beta = int(e.beta)
            if e.beta == 1:
                self.center, self.scale = self._wishart_edge(e.n, e.a)
            else:
                mu, sg = self._wishart_edge(e.n, e.a, shift=0.0)
                self.center, self.scale = e.beta * mu, e.beta * sg
                if e.beta == 4:
                    self.scale /= 2.0 ** (1.0 / 6.0)
            self.kind_ = "wishart"
            return
        if isinstance(e, BetaEnsemble) or (isinstance(e, MatrixEnsemble) and e.hermitian):
            if self.beta is None:
                self.beta = int(e.beta) if e.beta in (1, 2, 4) else e.beta
            # Bulk edge at 2: scaled = (norm - 2) n^(2/3) (Ramirez-Rider-Virag). For beta=4 the RRV
            # variable is 2^(-1/6) times the classical F4 variable that TracyWidomDistribution(4)
            # tabulates.
            self.center = 2.0 * e._scale()
            self.scale = e._scale() * e.n ** (-2.0 / 3.0)
            if self.beta == 4:
                self.scale /= 2.0 ** (1.0 / 6.0)
            self.kind_ = "hermite"
            return
        raise ValueError("unsupported ensemble for Tracy-Widom scaling; pass center/scale/beta")

    @staticmethod
    def _wishart_edge(p, n, shift=0.5):
        """Johnstone (2001) centering/scaling; ``shift = 1/2`` is Ma's (2012) half-integer correction
        for real data (finite-n error ``O(n^-2/3)`` instead of ``O(n^-1/3)``), ``0`` for complex data."""
        a, b = n - shift, p - shift
        center = (np.sqrt(a) + np.sqrt(b)) ** 2
        scale = (np.sqrt(a) + np.sqrt(b)) * (1.0 / np.sqrt(a) + 1.0 / np.sqrt(b)) ** (1.0 / 3.0)
        return float(center), float(scale)

    def sample(self, n_samples, random_state=None):
        rng = _rng(random_state)
        return np.array([float(np.max(self.ensemble.eigenvalues(rng)))
                         for _ in range(int(n_samples))])

    def scaled(self, samples):
        samples = np.asarray(samples, dtype=float)
        if self.kind_ == "inverse_wishart":
            return (self.center - 1.0 / samples) / self.scale
        return (samples - self.center) / self.scale

    def tracy_widom(self):
        if self.kind_ == "spiked":
            raise ValueError("above the BBP threshold the limit is Gaussian; use limit_law()")
        return TracyWidomDistribution(self.beta)

    def limit_law(self):
        """The limiting law of ``scaled``: Tracy-Widom, or ``Normal(0, 1)`` for a supercritical spike."""
        if self.kind_ == "spiked":
            from stochpylib.distributions import Normal
            return Normal(0.0, 1.0)
        return self.tracy_widom()

    def compare(self, n_samples=200, random_state=None, samples=None):
        """KS test of the scaled largest eigenvalues against the limit law (Tracy-Widom, or Gaussian
        above the BBP threshold)."""
        raw = self.sample(n_samples, random_state) if samples is None else np.asarray(samples)
        z = self.scaled(raw)
        law = self.limit_law()
        d, p = law.ks_test(z)
        name = "Gaussian (BBP spike)" if self.kind_ == "spiked" else f"Tracy-Widom beta={self.beta}"
        return _test_result(d, p, f"scaled largest eigenvalue follows {name}",
                            "Kolmogorov-Smirnov", n=int(z.size), sample_mean=float(np.mean(z)),
                            tw_mean=float(law.mean()), tw_std=float(np.sqrt(law.var())))


class BulkSpectrum:
    """Bulk statistics of one spectrum (an eigenvalue array or an ensemble draw).

    ``density``/``moments``/``compare`` delegate to :class:`EigenvalueDistribution`;
    ``spacing()`` returns the :class:`EigenvalueSpacing`; ``number_variance(L)`` is the
    Dyson-Mehta ``Sigma^2(L)`` -- the variance of the number of unfolded levels in a window
    of length ``L`` (``= L`` for Poisson, logarithmic for the Gaussian ensembles).
    """

    def __init__(self, source, random_state=None):
        self.eigenvalues, self.ensemble = _resolve(source, random_state)
        self.esd = EigenvalueDistribution(self.eigenvalues)

    def density(self, x, bandwidth=None):
        return self.esd.pdf(x, bandwidth=bandwidth)

    def moments(self, k):
        return self.esd.moments(k)

    def compare(self, law=None):
        if law is None:
            if self.ensemble is None or self.ensemble.limit_law() is None:
                raise ValueError("no limit law available; pass one explicitly")
            law = self.ensemble.limit_law()
            return EigenvalueDistribution(self.ensemble.normalize(self.eigenvalues)).compare(law)
        return self.esd.compare(law)

    def spacing(self, **kwargs):
        return EigenvalueSpacing(self.eigenvalues, **kwargs)

    def number_variance(self, L, n_windows=None, unfold="polynomial"):
        """Dyson-Mehta ``Sigma^2(L)`` from sliding windows over the unfolded spectrum."""
        xi = EigenvalueSpacing(self.eigenvalues, unfold=unfold).unfolded()
        xi = xi[int(0.05 * xi.size): xi.size - int(0.05 * xi.size)]
        L = float(L)
        lo, hi = xi[0], xi[-1] - L
        if hi <= lo:
            raise ValueError("L too large for this spectrum")
        m = int(n_windows) if n_windows else max(50, int((hi - lo) / 0.25))
        starts = np.linspace(lo, hi, m)
        counts = np.searchsorted(xi, starts + L, side="left") - np.searchsorted(xi, starts, side="left")
        return float(np.var(counts))

    @staticmethod
    def number_variance_reference(L, beta):
        """Large-``L`` asymptotics of ``Sigma^2(L)``: ``L`` (Poisson) or
        ``(2 / (beta pi^2)) (ln(2 pi L) + gamma + 1 - ...)`` for beta=1, 2, 4 (Mehta)."""
        L = float(L)
        g = np.euler_gamma
        if beta in (0, "poisson"):
            return L
        if beta == 1:
            return (2.0 / np.pi ** 2) * (np.log(2 * np.pi * L) + g + 1.0 - np.pi ** 2 / 8.0)
        if beta == 2:
            return (1.0 / np.pi ** 2) * (np.log(2 * np.pi * L) + g + 1.0)
        if beta == 4:
            return (1.0 / (2 * np.pi ** 2)) * (np.log(4 * np.pi * L) + g + 1.0 + np.pi ** 2 / 8.0)
        raise ValueError("beta must be 1, 2, 4 or 0/'poisson'")


class SpectralEdge:
    """Edge statistics: extreme eigenvalues, the soft-edge Tracy-Widom test, and the
    hard-edge law of the smallest eigenvalue of a square real Wishart matrix.

    For ``X`` an ``n x n`` standard Gaussian matrix and ``W = X.T X``, Edelman (1988):
    ``n * lambda_min`` has density ``(1 + sqrt(x)) / (2 sqrt(x)) exp(-x/2 - sqrt(x))``.
    """

    def __init__(self, source, random_state=None):
        self.eigenvalues, self.ensemble = _resolve(source, random_state)

    def edges(self):
        """``(smallest, largest)`` eigenvalue of the spectrum."""
        return float(self.eigenvalues[0]), float(self.eigenvalues[-1])

    def largest(self):
        return float(self.eigenvalues[-1])

    def smallest(self):
        return float(self.eigenvalues[0])

    def soft_edge(self, n_samples=200, random_state=None, **kwargs):
        """Tracy-Widom test of the largest eigenvalue (needs an ensemble source)."""
        if self.ensemble is None:
            raise ValueError("soft_edge needs an ensemble source")
        return LargestEigenvalue(self.ensemble, **kwargs).compare(n_samples, random_state)

    @staticmethod
    def _bessel_det(s, a, m=48):
        """``det(I - K_a)`` on ``L^2(0, s)`` for the Bessel kernel (Tracy-Widom 1994), by
        Gauss-Legendre quadrature (Bornemann 2010): the probability of no scaled eigenvalue in ``(0, s)``."""
        nodes, w = np.polynomial.legendre.leggauss(m)
        x = 0.5 * s * (nodes + 1.0)
        wt = 0.5 * s * w
        r = np.sqrt(x)
        Ja = special.jv(a, r)
        dJa = 0.5 * (special.jv(a - 1.0, r) - special.jv(a + 1.0, r))
        X, Y = np.meshgrid(x, x, indexing="ij")
        with np.errstate(divide="ignore", invalid="ignore"):
            K = (Ja[:, None] * r[None, :] * dJa[None, :] - r[:, None] * dJa[:, None] * Ja[None, :]) \
                / (2.0 * (X - Y))
        diag = 0.25 * (Ja ** 2 - special.jv(a + 1.0, r) * special.jv(a - 1.0, r))
        K[np.diag_indices(m)] = diag
        sw = np.sqrt(wt)
        return float(np.linalg.det(np.eye(m) - sw[:, None] * K * sw[None, :]))

    @staticmethod
    def hard_edge_cdf(x, a=0.0, beta=1):
        """Hard-edge cdf of the scaled smallest eigenvalue. ``beta=1``, ``a=0`` (square real Wishart):
        Edelman's closed form for ``n lambda_min``. ``beta=2`` (complex Wishart with ``n - p = a >= 0``):
        ``1 - det(I - K_a)`` for ``2 (n + p) lambda_min`` (Bessel kernel Fredholm determinant). Real rectangular
        matrices (``beta=1``, ``a > 0``) have no determinantal form and raise ``NotImplementedError``."""
        x = np.asarray(x, dtype=float)
        if beta == 1:
            if a != 0:
                raise NotImplementedError("the real rectangular hard edge is not determinantal")
            out = np.where(x > 0, 1.0 - np.exp(-x / 2.0 - np.sqrt(np.clip(x, 0.0, None))), 0.0)
        elif beta == 2:
            flat = np.atleast_1d(x).ravel()
            out = np.array([0.0 if v <= 0 else 1.0 - SpectralEdge._bessel_det(float(v), float(a))
                            for v in flat]).reshape(np.atleast_1d(x).shape)
            out = out if x.ndim else out.reshape(())
        else:
            raise ValueError("beta must be 1 or 2")
        return out if np.ndim(out) else float(out)

    @staticmethod
    def hard_edge_pdf(x, a=0.0, beta=1):
        """Hard-edge density: closed form for ``beta=1, a=0``, otherwise the derivative of
        :meth:`hard_edge_cdf` (central difference)."""
        x = np.asarray(x, dtype=float)
        if beta == 1 and a == 0:
            out = np.zeros_like(x, dtype=float)
            pos = x > 0
            r = np.sqrt(x[pos])
            out[pos] = (1.0 + r) / (2.0 * r) * np.exp(-x[pos] / 2.0 - r)
            return out if out.ndim else float(out)
        h = 1e-4 * np.maximum(1.0, np.abs(x))
        out = (SpectralEdge.hard_edge_cdf(x + h, a, beta) - SpectralEdge.hard_edge_cdf(np.maximum(x - h, 0.0), a, beta)) \
            / (x + h - np.maximum(x - h, 0.0))
        return out if np.ndim(out) else float(out)

    def hard_edge_scaled(self, n_samples=200, random_state=None):
        """Scaled smallest eigenvalues of a Wishart ensemble source with identity covariance and
        ``n >= p``: ``n * lambda_min`` for real square (``beta=1``), ``4 p * lambda_min`` for complex
        ``beta=2`` with any ``a = n - p >= 0``."""
        e = self.ensemble
        if not isinstance(e, WishartMatrix) or not np.allclose(e.sigma, np.eye(e.p)) or e.n < e.p:
            raise ValueError("hard_edge_scaled needs a WishartMatrix with identity covariance and n >= p")
        if e.beta == 1 and e.p != e.n:
            raise ValueError("the real hard edge is available for square matrices (p = n) only")
        rng = _rng(random_state)
        factor = e.n if e.beta == 1 else 2.0 * (e.n + e.p)
        return np.array([factor * float(np.min(e.eigenvalues(rng))) for _ in range(int(n_samples))])

    def hard_edge_compare(self, n_samples=200, random_state=None, samples=None):
        e = self.ensemble
        beta = getattr(e, "beta", 1)
        a = 0.0 if e is None else float(e.n - e.p)
        z = self.hard_edge_scaled(n_samples, random_state) if samples is None else np.asarray(samples)
        d, p = _ks_against_cdf(z, lambda v: self.hard_edge_cdf(v, a=a, beta=beta))
        law = "Edelman's hard-edge law" if beta == 1 else "the Bessel-kernel hard-edge law"
        return _test_result(d, p, f"scaled lambda_min follows {law}",
                            "Kolmogorov-Smirnov", n=int(z.size))

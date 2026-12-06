"""Jump-diffusion models: Merton, Kou, Bates, and the pure-jump Levy processes
Variance-Gamma, CGMY and Normal-Inverse-Gaussian.

Pricing conventions: ``call_price`` methods return the risk-neutral European
call value; Monte Carlo prices carry honest standard errors via the shared
``MCResult``. All closed forms are validated against the library's own
Black-Scholes oracle in the zero-jump / zero-vol limits (see tests).
"""

import math

import numpy as np
from scipy import special
from stochpylib._lazy import integrate

from stochpylib._rng import as_generator as _rng
from stochpylib._parallel import parallel_paths
from stochpylib.levy_processes.levy import LevyProcess
from stochpylib.levy_processes.subordinators import (
    GammaSubordinator,
    InverseGaussianSubordinator,
)

__all__ = [
    "JumpDiffusion", "MertonJumpDiffusion", "KouJumpDiffusion", "BatesModel",
    "VarianceGammaProcess", "CGMYProcess", "NormalInverseGaussianProcess",
]


def _norm_cdf(x):
    return 0.5 * (1.0 + special.erf(x / math.sqrt(2.0)))


def _black_scholes_call(S, K, T, r, sigma):
    if T <= 0:
        return max(S - K, 0.0)
    if sigma <= 0:
        return max(S - K * math.exp(-r * T), 0.0)
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2)


def carr_madan_call(cf_log_price, S0, K, T, r, alpha=1.5, n_points=20_000,
                    v_max=200.0):
    """European call via Carr-Madan (1999) damped Fourier inversion.

    Integrates ``psi(v) = e^{-rT} phi(v - (alpha+1)i) / (alpha^2 + alpha
    - v^2 + i(2 alpha + 1) v)`` over ``v`` with trapezoid quadrature on a fine
    grid (no FFT needed for a single strike). ``cf_log_price(u)`` is the
    characteristic function of the *absolute* log-price ``ln S_T`` at
    maturity (it embeds ``ln S0`` in its drift term), so the damped Fourier
    variable ``k`` below must be the absolute log-strike ``ln K`` — not the
    log-moneyness ``ln(K/S0)`` — to match. Accurate for any model with an
    analytic cf; validated against Black-Scholes (exact), MC, and put-call
    parity in the tests.
    """
    k = math.log(K)
    v = np.linspace(1e-8, v_max, n_points)
    phi = cf_log_price(v - (alpha + 1.0) * 1j)
    psi = np.exp(-r * T) * phi \
        / (alpha ** 2 + alpha - v ** 2 + 1j * (2.0 * alpha + 1.0) * v)
    integrand = np.real(np.exp(-1j * v * k) * psi)
    integral = np.trapezoid(integrand, v) if hasattr(np, "trapezoid") \
        else np.trapz(integrand, v)
    return math.exp(-alpha * k) / math.pi * float(integral)


class JumpDiffusion(LevyProcess):
    """Base jump-diffusion: dX = b dt + sigma dW + dJ (compound Poisson).

    ``jump_sampler(n, rng)`` returns jump sizes; subclasses fix the family and
    the pricing formula. The state variable is the log-price by convention.
    """

    def __init__(self, b=0.0, sigma=0.2, jump_rate=0.0, jump_sampler=None,
                 jump_cf=None):
        super().__init__(b=b, sigma=sigma, jump_rate=jump_rate,
                         jump_sampler=jump_sampler, jump_cf=jump_cf)

    @parallel_paths("n_paths")
    def simulate_prices(self, S0, T, n_steps, n_paths=1, random_state=None):
        """Price paths ``S_t = S0 * exp(X_t)``; shape ``(n_paths, n_steps+1)``."""
        log_paths = self.simulate(T, n_steps, n_paths, random_state)
        return S0 * np.exp(log_paths)


class MertonJumpDiffusion(JumpDiffusion):
    """Merton (1976): lognormal jumps with closed-form European call.

    Under Q the log-jumps are Normal(jump_mean, jump_std) arriving at
    ``jump_rate``; the compensator ``k = exp(jump_mean + jump_std^2/2) - 1``
    is subtracted from the drift when ``martingale=True`` (default), making
    ``exp(X_t)`` a martingale under the risk-neutral measure.
    """

    def __init__(self, mu=0.0, sigma=0.2, jump_rate=1.0, jump_mean=-0.1,
                 jump_std=0.2, martingale=True):
        k = math.exp(jump_mean + 0.5 * jump_std ** 2) - 1.0
        b = mu - 0.5 * sigma ** 2 - jump_rate * k if martingale \
            else mu - 0.5 * sigma ** 2
        self.mu = float(mu)
        self.jump_mean = float(jump_mean)
        self.jump_std = float(jump_std)
        self.martingale = bool(martingale)

        def sampler(n, rng):
            return rng.normal(jump_mean, jump_std, n)

        def jump_cf(u):
            return np.exp(1j * u * jump_mean - 0.5 * jump_std ** 2 * u ** 2)

        super().__init__(b=b, sigma=sigma, jump_rate=jump_rate,
                         jump_sampler=sampler, jump_cf=jump_cf)

    def call_price(self, S0, K, T, r=0.0, series_terms=80):
        lam_T = self.jump_rate * T
        k = math.exp(self.jump_mean + 0.5 * self.jump_std ** 2) - 1.0
        b_rn = r - 0.5 * self.sigma ** 2 - self.jump_rate * k
        price = 0.0
        for n in range(series_terms + 1):
            if lam_T > 0:
                log_p = -lam_T + n * math.log(lam_T) - math.lgamma(n + 1)
            else:
                log_p = 0.0 if n == 0 else -np.inf
            if log_p == -np.inf:
                continue
            m_n = math.log(S0) + b_rn * T + n * self.jump_mean
            v_n = math.sqrt(self.sigma ** 2 * T + n * self.jump_std ** 2)
            if v_n <= 0:
                call_n = max(math.exp(m_n) - K, 0.0)
            else:
                d1 = (m_n + v_n ** 2 - math.log(K)) / v_n
                d2 = d1 - v_n
                call_n = math.exp(m_n + 0.5 * v_n ** 2) * _norm_cdf(d1) \
                    - K * _norm_cdf(d2)
            price += math.exp(log_p - r * T) * max(call_n, 0.0)
        return float(price)

    def call_price_mc(self, S0, K, T, r=0.0, n_paths=100_000, random_state=None):
        """Monte-Carlo cross-check returning an ``MCResult``.

        Uses the exact aggregate: the sum of n i.i.d. Normal jumps is
        Normal(n*jump_mean, n*jump_std^2), so no per-jump loop is needed.
        """
        from stochpylib.montecarlo._result import MCResult

        rng = _rng(random_state)
        x = self.b * T + self.sigma * math.sqrt(T) * rng.standard_normal(n_paths)
        n = rng.poisson(self.jump_rate * T, n_paths)
        x = x + n * self.jump_mean + np.sqrt(n) * self.jump_std \
            * rng.standard_normal(n_paths)
        payoff = np.maximum(S0 * np.exp(x) - K, 0.0)
        disc = math.exp(-r * T)
        est = float(disc * payoff.mean())
        se = float(disc * payoff.std(ddof=1) / math.sqrt(n_paths))
        return MCResult(est, se)


class KouJumpDiffusion(JumpDiffusion):
    """Kou (2002): double-exponential jumps with the series-call closed form.

    Log-jumps are Up with prob ``p_up`` (Exp(eta_up)) or Down with prob
    ``1 - p_up`` (-Exp(eta_down)); the martingale compensator uses the
    exponential-moment identities E[e^J] = p*eta_u/(eta_u-1) + (1-p)*eta_d/(eta_d+1).
    """

    def __init__(self, mu=0.0, sigma=0.2, jump_rate=1.0, eta_up=10.0,
                 eta_down=10.0, p_up=0.4, martingale=True):
        for eta in (eta_up, eta_down):
            if eta <= 0:
                raise ValueError("eta_up/eta_down must be positive")
        if not 0.0 <= p_up <= 1.0:
            raise ValueError("p_up must lie in [0, 1]")
        self.eta_up = float(eta_up)
        self.eta_down = float(eta_down)
        self.p_up = float(p_up)
        self.martingale = bool(martingale)
        e_pos = p_up * eta_up / (eta_up - 1.0)
        e_neg = (1.0 - p_up) * eta_down / (eta_down + 1.0)
        k = e_pos + e_neg - 1.0
        b = mu - 0.5 * sigma ** 2 - jump_rate * k if martingale \
            else mu - 0.5 * sigma ** 2
        self.mu = float(mu)

        def sampler(n, rng):
            up = rng.random(n) < p_up
            sizes = np.where(
                up,
                rng.exponential(1.0 / eta_up, n),
                -rng.exponential(1.0 / eta_down, n))
            return sizes

        def jump_cf(u):
            pos = p_up * eta_up / (eta_up - 1j * u)
            neg = (1.0 - p_up) * eta_down / (eta_down + 1j * u)
            return pos + neg

        super().__init__(b=b, sigma=sigma, jump_rate=jump_rate,
                         jump_sampler=sampler, jump_cf=jump_cf)

    def log_price_cf(self, S0, T, r=0.0):
        k = self.p_up * self.eta_up / (self.eta_up - 1) \
            + (1.0 - self.p_up) * self.eta_down / (self.eta_down + 1) - 1.0
        b_rn = r - 0.5 * self.sigma ** 2 - self.jump_rate * k

        def cf(u):
            u = np.asarray(u, dtype=complex)
            pos = self.p_up * self.eta_up / (self.eta_up - 1j * u)
            neg = (1.0 - self.p_up) * self.eta_down / (self.eta_down + 1j * u)
            jump = pos + neg - 1.0
            return np.exp(1j * u * (math.log(S0) + b_rn * T)
                          - 0.5 * self.sigma ** 2 * u ** 2 * T
                          + self.jump_rate * T * jump)

        return cf

    def call_price(self, S0, K, T, r=0.0, alpha=1.5, n_points=20_000,
                   v_max=200.0):
        """European call by Carr-Madan Fourier inversion of the exact Kou cf.

        Kou's published infinite-series form is equivalent; the Fourier route
        avoids restating its truncation constants and is validated against
        Monte Carlo and exact put-call parity in the tests.
        """
        return carr_madan_call(self.log_price_cf(S0, T, r), S0, K, T, r,
                               alpha=alpha, n_points=n_points, v_max=v_max)

    def call_price_mc(self, S0, K, T, r=0.0, n_paths=200_000, random_state=None):
        """Monte-Carlo cross-check returning an ``MCResult``."""
        from stochpylib.montecarlo._result import MCResult

        rng = _rng(random_state)
        x = self.b * T + self.sigma * math.sqrt(T) * rng.standard_normal(n_paths)
        n = rng.poisson(self.jump_rate * T, n_paths)
        up = rng.random(n.sum()) < self.p_up
        sizes = np.where(up, rng.exponential(1.0 / self.eta_up, n.sum()),
                         -rng.exponential(1.0 / self.eta_down, n.sum()))
        offsets = np.concatenate(([0], np.cumsum(n)[:-1]))
        x = x + np.array([sizes[o:o + ni].sum() if ni else 0.0
                          for o, ni in zip(offsets, n)])
        payoff = np.maximum(S0 * np.exp(x) - K, 0.0)
        disc = math.exp(-r * T)
        return MCResult(float(disc * payoff.mean()),
                        float(disc * payoff.std(ddof=1) / math.sqrt(n_paths)))


class BatesModel:
    """Bates (1996): Heston stochastic volatility plus Merton lognormal jumps.

    Variance follows the CIR process; the log-price integrates sigma_t dW1 with correlated
    Brownian (rho) plus compound-Poisson lognormal jumps. ``simulate(scheme="exact")`` (default)
    samples the variance exactly from its noncentral chi-square transition (so it is non-negative
    for every step size and Feller condition) and advances the log-price with the
    Broadie-Kaya decomposition using the trapezoid rule for the integrated variance;
    ``scheme="euler"`` is the full-truncation Euler scheme. ``antithetic=True`` pairs every path
    with one that flips the sign of the price-innovation normals (variance and jump draws are shared).
    ``characteristic_function(u, T)`` is the exact cf of ``ln S_T`` (Heston x Merton), usable with
    :func:`carr_madan_call`; ``call_price_mc`` returns an ``MCResult``.
    """

    def __init__(self, S0=100.0, v0=0.04, kappa=2.0, theta=0.04, xi=0.3,
                 rho=-0.7, r=0.05, jump_rate=1.0, jump_mean=-0.1,
                 jump_std=0.15):
        if v0 <= 0 or theta <= 0:
            raise ValueError("v0 and theta must be positive")
        if not -1.0 <= rho <= 1.0:
            raise ValueError("rho must lie in [-1, 1]")
        self.S0 = float(S0)
        self.v0 = float(v0)
        self.kappa = float(kappa)
        self.theta = float(theta)
        self.xi = float(xi)
        self.rho = float(rho)
        self.r = float(r)
        self.jump_rate = float(jump_rate)
        self.jump_mean = float(jump_mean)
        self.jump_std = float(jump_std)

    def characteristic_function(self, u, T):
        """``E exp(i u ln S_T)`` under the risk-neutral dynamics."""
        u = np.asarray(u, dtype=complex)
        kap, th, xi, rho, v0 = self.kappa, self.theta, self.xi, self.rho, self.v0
        beta = kap - rho * xi * 1j * u
        d = np.sqrt(beta ** 2 + xi ** 2 * (1j * u + u ** 2))
        g = (beta - d) / (beta + d)
        edt = np.exp(-d * T)
        heston = (1j * u * (math.log(self.S0) + self.r * T)
                  + kap * th / xi ** 2 * ((beta - d) * T - 2.0 * np.log((1 - g * edt) / (1 - g)))
                  + v0 / xi ** 2 * (beta - d) * (1 - edt) / (1 - g * edt))
        k = math.exp(self.jump_mean + 0.5 * self.jump_std ** 2) - 1.0
        jump_cf = np.exp(1j * u * self.jump_mean - 0.5 * self.jump_std ** 2 * u ** 2)
        jumps = self.jump_rate * T * (jump_cf - 1.0 - 1j * u * k)
        return np.exp(heston + jumps)

    @parallel_paths("n_paths")
    def simulate(self, T, n_steps, n_paths=1, random_state=None, scheme="exact",
                 antithetic=False):
        """Return ``(price_paths, var_paths)`` of shape ``(n_paths, n_steps+1)``."""
        if scheme not in ("exact", "euler"):
            raise ValueError("scheme must be 'exact' or 'euler'")
        if antithetic and (n_paths % 2 or scheme != "exact"):
            raise ValueError("antithetic=True needs scheme='exact' and an even n_paths")
        rng = _rng(random_state)
        dt = T / n_steps
        S = np.empty((n_paths, n_steps + 1))
        v = np.empty((n_paths, n_steps + 1))
        S[:, 0] = self.S0
        v[:, 0] = self.v0
        k = math.exp(self.jump_mean + 0.5 * self.jump_std ** 2) - 1.0
        base = n_paths // 2 if antithetic else n_paths
        exact = scheme == "exact"
        if exact:
            e_kdt = math.exp(-self.kappa * dt)
            c = self.xi ** 2 * (1.0 - e_kdt) / (4.0 * self.kappa)
            dof = 4.0 * self.kappa * self.theta / self.xi ** 2
        for i in range(n_steps):
            n_jumps = rng.poisson(self.jump_rate * dt, base)
            jumps = n_jumps * self.jump_mean + np.sqrt(n_jumps) * self.jump_std                 * rng.standard_normal(base)
            z = rng.standard_normal(base)
            if exact:
                vi = v[:base, i]
                v_next = c * rng.noncentral_chisquare(dof, np.maximum(vi * e_kdt / c, 1e-300))
                integ = 0.5 * dt * (vi + v_next)
                mean_inc = (self.r - self.jump_rate * k) * dt - 0.5 * integ                     + self.rho / self.xi * (v_next - vi - self.kappa * self.theta * dt
                                            + self.kappa * integ)
                shock = np.sqrt((1.0 - self.rho ** 2) * integ) * z
            else:
                z2 = rng.standard_normal(base)
                vi = np.maximum(v[:base, i], 0.0)
                v_next = v[:base, i] + self.kappa * (self.theta - vi) * dt                     + self.xi * np.sqrt(vi * dt) * (self.rho * z + math.sqrt(1 - self.rho ** 2) * z2)
                mean_inc = (self.r - 0.5 * vi - self.jump_rate * k) * dt
                shock = np.sqrt(vi * dt) * z
            if antithetic:
                inc = np.concatenate([mean_inc + shock + jumps, mean_inc - shock + jumps])
                v[:, i + 1] = np.concatenate([v_next, v_next])
            else:
                inc = mean_inc + shock + jumps
                v[:, i + 1] = v_next
            S[:, i + 1] = S[:, i] * np.exp(inc)
        return S, v

    def call_price_mc(self, K, T, n_paths=100_000, n_steps=100,
                      random_state=None, scheme="exact", antithetic=False):
        from stochpylib.montecarlo._result import MCResult

        S, _ = self.simulate(T, n_steps, n_paths, random_state, scheme=scheme,
                             antithetic=antithetic)
        payoff = np.maximum(S[:, -1] - K, 0.0)
        disc = math.exp(-self.r * T)
        if antithetic:
            half = n_paths // 2
            pair = 0.5 * (payoff[:half] + payoff[half:])
            return MCResult(float(disc * pair.mean()),
                            float(disc * pair.std(ddof=1) / math.sqrt(half)))
        return MCResult(float(disc * payoff.mean()),
                        float(disc * payoff.std(ddof=1) / math.sqrt(n_paths)))


class VarianceGammaProcess(LevyProcess):
    """Variance-Gamma process: Brownian motion time-changed by a gamma
    subordinator, with drift theta per unit gamma time.

    Closed-form characteristic function (unit mean-subordinated form):
    ``exp(t * (i u theta_bar - 0.5 sigma^2 u^2) ... )`` — implemented in the
    standard VG parameterization ``E[exp(iu X_t)] = (1 - i*u*nu*theta +
    0.5*sigma^2*nu*u^2)^(-t/nu)`` with drift ``theta_bar = theta``.
    """

    def __init__(self, sigma=0.2, nu=0.5, theta=0.0):
        if sigma <= 0 or nu <= 0:
            raise ValueError("sigma and nu must be positive")
        self.sigma = float(sigma)
        self.nu = float(nu)
        self.theta = float(theta)
        self._gamma = GammaSubordinator(rate=1.0 / nu, scale=nu)

    def _increment(self, dt, rng):
        gamma_t = self._gamma._increment(dt, rng)
        return self.theta * gamma_t \
            + self.sigma * np.sqrt(gamma_t) * rng.standard_normal()

    def characteristic_function(self, u, t):
        u = np.asarray(u, dtype=float)
        return (1.0 - 1j * u * self.theta * self.nu
                + 0.5 * self.sigma ** 2 * self.nu * u ** 2) ** (-t / self.nu)


class CGMYProcess:
    """CGMY (Carr-Geman-Madan-Yor) pure-jump Levy process with Levy density
    ``C e^{-M x} x^{-1-Y}`` for ``x > 0`` and ``C e^{-G |x|} |x|^{-1-Y}`` for ``x < 0``.

    Closed-form characteristic exponent
    ``C * Gamma(-Y) [(M - iu)^Y - M^Y + (G + iu)^Y - G^Y]`` per unit time (the ``Y = 1`` limit
    ``C [(M-iu) ln(M-iu) - M ln M + (G+iu) ln(G+iu) - G ln G]`` is used within ``1e-9`` of 1).
    Simulation truncates the jumps below ``jump_floor`` (compound Poisson above it) and
    replaces the small jumps by their mean drift for ``Y < 1`` or, for ``1 <= Y < 2``, by a Gaussian of the
    small-jump variance plus the exact mean drift (Asmussen & Rosinski 2001), so every
    ``Y`` in ``(0, 2)`` is simulable. ``jump_floor=None`` picks ``1e-4`` for ``Y < 1`` and
    ``1e-2`` for ``Y >= 1`` (the jump intensity grows like ``floor^-Y``).
    """

    def __init__(self, C=1.0, G=5.0, M=5.0, Y=0.5, jump_floor=None):
        if C <= 0 or G <= 0 or M <= 0:
            raise ValueError("C, G, M must be positive")
        if not 0.0 < Y < 2.0:
            raise ValueError("Y must lie in (0, 2)")
        if Y >= 1.0 and M <= 1.0:
            raise ValueError("M > 1 required when Y >= 1")
        self.C = float(C)
        self.G = float(G)
        self.M = float(M)
        self.Y = float(Y)
        self.jump_floor = float(jump_floor) if jump_floor is not None \
            else (1e-4 if Y < 1.0 else 1e-2)
        self._grids = {}

    def characteristic_exponent(self, u):
        u = np.asarray(u, dtype=float)
        if abs(self.Y - 1.0) < 1e-9:
            a, b = self.M - 1j * u, self.G + 1j * u
            return self.C * (a * np.log(a) - self.M * np.log(self.M)
                             + b * np.log(b) - self.G * np.log(self.G))
        return self.C * special.gamma(-self.Y) * (
            (self.M - 1j * u) ** self.Y - self.M ** self.Y
            + (self.G + 1j * u) ** self.Y - self.G ** self.Y)

    def characteristic_function(self, u, t):
        return np.exp(t * self.characteristic_exponent(u))

    def mean_rate(self):
        """``E X_1``: ``C Gamma(1-Y) (M^(Y-1) - G^(Y-1))`` (``C ln(G/M)`` at ``Y = 1``)."""
        if abs(self.Y - 1.0) < 1e-9:
            return self.C * math.log(self.G / self.M)
        return self.C * special.gamma(1.0 - self.Y) * (self.M ** (self.Y - 1.0)
                                                       - self.G ** (self.Y - 1.0))

    def _side_intensity_and_mean(self, lam):
        """Intensity above ``jump_floor`` and the mean of the jumps above it for one Levy side
        ``nu(dx) = C e^{-lam x} x^{-1-Y} dx`` (x > 0); both include the factor ``C``."""
        from stochpylib.levy_processes.subordinators import upper_gamma_negative

        eps = self.jump_floor
        intensity = self.C * lam ** self.Y * upper_gamma_negative(-self.Y, lam * eps)
        if abs(self.Y - 1.0) < 1e-9:
            mean = self.C * special.exp1(lam * eps)
        else:
            mean = self._mean_above_floor(lam)
        return intensity, mean

    def _mean_above_floor(self, lam):
        """``int_eps^inf x nu(dx) = C lam^(Y-1) Gamma(1-Y, lam eps)`` for any ``Y`` (``Y > 1``
        needs the negative-shape incomplete gamma)."""
        from stochpylib.levy_processes.subordinators import upper_gamma_negative

        s = 1.0 - self.Y
        if s > 0:
            g = special.gamma(s) * special.gammaincc(s, lam * self.jump_floor)
        else:
            g = upper_gamma_negative(s, lam * self.jump_floor)
        return self.C * lam ** (self.Y - 1.0) * g

    def _small_jump_variance(self):
        """``int_0^eps x^2 nu(dx)`` summed over both sides."""
        eps, a = self.jump_floor, 2.0 - self.Y
        return self.C * sum(lam ** (self.Y - 2.0) * special.gamma(a) * special.gammainc(a, lam * eps)
                            for lam in (self.M, self.G))

    def _jump_grid(self, lam):
        if lam not in self._grids:
            x_max = max(self.jump_floor * 4000.0, 10.0 / lam)
            # Log-spaced + cumulative trapezoid: a linear grid biases the mean (see
            # TemperingSubordinator._jump_quantile_grid).
            x = np.logspace(np.log10(self.jump_floor), np.log10(x_max), 8192)
            logd = -lam * x + (-1.0 - self.Y) * np.log(x)
            d = np.exp(logd - logd.max())
            cdf = integrate.cumulative_trapezoid(d, x, initial=0.0)
            cdf /= cdf[-1]
            self._grids[lam] = (x, cdf)
        return self._grids[lam]

    def _increment(self, dt, rng):
        total = 0.0
        kept_mean = 0.0
        for lam, sign in ((self.M, 1.0), (self.G, -1.0)):
            intensity, kept = self._side_intensity_and_mean(lam)
            n = rng.poisson(dt * intensity)
            if n:
                x_grid, cdf = self._jump_grid(lam)
                jumps = np.interp(rng.random(n), cdf, x_grid)
                total += sign * float(jumps.sum())
            kept_mean += sign * kept
        total += dt * (self.mean_rate() - kept_mean)
        if self.Y >= 1.0:
            total += math.sqrt(dt * self._small_jump_variance()) * float(rng.standard_normal())
        return float(total)

    @parallel_paths("n_paths")
    def simulate(self, T, n_steps, n_paths=1, random_state=None):
        rng = _rng(random_state)
        dt = float(T) / n_steps
        incs = np.array([[self._increment(dt, rng) for _ in range(n_steps)]
                         for _ in range(n_paths)])
        paths = np.empty((n_paths, n_steps + 1))
        paths[:, 0] = 0.0
        np.cumsum(incs, axis=1, out=paths[:, 1:])
        return paths


class NormalInverseGaussianProcess:
    """NIG process: Brownian motion with drift subordinated by an inverse
    Gaussian clock.

    Closed-form characteristic function
    ``exp(t * delta * (sqrt(alpha^2 - (beta + iu)^2) - sqrt(alpha^2 - beta^2)))``.
    Simulation is exact subordination through the library's native IG sampler.
    """

    def __init__(self, alpha=5.0, beta=-1.0, delta=1.0):
        if alpha <= abs(beta):
            raise ValueError("alpha must exceed |beta|")
        if delta <= 0:
            raise ValueError("delta must be positive")
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.delta = float(delta)
        # IG clock with E[T_t] = t: increments IG(mu=dt, lam=delta^2 * dt)
        self._clock = InverseGaussianSubordinator(lam=delta ** 2)

    def _increment(self, dt, rng):
        tau = self._clock._increment(dt, rng)
        return self.beta * self.delta ** 2 * tau \
            + self.delta * np.sqrt(tau) * rng.standard_normal()

    def characteristic_function(self, u, t):
        u = np.asarray(u, dtype=float)
        a2 = self.alpha ** 2
        return np.exp(t * self.delta * (
            np.sqrt(np.maximum(a2 - (self.beta + 1j * u) ** 2, 0.0) + 0j)
            - math.sqrt(a2 - self.beta ** 2)))

    @parallel_paths("n_paths")
    def simulate(self, T, n_steps, n_paths=1, random_state=None):
        rng = _rng(random_state)
        dt = float(T) / n_steps
        incs = np.array([[self._increment(dt, rng) for _ in range(n_steps)]
                         for _ in range(n_paths)])
        paths = np.empty((n_paths, n_steps + 1))
        paths[:, 0] = 0.0
        np.cumsum(incs, axis=1, out=paths[:, 1:])
        return paths

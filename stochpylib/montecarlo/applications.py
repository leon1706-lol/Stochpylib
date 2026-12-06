"""Application-level Monte Carlo tools built on the simulation/variance-reduction core."""

import numpy as np
from dataclasses import dataclass

from stochpylib import _config
from stochpylib._config import _UNSET
from stochpylib._parallel import parallelizable
from stochpylib._rng import as_generator as _rng
from stochpylib.montecarlo._result import MCResult
from stochpylib.montecarlo.simulation import crude_mc
from stochpylib.montecarlo.variance_reduction import AntitheticVariates

__all__ = [
    "MonteCarloIntegration",
    "pi_estimation",
    "option_pricing_mc",
    "risk_analysis",
    "RiskResult",
    "reliability_mc",
    "sensitivity_analysis",
]


class MonteCarloIntegration:
    """Integral over a box via plain MC or a low-discrepancy sequence."""

    def __init__(self, integrand, bounds=None, method="crude", sequence="sobol",
                 random_state=None):
        self.integrand = integrand
        self.bounds = bounds
        self.method = method
        self.sequence = sequence
        self.random_state = random_state

    def estimate(self, n=100_000):
        if self.method == "qmc":
            from stochpylib.montecarlo.simulation import quasi_montecarlo

            dim = 1 if self.bounds is None else np.asarray(self.bounds).shape[0]
            return quasi_montecarlo(self.integrand, dim=dim, n=n, sequence=self.sequence,
                                    bounds=self.bounds, random_state=self.random_state)
        if self.bounds is None:
            dim = 1
        else:
            dim = np.asarray(self.bounds).shape[0]
        return crude_mc(self.integrand, n=n, dim=dim, bounds=self.bounds,
                        random_state=self.random_state)


@parallelizable("n")
def pi_estimation(n=1_000_000, random_state=None, dtype=_UNSET, backend=_UNSET):
    """Estimate pi by sampling the unit square and counting quarter-circle hits.

    ``dtype``/``backend`` default to the performance options (float64, numpy): float32 draws
    halve memory, a GPU backend generates and counts on the device; the hit count and the
    estimate are always accumulated exactly."""
    rng = _rng(random_state)
    dt = _config.np_dtype(dtype)
    gb = _config.resolve_backend(backend)
    if gb is not None:
        from stochpylib.utils.performance import GPUBackend
        gb = gb if isinstance(gb, GPUBackend) else GPUBackend(gb)
        pts = gb.uniform((n, 2), random_state=rng)
        hits = int((pts[:, 0] ** 2 + pts[:, 1] ** 2 <= 1.0).sum())
    else:
        pts = rng.uniform(size=(n, 2)) if dt == np.float64 else rng.random((n, 2), dtype=dt)
        hits = np.sum(pts[:, 0] ** 2 + pts[:, 1] ** 2 <= 1.0)
    p_hat = hits / n
    se = float(np.sqrt(p_hat * (1 - p_hat) / n))
    return MCResult(estimate=4.0 * p_hat, std_error=4.0 * se, n_samples=n,
                    method="pi_estimation")


@parallelizable("n", even=True)
def option_pricing_mc(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, n=100_000,
                      kind="call", antithetic=True, random_state=None, backend=_UNSET, dtype=_UNSET):
    """European option price under GBM via Monte Carlo (antithetic by default).

    ``backend`` unset follows the performance options (numpy by default). Passing
    ``backend=None`` forces the numpy formula; a device name or
    :class:`~stochpylib.utils.GPUBackend` moves the exp/arithmetic to that device (the draws
    still come from numpy's ``Generator`` unless the backend uses its native RNG). ``dtype``
    float32 halves memory; the payoff mean/SE are always accumulated in float64.
    """
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    backend = _config.resolve_backend(backend)
    dt = _config.np_dtype(dtype)
    gb = None
    if backend is not None:
        from stochpylib.utils.performance import GPUBackend
        gb = backend if isinstance(backend, GPUBackend) else GPUBackend(backend)
    if antithetic:
        av = AntitheticVariates(n_simulations=n, random_state=random_state)
        m = n // 2
        if gb is None:
            z = av.rng.standard_normal(m, dtype=dt)
            up = S * np.exp((r - sigma**2 / 2) * T + sigma * np.sqrt(T) * z)
            down = S * np.exp((r - sigma**2 / 2) * T - sigma * np.sqrt(T) * z)
        else:
            z = gb.standard_normal((m,), random_state=av.rng)
            up = gb.to_numpy(S * gb.exp((r - sigma**2 / 2) * T + sigma * np.sqrt(T) * z))
            down = gb.to_numpy(S * gb.exp((r - sigma**2 / 2) * T - sigma * np.sqrt(T) * z))
        if kind == "call":
            payoffs = 0.5 * (np.maximum(up - K, 0) + np.maximum(down - K, 0))
        else:
            payoffs = 0.5 * (np.maximum(K - up, 0) + np.maximum(K - down, 0))
        disc = np.exp(-r * T)
        est = disc * float(payoffs.mean(dtype=np.float64))
        se = disc * float(np.std(payoffs, ddof=1, dtype=np.float64) / np.sqrt(m))
        return MCResult(estimate=est, std_error=se, n_samples=n,
                        method=f"mc-{kind}-antithetic")
    rng = _rng(random_state)
    if gb is None:
        z = rng.standard_normal(n, dtype=dt)
        terminal = S * np.exp((r - sigma**2 / 2) * T + sigma * np.sqrt(T) * z)
    else:
        z = gb.standard_normal((n,), random_state=rng)
        terminal = gb.to_numpy(S * gb.exp((r - sigma**2 / 2) * T + sigma * np.sqrt(T) * z))
    if kind == "call":
        payoffs = np.maximum(terminal - K, 0)
    else:
        payoffs = np.maximum(K - terminal, 0)
    disc = np.exp(-r * T)
    return MCResult(estimate=disc * float(payoffs.mean(dtype=np.float64)),
                    std_error=disc * float(np.std(payoffs, ddof=1, dtype=np.float64) / np.sqrt(n)),
                    n_samples=n, method=f"mc-{kind}")


@dataclass
class RiskResult(MCResult):
    """Value-at-Risk result carrying the accompanying expected shortfall."""

    expected_shortfall: float = float("nan")


def _quantile_se(losses, q, alpha):
    """Asymptotic standard error of a sample quantile: ``sqrt(alpha (1 - alpha) / n) / f(q)`` with
    the density at ``q`` taken from a central difference of the empirical cdf over a ``n^(-1/3)``-scaled window."""
    n = len(losses)
    h = max(float(np.std(losses)) * n ** (-1.0 / 3.0), 1e-12)
    dens = (np.mean(losses <= q + h) - np.mean(losses <= q - h)) / (2.0 * h)
    return float(np.sqrt(alpha * (1.0 - alpha) / n) / dens) if dens > 0 else float("nan")


def risk_analysis(samples, alpha=0.95, method="historical", horizon=1, n_sims=10_000,
                  random_state=None):
    """VaR/ES from a 1-D array of P&L or returns (loss = negative outcome).

    ``method="historical"`` (default): the quantile of the observed losses. ``method="filtered"``:
    filtered historical simulation (Barone-Adesi, Giannopoulos & Vosper 1999) -- a GARCH(1,1) with a
    constant mean is fitted to ``samples`` (a time-ordered series), its standardised residuals are
    bootstrapped through the fitted variance recursion for ``horizon`` steps and ``n_sims`` paths, so
    the risk figure reflects the *current* volatility rather than the sample average.

    Returns a :class:`RiskResult`: ``estimate`` is the alpha-VaR (the quantile of the loss
    distribution), ``std_error`` its asymptotic quantile standard error, ``extras['expected_shortfall']``
    the mean loss beyond VaR; filtered results also carry ``extras['sigma_forecast']`` (the one-step
    volatility used) and ``extras['horizon']``.
    """
    arr = np.asarray(samples, dtype=float).reshape(-1)
    extras = {"alpha": alpha}
    if method == "historical":
        losses = -arr
    elif method == "filtered":
        from stochpylib.timeseries import GARCH

        rng = _rng(random_state)
        garch = GARCH(1, 1, mean="const").fit(arr)
        z = garch.standardized_residuals()
        e_last, s2_last = float(garch.residuals()[-1]), float(garch.sigma2_[-1])
        s2 = float(garch._one_step_ahead_variance(e_last, s2_last))
        extras["sigma_forecast"] = float(np.sqrt(s2))
        extras["horizon"] = int(horizon)
        ret = np.zeros(int(n_sims))
        s2 = np.full(int(n_sims), s2)
        for _ in range(int(horizon)):
            e = np.sqrt(s2) * rng.choice(z, size=int(n_sims))
            ret += garch.mu_ + e
            s2 = garch._one_step_ahead_variance(e, s2)
        losses = -ret
    else:
        raise ValueError("method must be 'historical' or 'filtered'")
    q = float(np.quantile(losses, alpha))
    tail = losses[losses >= q]
    es = float(tail.mean()) if len(tail) else q
    extras["expected_shortfall"] = es
    res = RiskResult(
        estimate=q, std_error=_quantile_se(losses, q, alpha), n_samples=len(losses), method=method,
        extras=extras,
    )
    res.expected_shortfall = es
    return res


@parallelizable("n")
def reliability_mc(performance_fn, input_distributions, threshold=0.0, n=100_000,
                   random_state=None):
    """Failure probability ``P(performance_fn(X) <= threshold)``.

    ``input_distributions`` is a list of stochpylib ``Distribution`` objects (their
    ``.rvs()`` supplies independent inputs).
    """
    rng = _rng(random_state)
    draws = [np.atleast_1d(d.rvs(n, random_state=rng)).astype(float) for d in input_distributions]
    X = np.column_stack(draws)
    g = np.asarray(performance_fn(X), dtype=float).reshape(-1)
    failed = int(np.sum(g <= threshold))
    p_hat = failed / n
    if 0 < failed < n:
        se = float(np.sqrt(p_hat * (1 - p_hat) / n))
    else:
        se = float("nan")
    return MCResult(estimate=p_hat, std_error=se, n_samples=n, method="reliability_mc",
                    extras={"failures": failed})


def sensitivity_analysis(fn, input_distributions, n=100_000, method="correlation",
                         random_state=None):
    """First-order input sensitivity via output correlation.

    Samples each input independently from its distribution, evaluates ``fn``, and reports
    Pearson and Spearman correlations between every input and the output.
    """
    from stochpylib.experimental_design._common import _pearson, _spearman

    rng = _rng(random_state)
    cols = [np.atleast_1d(d.rvs(n, random_state=rng)).astype(float) for d in input_distributions]
    X = np.column_stack(cols)
    y = np.asarray(fn(X), dtype=float).reshape(-1)
    out = {}
    for j, _ in enumerate(cols):
        out[j] = {"pearson": _pearson(X[:, j], y), "spearman": _spearman(X[:, j], y)}
    return out

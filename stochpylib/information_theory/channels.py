"""Channel capacity, information gain, transfer entropy."""

import numpy as np

from stochpylib.information_theory._base import _safe_log2, _normalise
from stochpylib.information_theory.mutual_info import MutualInformation
from stochpylib.information_theory.entropy import Entropy, ConditionalEntropy

__all__ = [
    "ChannelCapacity", "InformationGain", "TransferEntropy",
    "DirectedInformation", "SymbolicTransferEntropy",
]


def _blahut_arimoto(P, tol=1e-12, max_iter=100_000):
    """Capacity (bits) and optimal input law of a discrete memoryless channel ``P[x, y] = p(y|x)``
    by the Blahut-Arimoto iteration (the duality gap ``max_x D(P_x || q) - sum_x r_x D(P_x || q)``
    bounds the error and stops the loop)."""
    P = np.asarray(P, dtype=float)
    if P.ndim != 2 or np.any(P < 0) or not np.allclose(P.sum(axis=1), 1.0, atol=1e-8):
        raise ValueError("channel_matrix must be a row-stochastic (inputs x outputs) matrix")
    n_in = P.shape[0]
    r = np.full(n_in, 1.0 / n_in)
    logP = np.where(P > 0, np.log2(np.maximum(P, 1e-300)), 0.0)
    cap = 0.0
    for _ in range(max_iter):
        q = r @ P
        d = np.sum(P * (logP - np.log2(np.maximum(q, 1e-300))[None, :]), axis=1)
        lower = float(r @ d)
        upper = float(np.max(d))
        cap = lower
        if upper - lower < tol:
            break
        r = r * np.exp2(d)
        r /= r.sum()
    return cap, r


class ChannelCapacity:
    """Capacity of a discrete memoryless channel.

    ``channel_type`` ``"BSC"`` (``crossover_prob``) and ``"BEC"`` (``erasure_prob``) use their closed
    forms; ``"Z"`` (``crossover_prob`` = P(1 -> 0), input 0 is received intact) uses
    ``log2(1 + (1 - p) p^(p / (1 - p)))``; ``"matrix"`` takes any row-stochastic
    ``channel_matrix[x, y] = p(y | x)`` and runs Blahut-Arimoto. ``input_distribution_`` holds the
    capacity-achieving input law for the matrix and Z channels.
    """

    def __init__(self, channel_type="BSC", crossover_prob=None,
                 erasure_prob=None, channel_matrix=None):
        self.channel_type = channel_type.upper()
        self.p = float(crossover_prob) if crossover_prob is not None else None
        self.e = float(erasure_prob) if erasure_prob is not None else None
        self.channel_matrix = None if channel_matrix is None else np.asarray(channel_matrix, float)

    def fit(self):
        if self.channel_type == "BSC":
            p = self.p
            self.capacity_ = 1.0 - (
                -p * np.log2(max(p, 1e-300)) -
                (1 - p) * np.log2(max(1 - p, 1e-300)))
        elif self.channel_type == "BEC":
            e = self.e
            self.capacity_ = 1.0 - e
        elif self.channel_type == "Z":
            p = self.p
            if not 0.0 <= p < 1.0:
                raise ValueError("crossover_prob must be in [0, 1) for the Z channel")
            self.capacity_ = 1.0 if p == 0.0 else float(np.log2(1.0 + (1.0 - p) * p ** (p / (1.0 - p))))
            q1 = 1.0 / ((1.0 - p) * (1.0 + 2.0 ** (_h2(p) / (1.0 - p))))
            self.input_distribution_ = np.array([1.0 - q1, q1])
        elif self.channel_type == "MATRIX":
            if self.channel_matrix is None:
                raise ValueError("channel_type='matrix' needs channel_matrix=")
            self.capacity_, self.input_distribution_ = _blahut_arimoto(self.channel_matrix)
        else:
            raise ValueError(f"unsupported channel type {self.channel_type!r}")
        self.capacity_ = max(self.capacity_, 0.0)
        self.result_ = self.capacity_
        return self

    @classmethod
    def compute(cls, channel_type="BSC", **kw):
        return cls(channel_type=channel_type, **kw).fit().result_


def _h2(p):
    p = float(p)
    return 0.0 if p in (0.0, 1.0) else -p * np.log2(p) - (1 - p) * np.log2(1 - p)


class InformationGain:
    """Information gain IG(Y|X) = H(Y) - H(Y|X)."""

    def __init__(self, bins=0):
        self.bins = int(bins)

    def fit(self, x, y):
        y_arr = np.asarray(y).ravel()
        _, counts = np.unique(y_arr, return_counts=True)
        hy = Entropy().fit(counts).result_
        ce = ConditionalEntropy()
        if self.bins > 0:
            ce.bins = self.bins
        ce.fit(y_arr, x)
        self.result_ = max(hy - ce.result_, 0.0)
        self.h_y_ = hy
        self.h_y_given_x_ = ce.result_
        return self

    @classmethod
    def compute(cls, x, y, **kw):
        return cls(**kw).fit(x, y).result_


def _embed_series(series, lag=1, dim=2):
    """Create delay embedding: rows are [X_t-lag*(dim-1), ..., X_t]."""
    s = np.asarray(series, dtype=float).ravel()
    n = len(s)
    if n < lag * (dim - 1) + 2:
        raise ValueError("series too short for embedding")
    cols = [s[lag * (dim - 1 - j): n - lag * j] for j in range(dim)]
    return np.column_stack(cols)


class TransferEntropy:
    """Transfer entropy ``TE_{X->Y}(lag) = I(Y_{t+lag}; X_t | Y_t)``: the reduction in uncertainty
    about the future of ``Y`` given its past that is attributable to the past of ``X``.

    ``method="binned"`` discretises with ``n_bins`` bins -- ``binning="equal_width"`` (default) or
    ``"equal_frequency"`` (quantile edges) -- and uses the plug-in conditional mutual information;
    ``method="ksg"`` is the Frenzel-Pompe (2007) k-nearest-neighbour estimator (Chebyshev metric,
    ``k`` neighbours) with no discretisation. With ``n_shuffles > 0`` the source is permuted that
    many times: ``bias_`` is the mean surrogate value, ``raw_`` the uncorrected estimate,
    ``result_ = raw_ - bias_`` and ``pvalue_`` the permutation p-value of ``raw_``.
    """

    def __init__(self, lag=1, n_bins=8, method="binned", k=4, binning="equal_width",
                 n_shuffles=0, random_state=None):
        if method not in ("binned", "ksg"):
            raise ValueError("method must be 'binned' or 'ksg'")
        if binning not in ("equal_width", "equal_frequency"):
            raise ValueError("binning must be 'equal_width' or 'equal_frequency'")
        self.lag = int(lag)
        self.n_bins = int(n_bins)
        self.method = method
        self.k = int(k)
        self.binning = binning
        self.n_shuffles = int(n_shuffles)
        self.random_state = random_state

    def _discretise(self, v):
        if self.binning == "equal_frequency":
            edges = np.quantile(v, np.linspace(0.0, 1.0, self.n_bins + 1))
        else:
            edges = np.histogram_bin_edges(v, bins=self.n_bins)
        return np.clip(np.searchsorted(edges[1:-1], v, side="right"), 0, self.n_bins - 1)

    def _estimate(self, x_past, y_now, y_past, discrete):
        if discrete:
            return ConditionalMutualInfoLite().fit(x_past, y_now, y_past)
        return _ksg_cmi(x_past, y_now, y_past, self.k)

    def fit(self, x, y):
        from stochpylib._rng import as_generator
        x_s = np.asarray(x, dtype=float).ravel()
        y_s = np.asarray(y, dtype=float).ravel()
        L = self.lag
        n = len(x_s) - L
        if n <= 0:
            raise ValueError("series too short")
        discrete = self.method == "binned"
        if discrete:
            xd, yd = self._discretise(x_s), self._discretise(y_s)
            x_past, y_now, y_past = xd[:n], yd[L:], yd[:n]
        else:
            x_past, y_now, y_past = x_s[:n], y_s[L:], y_s[:n]
        raw = float(self._estimate(x_past, y_now, y_past, discrete))
        self.raw_ = raw
        if self.n_shuffles > 0:
            rng = as_generator(self.random_state)
            sur = np.array([self._estimate(x_past[rng.permutation(n)], y_now, y_past, discrete)
                            for _ in range(self.n_shuffles)])
            self.surrogates_ = sur
            self.bias_ = float(sur.mean())
            self.pvalue_ = float((1 + np.sum(sur >= raw)) / (self.n_shuffles + 1))
            self.result_ = raw - self.bias_
        else:
            self.bias_ = 0.0
            self.pvalue_ = None
            self.result_ = max(raw, 0.0) if discrete else raw
        return self

    @classmethod
    def compute(cls, x, y, lag=1, n_bins=8, **kw):
        return cls(lag=lag, n_bins=n_bins, **kw).fit(x, y).result_


def _ksg_cmi(x, y, z, k):
    """Frenzel-Pompe k-NN estimate (bits) of ``I(X; Y | Z)`` with the Chebyshev metric."""
    from scipy import special

    from stochpylib import _neighbors

    X, Y, Z = (np.asarray(v, dtype=float).reshape(len(v), -1) for v in (x, y, z))
    joint = np.hstack([X, Y, Z])
    eps, _ = _neighbors.knn(joint, k, metric="chebyshev")
    r = eps[:, -1]
    n_xz = _neighbors.count_within(np.hstack([X, Z]), r, metric="chebyshev")
    n_yz = _neighbors.count_within(np.hstack([Y, Z]), r, metric="chebyshev")
    n_z = _neighbors.count_within(Z, r, metric="chebyshev")
    nats = special.digamma(k) - np.mean(special.digamma(n_xz + 1) + special.digamma(n_yz + 1)
                                        - special.digamma(n_z + 1))
    return float(nats / np.log(2.0))


class ConditionalMutualInfoLite:
    """Fast CMI from integer-encoded discrete variables."""

    def fit(self, xs, ys, zs):
        n = len(xs)
        uz = np.unique(zs)
        cmi = 0.0
        for zv in uz:
            mask = zs == zv
            frac = mask.sum() / n
            sub_x = xs[mask]
            sub_y = ys[mask]
            if len(sub_x) < 2:
                continue
            ux = np.unique(sub_x)
            uy = np.unique(sub_y)
            xi = np.searchsorted(ux, sub_x)
            yi = np.searchsorted(uy, sub_y)
            table = np.zeros((len(ux), len(uy)))
            np.add.at(table, (xi, yi), 1.0)
            pxy = table / table.sum()
            px = pxy.sum(axis=1)[pxy.sum(axis=1) > 0]
            py = pxy.sum(axis=0)[pxy.sum(axis=0) > 0]
            pxy_nz = pxy[pxy > 0]
            hx = -np.sum(px * np.log2(px))
            hy = -np.sum(py * np.log2(py))
            hxy = -np.sum(pxy_nz * np.log2(pxy_nz))
            cmi += frac * max(hx + hy - hxy, 0.0)
        self.result_ = cmi
        return float(cmi)


class DirectedInformation:
    """Directed information (Massey 1990) ``I(X^n -> Y^n) = sum_t I(X^t; Y_t | Y^{t-1})`` on
    discretised series, with a finite memory of ``lag`` samples:
    ``I(X_{t-lag+1..t}; Y_t | Y_{t-lag..t-1})`` pooled over ``t`` under stationarity, so the
    instantaneous coupling ``X_t -> Y_t`` is included (use :class:`TransferEntropy` for strictly
    lagged flow). ``result_`` is the per-sample rate in bits (Miller-Madow bias-corrected and floored
    at 0 when ``bias_correction``), ``total_`` the rate times the number of terms.
    """

    def __init__(self, lag=1, n_bins=4, bias_correction=True):
        self.lag = int(lag)
        self.n_bins = int(n_bins)
        self.bias_correction = bool(bias_correction)

    def _bins(self, v):
        edges = np.quantile(v, np.linspace(0.0, 1.0, self.n_bins + 1))
        return np.clip(np.searchsorted(edges[1:-1], v, side="right"), 0, self.n_bins - 1)

    @staticmethod
    def _code(cols):
        _, inv = np.unique(np.column_stack(cols), axis=0, return_inverse=True)
        return inv.ravel()

    def fit(self, x, y):
        xs = self._bins(np.asarray(x, dtype=float).ravel())
        ys = self._bins(np.asarray(y, dtype=float).ravel())
        L = max(self.lag, 1)
        n = len(xs)
        if n <= L + 2:
            raise ValueError("series too short")
        t = np.arange(L, n)
        x_win = self._code([xs[t - j] for j in range(L)])
        y_past = self._code([ys[t - 1 - j] for j in range(L)])
        y_now = ys[t]
        cmi = ConditionalMutualInfoLite()
        raw = cmi.fit(x_win, y_now, y_past)
        if self.bias_correction:
            m = len(t)
            corr = 0.0
            for z in np.unique(y_past):
                sel = y_past == z
                kx = len(np.unique(x_win[sel]))
                ky = len(np.unique(y_now[sel]))
                corr += (kx - 1) * (ky - 1) / (2.0 * m * np.log(2.0))
            raw = max(raw - corr, 0.0)
        self.result_ = float(raw)
        self.total_ = float(raw * len(t))
        return self

    @classmethod
    def compute(cls, x, y, **kw):
        return cls(**kw).fit(x, y).result_


class SymbolicTransferEntropy:
    """Symbolic transfer entropy: discretise time series into ordinal
    patterns then compute standard transfer entropy on symbols."""

    def __init__(self, embedding_dim=3, lag=1):
        self.embedding_dim = int(embedding_dim)
        self.lag = int(lag)

    def _symbolise(self, s):
        """Map consecutive patterns to ordinal symbols."""
        s = np.asarray(s, dtype=float).ravel()
        d = self.embedding_dim
        lag = self.lag
        n_sym = len(s) - (d - 1) * lag
        if n_sym <= 0:
            raise ValueError("series too short for symbolic encoding")
        symbols = np.zeros(n_sym, dtype=int)
        for i in range(n_sym):
            window = s[i: i + (d - 1) * lag + 1: lag]
            symbols[i] = int(np.sum(stats_rankdata(window) *
                                    3 ** np.arange(d)))
        return symbols

    def fit(self, x, y):
        sym_x = self._symbolise(x)
        sym_y = self._symbolise(y)
        te = TransferEntropy(lag=self.lag, n_bins=max(sym_x.max() + 1, 4))
        self.result_ = te.fit(sym_x[:-self.lag or None],
                              sym_y[self.lag:]).result_
        return self

    @classmethod
    def compute(cls, x, y, **kw):
        return cls(**kw).fit(x, y).result_


def stats_rankdata(a):
    """Simple ranking (average ties broken by order)."""
    sorter = np.argsort(a)
    ranks = np.empty(len(a))
    ranks[sorter] = np.arange(len(a))
    return ranks
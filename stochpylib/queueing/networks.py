"""Queueing networks: Jackson (open), Gordon-Newell (closed), BCMP."""

import numpy as np

__all__ = [
    "JacksonNetwork", "OpenNetwork", "ClosedNetwork", "GordonNewell",
    "BCMP", "ProductFormNetwork",
]


def _solve_traffic_equations(external_arrivals, routing_matrix):
    """Solve lambda = gamma + lambda @ P for open networks."""
    K = len(external_arrivals)
    P = np.asarray(routing_matrix, dtype=float)
    if P.shape != (K, K):
        raise ValueError(f"routing_matrix must be ({K},{K}), got {P.shape}")
    gamma = np.asarray(external_arrivals, dtype=float)
    A = np.eye(K) - P.T
    det = np.linalg.det(A)
    if abs(det) < 1e-14:
        raise ValueError("network is not open: I-P^T is near-singular")
    # lambda = gamma + lambda @ P  =>  (I - P)^T lambda = gamma
    lam = np.linalg.solve(A, gamma)
    return lam


class JacksonNetwork:
    """Open Jackson network with Poisson external arrivals and probabilistic
    routing.  Each node is an M/M/c queue; the product-form solution applies::

        jn = JacksonNetwork(gamma=[1., .5], mu=[2., 1.5],
                            c=[2, 2], P=[[0,.3],[.2,0]])
        results = jn.fit()
        total_L = jn.total_mean_number_in_system()
    """

    def __init__(self, external_arrivals, service_rates,
                 routing_matrix=None, n_servers=None):
        self.gamma = np.asarray(external_arrivals, dtype=float).ravel()
        self.K = len(self.gamma)
        self.mu = np.asarray(service_rates, dtype=float).ravel()
        if len(self.mu) != self.K:
            raise ValueError("service_rates length must match nodes")
        if routing_matrix is None:
            self.P = np.zeros((self.K, self.K))
        else:
            self.P = np.asarray(routing_matrix, dtype=float)
        self.c = (np.full(self.K, 1, dtype=int) if n_servers is None
                  else np.broadcast_to(np.asarray(n_servers, int),
                                       (self.K,)).copy())
        try:
            self.lam = _solve_traffic_equations(self.gamma, self.P)
        except ValueError:
            lam = self.gamma.copy()
            for _ in range(500):
                lam_new = self.gamma + lam @ self.P
                if np.max(np.abs(lam_new - lam)) < 1e-12:
                    break
                lam = lam_new
            self.lam = lam

    def fit(self, **kw):
        from stochpylib.queueing.single_queues import MMCQueue
        results = {}
        for k in range(self.K):
            c_k = int(self.c[k])
            q = MMCQueue(n_servers=c_k)
            results[k] = q.fit(self.lam[k], self.mu[k])
        self.results_ = results
        return self

    def total_mean_number_in_system(self):
        if not hasattr(self, "results_"):
            self.fit()
        return sum(r.L for r in self.results_.values())

    def total_mean_sojourn_time(self):
        if not hasattr(self, "results_"):
            self.fit()
        total_lambda = float(np.sum(np.abs(self.lam)))
        weighted = sum(self.results_[k].L for k in range(self.K))
        return weighted / max(total_lambda, 1e-12)


class OpenNetwork(JacksonNetwork):
    """Alias for :class:`JacksonNetwork`."""


class ProductFormNetwork:
    """Base class for product-form queueing networks: exact load-dependent mean-value analysis
    (Reiser & Lavenberg 1980) for a single closed class."""

    N = 0
    D = None
    c = None
    types = None

    def _mva(self):
        """Marginal-probability MVA. Station ``k`` serves at rate ``alpha_k(j) / D_k`` with ``j``
        customers present, ``alpha_k(j) = min(j, c_k)`` (``j`` for an infinite-server/IS station);
        ``R_k(n) = D_k sum_j (j / alpha_k(j)) p_k(j-1 | n-1)``, ``X(n) = n / sum_k R_k(n)`` and
        ``p_k(j | n) = X(n) D_k p_k(j-1 | n-1) / alpha_k(j)``, ``p_k(0 | n) = 1 - sum_j p_k(j | n)``."""
        D, K, N = self.D, len(self.D), self.N
        alpha = np.empty((K, N + 1))
        for k in range(K):
            j = np.arange(N + 1, dtype=float)
            alpha[k] = j if self.types[k] == 3 else np.minimum(j, self.c[k])
        prev = np.zeros((K, N + 1))
        prev[:, 0] = 1.0
        L = np.zeros((N + 1, K))
        R = np.zeros((N + 1, K))
        X = np.zeros(N + 1)
        U = np.zeros((N + 1, K))
        P = {0: prev.copy()}
        for n in range(1, N + 1):
            j = np.arange(1, n + 1, dtype=float)
            for k in range(K):
                R[n, k] = D[k] * np.sum(j / alpha[k, 1:n + 1] * prev[k, :n])
            total = float(np.sum(R[n]))
            X[n] = n / total if total > 0 else 0.0
            cur = np.zeros((K, N + 1))
            for k in range(K):
                cur[k, 1:n + 1] = X[n] * D[k] * prev[k, :n] / alpha[k, 1:n + 1]
                cur[k, 0] = max(0.0, 1.0 - cur[k, 1:n + 1].sum())
            L[n] = X[n] * R[n]
            U[n] = X[n] * D / np.where(np.array(self.types) == 3, 1.0, self.c)
            prev = cur
            P[n] = cur
        self.marginal_probabilities_ = P
        self.throughputs_ = np.repeat(X[:, None], K, axis=1)
        self.utilizations_ = U
        self.response_times_ = R
        self.queue_lengths_ = L
        self.system_throughput_ = float(X[N])
        self.total_response_time_ = float(np.sum(R[N]))
        return {
            "throughput": self.throughputs_,
            "response_time": R,
            "queue_length": L,
            "utilization": U,
            "system_throughput": self.system_throughput_,
            "total_response_time": self.total_response_time_,
        }


class ClosedNetwork(ProductFormNetwork):
    """Closed network with fixed population and exact mean-value analysis::

        cn = ClosedNetwork(population=5, service_demands=[.5, .3], n_servers=[1, 2])
        mva = cn.mean_value_analysis()
        mva["system_throughput"]

    ``service_demands`` are visit ratio times mean service time per station; a station with
    ``n_servers = c`` serves at rate ``min(j, c) / D`` with ``j`` customers present (exact
    load-dependent MVA). ``throughputs_[n]`` repeats the reference throughput ``X(n)`` (the demands
    already contain the visit ratios) and ``utilizations_[n, k] = X(n) D_k / c_k``.
    """

    def __init__(self, population, service_demands, n_servers=None):
        self.N = int(population)
        self.D = np.asarray(service_demands, dtype=float).ravel()
        self.K = len(self.D)
        self.types = [1] * self.K
        if n_servers is None:
            self.c = np.ones(self.K, dtype=int)
        else:
            self.c = np.broadcast_to(
                np.asarray(n_servers, int), (self.K,)).copy()

    def mean_value_analysis(self):
        return self._mva()


class GordonNewell(ClosedNetwork):
    """Gordon-Newell closed queueing network (product form).

    Alias of :class:`ClosedNetwork` — same MVA computation.
    """


class BCMP(ProductFormNetwork):
    """BCMP single-class closed network over station types 1 (FCFS), 2 (processor sharing),
    3 (infinite server / delay) and 4 (LCFS preemptive-resume)::

        bcmp = BCMP(population=4, service_demands=[.5, .2, .1],
                    station_types=[1, 3, 2], n_servers=[2, 1, 1])
        result = bcmp.mean_value_analysis()

    For one customer class types 1, 2 and 4 share the same product-form marginal (the multi-server
    ``min(j, c)`` load dependence), type 3 serves every customer in parallel. Results are those of
    :class:`ClosedNetwork` (``throughputs_``, ``utilizations_``, ``queue_lengths_``, ...).
    """

    def __init__(self, population, service_demands,
                 station_types=None, n_servers=None):
        self.N = int(population)
        self.D = np.asarray(service_demands, dtype=float).ravel()
        self.K = len(self.D)
        self.types = list(station_types) if station_types else [1] * self.K
        if len(self.types) != self.K or any(t not in (1, 2, 3, 4) for t in self.types):
            raise ValueError("station_types must be 1 (FCFS), 2 (PS), 3 (IS) or 4 (LCFS-PR), "
                             "one per station")
        self.c = (np.ones(self.K, dtype=int) if n_servers is None
                  else np.broadcast_to(np.asarray(n_servers, int),
                                       (self.K,)).copy())

    def mean_value_analysis(self):
        return self._mva()

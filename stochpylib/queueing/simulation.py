"""Discrete-event queueing simulation with an event-calendar engine.

:class:`DiscreteEventSim` is a single-station multi-server queue with optional finite capacity
(arrivals that find the system full are lost), FIFO / LIFO / priority service disciplines
(non-preemptive or preemptive-resume) and several customer classes.
:class:`NetworkSimulation` runs a general open network of such stations on one event calendar with
probabilistic routing and blocking-loss on full buffers.
"""

import heapq
from collections import deque

import numpy as np

from stochpylib._rng import as_generator as _rng
from stochpylib.queueing._base import QueueResult

__all__ = [
    "DiscreteEventSim", "EventDrivenSim", "SimStats", "QueueSimulation", "NetworkSimulation",
]



def _scalar(x):
    """A user sampler's draw as a float (``dist.rvs(1)`` returns a length-1 array)."""
    return float(np.asarray(x, dtype=float).reshape(-1)[0])

class SimStats:
    """Collects and reports queueing simulation statistics."""

    def __init__(self, n_servers=1):
        self.n_servers = n_servers
        self.waiting_times = []
        self.sojourn_times = []
        self.service_times = []
        self.n_served = 0
        self.n_arrivals = 0
        self.n_lost = 0
        self.cohort_arrivals = 0
        self.area_n_system = 0.0
        self.last_time = 0.0
        self.class_waits = {}
        self.class_sojourns = {}
        self._cur_n_sys = 0
        self._t_last = 0.0

    def _tick(self, now):
        dt = now - self._t_last
        if dt > 0:
            self.area_n_system += self._cur_n_sys * dt
        self._t_last = now

    def set_state(self, n_sys, now):
        self._tick(now)
        self._cur_n_sys = n_sys

    def record_service(self, svc):
        self.service_times.append(svc)

    def record_departure(self, cls, wait, sojourn):
        self.waiting_times.append(wait)
        self.sojourn_times.append(sojourn)
        self.class_waits.setdefault(cls, []).append(wait)
        self.class_sojourns.setdefault(cls, []).append(sojourn)
        self.n_served += 1

    def finalise(self, end_time):
        self._tick(end_time)
        self.last_time = end_time

    @property
    def mean_waiting_time(self):
        return float(np.mean(self.waiting_times)) if self.waiting_times else 0.

    @property
    def mean_sojourn_time(self):
        return float(np.mean(self.sojourn_times)) if self.sojourn_times else 0.

    @property
    def mean_service_time(self):
        return float(np.mean(self.service_times)) if self.service_times else 1.

    @property
    def mean_number_in_system(self):
        return self.area_n_system / max(self.last_time, 1e-12)

    def to_result(self):
        """Compute metrics via Little's Law (exact, avoids area bias)."""
        duration = max(self.last_time - self._warmup_start_time,
                       self.last_time * .01, 1e-12)
        lam = self.n_served / duration
        W = self.mean_sojourn_time
        Wq = self.mean_waiting_time
        L = lam * W
        Lq = lam * Wq
        mean_svc = self.mean_service_time
        c = max(self.n_servers, 1)
        rho = min(max(lam * mean_svc / c, 0.), 1.)
        loss = self.n_lost / self.cohort_arrivals if self.cohort_arrivals else 0.0
        per_class = {k: {"W": float(np.mean(v)), "Wq": float(np.mean(self.class_waits[k])),
                         "n_served": len(v)} for k, v in sorted(self.class_sojourns.items())}
        return QueueResult(L, Lq, W, Wq, rho, n_served=self.n_served,
                           loss_probability=float(loss), per_class=per_class)

    @property
    def _warmup_start_time(self):
        return getattr(self, '_warmup', 0.0)


class _Job:
    __slots__ = ("arrival", "cls", "svc", "remaining", "end", "version", "seq")

    def __init__(self, arrival, cls, seq):
        self.arrival = arrival
        self.cls = cls
        self.svc = None
        self.remaining = None
        self.end = 0.0
        self.version = 0
        self.seq = seq


class DiscreteEventSim:
    """Exact discrete-event simulation of a single-station multi-server queue.

    Parameters
    ----------
    arrival_dist : callable(rng) -> interarrival time
    service_dist : callable(rng) -> service duration, or a list of such callables (one per class)
    n_servers : int
    simulate_duration : float
    warmup : float -- statistics cover customers arriving after this time
    capacity : int or None -- maximum number in system (service included); an arrival that finds
        it full is lost. ``result.extras["loss_probability"]`` reports the lost fraction.
    discipline : ``"fifo"`` (default), ``"lifo"`` or ``"priority"`` (class 0 is the highest)
    class_probs : class probabilities of an arriving customer (default: a single class)
    preemptive : with ``"priority"``, a higher-priority arrival preempts a lower-priority customer
        in service, which later resumes with its remaining work
    random_state : anything ``np.random.default_rng`` accepts (int, Generator, ...),
        or ``None`` for fresh entropy (or a reproducible child of a library-wide
        seed set via ``utils.set_seed`` -- see AGENTS.md's seeding convention;
        V0.20.0 dropped the previous implicit default of 42, Probleme.md).

    The result carries ``extras["per_class"]`` (mean sojourn/waiting time and count per class).
    """

    def __init__(self, arrival_dist=None, service_dist=None, n_servers=1,
                 simulate_duration=50000.0, warmup=2000.0,
                 random_state=None, capacity=None, discipline="fifo",
                 class_probs=None, preemptive=False):
        if discipline not in ("fifo", "lifo", "priority"):
            raise ValueError("discipline must be 'fifo', 'lifo' or 'priority'")
        arr = arrival_dist or (lambda r: r.exponential(1.25))
        self._arr_fn = lambda r: _scalar(arr(r))
        svc = service_dist or (lambda r: r.exponential(0.8333))
        self._svc_fns = list(svc) if isinstance(svc, (list, tuple)) else [svc]
        self._c = max(1, int(n_servers))
        if capacity is not None and int(capacity) < self._c:
            raise ValueError("capacity must be at least n_servers")
        self._capacity = None if capacity is None else int(capacity)
        self._duration = float(simulate_duration)
        self._warmup = min(float(warmup), self._duration * 0.9)
        self._discipline = discipline
        self._preemptive = bool(preemptive)
        if self._preemptive and discipline != "priority":
            raise ValueError("preemptive=True needs discipline='priority'")
        self._probs = None if class_probs is None else np.asarray(class_probs, float)
        if self._probs is not None:
            if not np.isclose(self._probs.sum(), 1.0):
                raise ValueError("class_probs must sum to 1")
            if len(self._svc_fns) not in (1, len(self._probs)):
                raise ValueError("service_dist must be one callable or one per class")
        self.random_state = random_state
        self.stats = SimStats(n_servers=self._c)
        self.stats._warmup = self._warmup

    def _service(self, job, rng):
        fn = self._svc_fns[job.cls] if len(self._svc_fns) > 1 else self._svc_fns[0]
        return fn(rng)

    def run(self):
        rng = _rng(self.random_state)
        st = self.stats
        cal = []
        seq = [0]

        def push(t, kind, payload=None):
            seq[0] += 1
            heapq.heappush(cal, (t, seq[0], kind, payload))

        running = []
        fifo = deque()
        prio = []
        n_waiting = [0]
        job_seq = [0]
        end_T = self._duration
        priority = self._discipline == "priority"

        def enqueue(job):
            n_waiting[0] += 1
            if priority:
                heapq.heappush(prio, (job.cls, job.seq, job))
            else:
                fifo.append(job)

        def dequeue():
            n_waiting[0] -= 1
            if priority:
                return heapq.heappop(prio)[2]
            return fifo.popleft() if self._discipline == "fifo" else fifo.pop()

        def start(job, now):
            if job.svc is None:
                job.svc = _scalar(self._service(job, rng))
                job.remaining = job.svc
                st.record_service(job.svc)
            job.end = now + job.remaining
            job.version += 1
            running.append(job)
            push(job.end, "dep", (job, job.version))

        first_arr = self._arr_fn(rng)
        if first_arr <= end_T:
            push(first_arr, "arr")

        while cal:
            ev_t, _, ev_kind, payload = heapq.heappop(cal)
            if ev_t > end_T:
                break
            st.set_state(n_waiting[0] + len(running), ev_t)

            if ev_kind == "arr":
                st.n_arrivals += 1
                nxt = ev_t + self._arr_fn(rng)
                if nxt <= end_T:
                    push(nxt, "arr")
                cls = int(rng.choice(len(self._probs), p=self._probs)) if self._probs is not None else 0
                cohort = ev_t >= self._warmup
                if cohort:
                    st.cohort_arrivals += 1
                if self._capacity is not None and n_waiting[0] + len(running) >= self._capacity:
                    if cohort:
                        st.n_lost += 1
                    continue
                job_seq[0] += 1
                job = _Job(ev_t, cls, job_seq[0])
                if len(running) < self._c:
                    start(job, ev_t)
                elif self._preemptive and running and max(j.cls for j in running) > cls:
                    victim = max(running, key=lambda j: (j.cls, j.end))
                    running.remove(victim)
                    victim.remaining = victim.end - ev_t
                    victim.version += 1
                    enqueue(victim)
                    start(job, ev_t)
                else:
                    enqueue(job)
            else:
                job, version = payload
                if version != job.version:
                    continue
                running.remove(job)
                if job.arrival >= self._warmup:
                    soj = ev_t - job.arrival
                    st.record_departure(job.cls, soj - job.svc, soj)
                if n_waiting[0]:
                    start(dequeue(), ev_t)

        st.finalise(end_T)
        return st.to_result()


class EventDrivenSim(DiscreteEventSim):
    pass


class QueueSimulation:
    """Facade running both analytical and simulated results::

        qs = QueueSimulation("MM1", arrival_rate=.8, service_rate=1.2,
                             simulate_duration=50000, random_state=42)
        analytic = qs.analytic()
        simulated = qs.simulate()
    """

    def __init__(self, model="MM1", arrival_rate=.8, service_rate=1.2,
                 n_servers=1, second_moment=None,
                 simulate_duration=50000.0, warmup=2000.0,
                 random_state=None):
        from stochpylib.queueing.single_queues import (
            MM1Queue, MMCQueue, MD1Queue, MG1Queue,
        )
        makers = {"MM1": MM1Queue, "MMC": MMCQueue, "MD1": MD1Queue,
                  "MG1": MG1Queue}
        if model not in makers:
            raise ValueError(f"unknown model {model!r}; "
                             f"expected one of {sorted(makers)}")
        self.model_name = model
        self.arrival_rate = float(arrival_rate)
        self.service_rate = float(service_rate)
        self.n_servers = max(1, int(n_servers))
        self.second_moment = second_moment
        self.simulate_duration = float(simulate_duration)
        self.warmup = float(warmup)
        self.random_state = random_state
        self._maker = makers[model]

    def analytic(self):
        inst = self._maker()
        if hasattr(inst, 'n_servers'):
            inst.n_servers = self.n_servers
        kw = {}
        if self.model_name == "MG1" and self.second_moment is not None:
            kw["second_moment"] = self.second_moment
        return inst.fit(self.arrival_rate, self.service_rate, **kw)

    def simulate(self):
        mu = self.service_rate
        if self.model_name == "MD1":
            svc_fn = lambda r: 1.0 / mu
        else:
            svc_fn = lambda r: r.exponential(1.0 / mu)
        sim = DiscreteEventSim(
            arrival_dist=lambda r: r.exponential(1.0 / self.arrival_rate),
            service_dist=svc_fn,
            n_servers=self.n_servers,
            simulate_duration=self.simulate_duration,
            warmup=self.warmup,
            random_state=self.random_state,
        )
        return sim.run()


class NetworkSimulation:
    """Open queueing-network simulation on a single event calendar.

    ``stations``: one dict per station with ``"servers"`` (default 1), ``"service_rate"`` (exponential
    service) or ``"service"`` (a callable ``rng -> duration``), and an optional ``"capacity"`` (maximum
    customers present; an external arrival or a routed customer that finds it full is lost).
    ``routing[i, j]`` is the probability that a customer leaving station ``i`` moves to ``j``; the
    remainder ``1 - sum_j routing[i, j]`` leaves the network. ``external_arrivals[i]`` is the Poisson
    rate of external arrivals at ``i``. Stations are FIFO.

    ``run()`` returns ``{"stations": [QueueResult per station], "system": QueueResult}`` (also kept in
    ``results_``). Station results use time-averages for ``L``/``Lq`` and per-visit means for
    ``W``/``Wq``; extras: ``throughput``, ``loss_probability``, ``blocked``. The system result
    describes whole-network sojourns of customers that arrived after the warm-up.
    """

    def __init__(self, stations, routing, external_arrivals, simulate_duration=20000.0,
                 warmup=1000.0, random_state=None):
        self.stations = [dict(s) for s in stations]
        k = len(self.stations)
        self.routing = np.asarray(routing, dtype=float).reshape(k, k)
        if np.any(self.routing < 0) or np.any(self.routing.sum(axis=1) > 1 + 1e-9):
            raise ValueError("routing rows must be probabilities summing to at most 1")
        self.external = np.broadcast_to(np.asarray(external_arrivals, dtype=float), (k,)).copy()
        if np.any(self.external < 0) or not np.any(self.external > 0):
            raise ValueError("external_arrivals must be >= 0 with at least one positive entry")
        for s in self.stations:
            if "service" not in s and "service_rate" not in s:
                raise ValueError("each station needs service_rate= or service=")
        self.duration = float(simulate_duration)
        self.warmup = min(float(warmup), self.duration * 0.9)
        self.random_state = random_state

    def run(self):
        rng = _rng(self.random_state)
        S = len(self.stations)
        servers = [max(1, int(s.get("servers", 1))) for s in self.stations]
        caps = [s.get("capacity") for s in self.stations]
        svc = [s["service"] if "service" in s else (lambda r, m=float(s["service_rate"]):
                                                    r.exponential(1.0 / m)) for s in self.stations]
        cum = np.cumsum(self.routing, axis=1)
        T0, T1 = self.warmup, self.duration
        cal, seq = [], [0]

        def push(t, kind, payload):
            seq[0] += 1
            heapq.heappush(cal, (t, seq[0], kind, payload))

        waiting = [deque() for _ in range(S)]
        busy = [0] * S
        n_in = [0] * S
        last = [0.0] * S
        area_n = [0.0] * S
        area_q = [0.0] * S
        area_b = [0.0] * S
        net_n, net_last, net_area = [0], [0.0], [0.0]
        visits = [0] * S
        soj_sum = [0.0] * S
        wait_sum = [0.0] * S
        departures = [0] * S
        attempts = [0] * S
        blocked = [0] * S
        sys_soj, sys_n = [], [0]

        def advance(k, now):
            lo, hi = max(last[k], T0), now
            if hi > lo:
                area_n[k] += n_in[k] * (hi - lo)
                area_q[k] += (n_in[k] - busy[k]) * (hi - lo)
                area_b[k] += busy[k] * (hi - lo)
            last[k] = now

        def advance_net(now):
            lo = max(net_last[0], T0)
            if now > lo:
                net_area[0] += net_n[0] * (now - lo)
            net_last[0] = now

        def arrive(k, now, born):
            attempts[k] += 1 if now >= T0 else 0
            if caps[k] is not None and n_in[k] >= caps[k]:
                blocked[k] += 1 if now >= T0 else 0
                advance_net(now)
                net_n[0] -= 1
                return
            advance(k, now)
            n_in[k] += 1
            visit = [now, born, None]
            if busy[k] < servers[k]:
                begin(k, visit, now)
            else:
                waiting[k].append(visit)

        def begin(k, visit, now):
            visit[2] = now
            busy[k] += 1
            push(now + _scalar(svc[k](rng)), "dep", (k, visit))

        for k in range(S):
            if self.external[k] > 0:
                push(rng.exponential(1.0 / self.external[k]), "ext", k)

        while cal:
            t, _, kind, payload = heapq.heappop(cal)
            if t > T1:
                break
            if kind == "ext":
                k = payload
                push(t + rng.exponential(1.0 / self.external[k]), "ext", k)
                advance_net(t)
                net_n[0] += 1
                arrive(k, t, t)
            else:
                k, visit = payload
                advance(k, t)
                busy[k] -= 1
                n_in[k] -= 1
                if visit[0] >= T0:
                    visits[k] += 1
                    soj_sum[k] += t - visit[0]
                    wait_sum[k] += visit[2] - visit[0]
                    departures[k] += 1
                if waiting[k]:
                    begin(k, waiting[k].popleft(), t)
                u = rng.random()
                j = int(np.searchsorted(cum[k], u, side="right"))
                if j < S:
                    arrive(j, t, visit[1])
                else:
                    advance_net(t)
                    net_n[0] -= 1
                    if visit[1] >= T0:
                        sys_soj.append(t - visit[1])

        for k in range(S):
            advance(k, T1)
        advance_net(T1)
        span = max(T1 - T0, 1e-12)
        out = []
        for k in range(S):
            W = soj_sum[k] / visits[k] if visits[k] else 0.0
            Wq = wait_sum[k] / visits[k] if visits[k] else 0.0
            loss = blocked[k] / attempts[k] if attempts[k] else 0.0
            out.append(QueueResult(area_n[k] / span, area_q[k] / span, W, Wq,
                                   area_b[k] / (servers[k] * span),
                                   throughput=departures[k] / span, loss_probability=float(loss),
                                   blocked=int(blocked[k])))
        W_sys = float(np.mean(sys_soj)) if sys_soj else 0.0
        thr = len(sys_soj) / span
        lq_sys = sum(r.Lq for r in out)
        system = QueueResult(net_area[0] / span, lq_sys, W_sys, lq_sys / thr if thr > 0 else 0.0,
                             max(r.rho for r in out), throughput=thr)
        self.results_ = {"stations": out, "system": system}
        return self.results_

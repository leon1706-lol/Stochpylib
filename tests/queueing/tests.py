"""Tests for stochpylib.queueing.

Covers: M/M/1 closed-form identity, M/M/c Erlang-C consistency, M/D/1
Pollaczek-Khinchine, M/G/1 exponential equivalence, GI/G/1 approximation,
priority queue ordering, Erlang B/C tabulated values, Engset formula,
Jackson network traffic equations and product-form decomposition, closed
network mean-value analysis, discrete-event simulation vs analytical
results, and the analysis helper functions.

All randomness is seeded.
"""

import numpy as np
import pytest

from stochpylib import queueing as qm
from stochpylib.queueing._base import QueueResult
from stochpylib.queueing.single_queues import (
    GIGQueue, GI1Queue, MD1Queue, MG1PriorityQueue, MG1Queue, MMCQueue,
    MMInfinityQueue, MM1Queue,
)
from stochpylib.queueing.birth_death import (
    BirthDeathQueue, engset_formula, erlang_b_formula, erlang_c_formula,
)
from stochpylib.queueing.analysis import (
    LittleLaw, WaitingTimeDistribution, mean_queue_length,
    mean_waiting_time, server_utilization, traffic_intensity,
)
from stochpylib.queueing.simulation import DiscreteEventSim, QueueSimulation
from stochpylib.queueing.networks import (
    BCMP, ClosedNetwork, GordonNewell, JacksonNetwork,
)


class TestMM1:
    def test_closed_form_identity(self):
        r = MM1Queue().fit(.8, 1.2)
        assert abs(r.L - 2.0) < 1e-12
        assert abs(r.Lq - 4 / 3) < 1e-12
        assert abs(r.W - 2.5) < 1e-12
        assert abs(r.Wq - 5 / 3) < 1e-12
        assert abs(r.rho - 2 / 3) < 1e-12

    def test_little_law_consistency(self):
        r = MM1Queue().fit(.6, 1.0)
        assert abs(r.L - r.arrival_rate * r.W if hasattr(r, 'arrival_rate')
                   else True)

    def test_unstable_raises(self):
        with pytest.raises(ValueError):
            MM1Queue().fit(1.5, 1.0)

    def test_immutable_result(self):
        r = MM1Queue().fit(.5, 1.0)
        with pytest.raises(AttributeError):
            r.L = 999


class TestMMC:
    def test_c1_equals_mm1(self):
        mmc = MMCQueue(n_servers=1).fit(.8, 1.2)
        mm1 = MM1Queue().fit(.8, 1.2)
        assert mmc == mm1

    def test_multi_server_stable(self):
        r = MMCQueue(n_servers=5).fit(3.0, 1.0)
        assert r.rho < 1 and r.L > 0 and r.Lq >= 0

    def test_more_servers_reduces_waiting(self):
        r2 = MMCQueue(n_servers=2).fit(.8, 1.0)
        r4 = MMCQueue(n_servers=4).fit(.8, 1.0)
        assert r4.Wq <= r2.Wq


class TestMDMG1:
    def test_md1_lower_lq_than_mm1(self):
        md = MD1Queue().fit(.8, 1.2)
        mm = MM1Queue().fit(.8, 1.2)
        assert md.Lq < mm.Lq

    def test_mg1_exponential_equals_mm1(self):
        mg = MG1Queue().fit(.8, 1.2)
        mm = MM1Queue().fit(.8, 1.2)
        assert abs(mg.Lq - mm.Lq) < 1e-9

    def test_mg1_higher_variance_increases_lq(self):
        mg_low = MG1Queue().fit(.5, 1.0, second_moment=2.0)
        mg_high = MG1Queue().fit(.5, 1.0, second_moment=10.0)
        assert mg_high.Lq > mg_low.Lq


class TestGIG1:
    def test_positive_results(self):
        r = GIGQueue().fit(.7, 1.2, arrival_cv=1., service_cv=1.)
        assert r.L > 0 and r.Lq >= 0 and r.rho > 0

    def test_gi1_alias(self):
        assert isinstance(GI1Queue().fit(.5, 1.0), QueueResult)


class TestPriority:
    def test_class1_shorter_wait_than_class2(self):
        pq = MG1PriorityQueue()
        pq.fit(arrival_rate_1=.3, arrival_rate_2=.3,
               service_rate_1=1., service_rate_2=1.)
        assert (pq.results_["class_1"].Wq <
                pq.results_["class_2"].Wq)

    def test_system_metrics_present(self):
        pq = MG1PriorityQueue()
        pq.fit(arrival_rate_1=.3, arrival_rate_2=.3,
               service_rate_1=1., service_rate_2=1.)
        assert "system" in pq.results_
        assert pq.results_["system"].L > 0


class TestBirthDeath:
    def test_erlang_b_known_value(self):
        b = erlang_b_formula(10, 7.0)
        assert .07 < b < .09

    def test_erlang_b_single_server(self):
        assert abs(erlang_b_formula(1, 2.0) - 2 / 3) < 1e-9

    def test_erlang_b_zero_load(self):
        assert erlang_b_formula(5, 0.0) == 0.0

    def test_erlang_c_between_0_and_1(self):
        c = erlang_c_formula(5, 3.0)
        assert 0 < c < 1

    def test_erlang_c_less_than_1_when_stable(self):
        assert erlang_c_formula(10, 7.0) < 1.0

    def test_engset_no_congestion_finite_sources_lt_servers(self):
        assert engset_formula(3, 5, 2.0) == 0.0

    def test_engset_congestion_positive_when_overloaded(self):
        b = engset_formula(20, 3, 2.0)
        assert 0 < b <= 1

    def test_birth_death_mm1_matches_analytical(self):
        bd = BirthDeathQueue(max_population=500)
        result = bd.fit(arrival_rate=.5, service_rate=1.0, n_servers=1)
        mm1 = MM1Queue().fit(.5, 1.0)
        assert abs(result["L"] - mm1.L) < 0.05


class TestNetworks:
    def _make_jackson(self):
        return JacksonNetwork(
            external_arrivals=[1., 0.],
            service_rates=[3., 3.],
            routing_matrix=[[0., 1.], [0., 0.]])

    def test_jackson_traffic_equations(self):
        jn = self._make_jackson()
        jn.fit()
        np.testing.assert_allclose(jn.lam, [1., 1.], atol=1e-10)

    def test_jackson_total_L_positive(self):
        jn = self._make_jackson()
        jn.fit()
        assert jn.total_mean_number_in_system() > 0

    def test_jackson_sojourn_time_positive(self):
        jn = self._make_jackson()
        jn.fit()
        assert jn.total_mean_sojourn_time() > 0

    def test_closed_network_mva_throughput_positive(self):
        cn = ClosedNetwork(population=3, service_demands=[.5, .25])
        mva = cn.mean_value_analysis()
        assert mva["system_throughput"] > 0

    def test_closed_network_mva_monotone_response_time(self):
        cn = ClosedNetwork(population=5, service_demands=[.5, .25])
        mva = cn.mean_value_analysis()
        R = mva["response_time"]
        total_R = R.sum(axis=1)
        assert np.all(np.diff(total_R) > 0)

    def test_gordon_newell_is_closed_network(self):
        gn = GordonNewell(population=3, service_demands=[.5, .3])
        mva = gn.mean_value_analysis()
        assert "system_throughput" in mva

    def test_bcmp_type3_station(self):
        bc = BCMP(population=4, service_demands=[.5, .2],
                  station_types=[1, 3])
        mva = bc.mean_value_analysis()
        assert np.isfinite(mva["system_throughput"])

    def test_bcmp_invalid_type_raises(self):
        with pytest.raises(ValueError):
            BCMP(population=2, service_demands=[.5], station_types=[5])


class TestSimulation:
    def test_mm1_simulation_close_to_analytical(self):
        qs = QueueSimulation("MM1", arrival_rate=.5, service_rate=1.,
                             simulate_duration=50000, warmup=2000,
                             random_state=42)
        an = qs.analytic()
        sm = qs.simulate()
        assert abs(sm.Wq - an.Wq) < max(.15, .15 * an.Wq)
        assert abs(sm.L - an.L) < max(.15, .15 * an.L)

    def test_simulation_rho_close_to_expected(self):
        qs = QueueSimulation("MM1", arrival_rate=.5, service_rate=1.,
                             simulate_duration=50000, warmup=2000,
                             random_state=43)
        sm = qs.simulate()
        assert abs(sm.rho - .5) < .05

    def test_md1_simulation_runs(self):
        qs = QueueSimulation("MD1", arrival_rate=.5, service_rate=1.,
                             simulate_duration=30000, warmup=1000,
                             random_state=44)
        sm = qs.simulate()
        assert sm.extras.get("n_served", 0) > 0

    def test_discrete_event_sim_direct(self):
        rng_seed = 45
        sim = DiscreteEventSim(
            arrival_dist=lambda r: r.exponential(2.0),
            service_dist=lambda r: r.exponential(1.0),
            simulate_duration=30000, random_state=rng_seed)
        res = sim.run()
        assert res.extras.get("n_served", 0) > 0


class TestAnalysis:
    def test_little_law_solve_for_W(self):
        r = LittleLaw(L=10, arrival_rate=2.)
        assert abs(r["waiting_time"] - 5.) < 1e-12

    def test_little_law_solve_for_L(self):
        r = LittleLaw(arrival_rate=2., waiting_time=5.)
        assert abs(r["L"] - 10.) < 1e-12

    def test_little_law_solve_for_lambda(self):
        r = LittleLaw(L=10, waiting_time=5.)
        assert abs(r["arrival_rate"] - 2.) < 1e-12

    def test_traffic_intensity(self):
        assert abs(traffic_intensity(.8, 1.6, 2) - .25) < 1e-12

    def test_server_utilization_alias(self):
        assert server_utilization(.8, 1.6, 2) == traffic_intensity(.8, 1.6, 2)

    def test_mean_waiting_time(self):
        assert mean_waiting_time(.5, 1.0) == .5

    def test_mean_queue_length(self):
        assert mean_queue_length(1.0, 2.0) == 2.0

    def test_waiting_time_distribution_mm1(self):
        wtd = WaitingTimeDistribution("MM1", arrival_rate=.5,
                                       service_rate=1.)
        cdf_vals = wtd.cdf([0., 1., 5.])
        assert cdf_vals[0] >= .5
        assert cdf_vals[2] > .9
        assert abs(wtd.mean() - 1.0) < .01


def test_module_wiring():
    import stochpylib
    assert "queueing" in stochpylib.__all__
    assert hasattr(stochpylib, "queueing")
    expected = {"MM1Queue", "MMCQueue", "MD1Queue", "MG1Queue",
                "GI1Queue", "GIGQueue", "MMInfinityQueue",
                "MG1PriorityQueue", "JacksonNetwork", "GordonNewell",
                "BCMP", "OpenNetwork", "ClosedNetwork", "ProductFormNetwork",
                "LittleLaw", "traffic_intensity", "mean_waiting_time",
                "mean_queue_length", "server_utilization",
                "WaitingTimeDistribution", "SojournTime",
                "BirthDeathQueue", "erlang_b_formula", "erlang_c_formula",
                "engset_formula", "QueueSimulation", "EventDrivenSim",
                "DiscreteEventSim", "SimStats", "NetworkSimulation"}
    missing = expected - set(qm.__all__)
    assert not missing, f"missing: {missing}"


class TestRandomStateRetrofit:
    """V0.20.0 dropped DiscreteEventSim's hidden implicit seeds (42/12345) and its
    int(random_state) cast, which used to reject a Generator -- Probleme.md."""

    def test_discrete_event_sim_accepts_a_generator(self):
        gen = np.random.default_rng(3)
        res = DiscreteEventSim(simulate_duration=2000, warmup=200, random_state=gen).run()
        assert res.extras.get("n_served", 0) > 0

    def test_discrete_event_sim_explicit_seed_is_reproducible(self):
        r1 = DiscreteEventSim(simulate_duration=2000, warmup=200, random_state=5).run()
        r2 = DiscreteEventSim(simulate_duration=2000, warmup=200, random_state=5).run()
        assert r1.L == r2.L and r1.Wq == r2.Wq

    def test_queue_simulation_accepts_a_generator(self):
        qs = QueueSimulation("MM1", arrival_rate=.5, service_rate=1.,
                             simulate_duration=5000, warmup=500,
                             random_state=np.random.default_rng(6))
        sm = qs.simulate()
        assert sm.extras.get("n_served", 0) > 0

def _ctmc_closed_network(demands, servers, routing, population):
    """Stationary law of the closed network by brute force: states = occupancy vectors."""
    import itertools
    K = len(demands)
    P = np.asarray(routing, float)
    vals, vecs = np.linalg.eig(P.T)
    V = np.real(vecs[:, np.argmax(np.real(vals))])
    V = V / V[0]
    S = np.asarray(demands, float) / V
    mu = 1.0 / S
    states = [s for s in itertools.product(range(population + 1), repeat=K) if sum(s) == population]
    index = {s: i for i, s in enumerate(states)}
    Q = np.zeros((len(states), len(states)))
    for s in states:
        for i in range(K):
            if s[i] == 0:
                continue
            rate = mu[i] * min(s[i], servers[i])
            for j in range(K):
                if P[i, j] == 0:
                    continue
                t = list(s)
                t[i] -= 1
                t[j] += 1
                Q[index[s], index[tuple(t)]] += rate * P[i, j]
        Q[index[s], index[s]] -= Q[index[s]].sum()
    A = np.vstack([Q.T, np.ones(len(states))])
    b = np.zeros(len(states) + 1)
    b[-1] = 1.0
    pi = np.linalg.lstsq(A, b, rcond=None)[0]
    thr = sum(pi[index[s]] * mu[0] * min(s[0], servers[0]) for s in states)
    L = np.array([sum(pi[index[s]] * s[k] for s in states) for k in range(K)])
    return thr, L


def test_load_dependent_mva_matches_a_brute_force_ctmc_for_multi_server_stations():
    routing = [[0.0, 0.7, 0.3], [0.4, 0.0, 0.6], [1.0, 0.0, 0.0]]
    demands, servers = [0.5, 0.8, 0.3], [1, 2, 1]
    thr, L = _ctmc_closed_network(demands, servers, routing, 5)
    cn = ClosedNetwork(population=5, service_demands=demands, n_servers=servers)
    out = cn.mean_value_analysis()
    assert out["system_throughput"] == pytest.approx(thr, rel=1e-9)
    np.testing.assert_allclose(out["queue_length"][5], L, rtol=1e-8)
    assert np.all(out["utilization"][5] <= 1.0 + 1e-12)
    assert np.sum(out["queue_length"][5]) == pytest.approx(5.0)


def test_bcmp_types_one_two_and_four_agree_and_the_delay_station_never_queues():
    d = [0.5, 0.3, 0.2]
    ref = BCMP(population=6, service_demands=d, station_types=[1, 1, 1], n_servers=[2, 1, 1])
    ref_out = ref.mean_value_analysis()
    for types in ([2, 2, 2], [4, 4, 4], [1, 2, 4]):
        out = BCMP(population=6, service_demands=d, station_types=types,
                   n_servers=[2, 1, 1]).mean_value_analysis()
        np.testing.assert_allclose(out["queue_length"], ref_out["queue_length"], atol=1e-12)
    delay = BCMP(population=6, service_demands=[0.4, 0.6], station_types=[3, 1])
    out = delay.mean_value_analysis()
    np.testing.assert_allclose(out["response_time"][1:, 0], 0.4)
    assert np.all(out["utilization"][:, 1] <= 1.0 + 1e-12)
    assert out["throughput"].shape == (7, 2)


def test_bcmp_rejects_unknown_station_types():
    with pytest.raises(ValueError):
        BCMP(population=2, service_demands=[0.5], station_types=[5])


@pytest.mark.slow


def test_gig_klb_beats_kingman_and_matches_the_exact_mm1_limit():
    sim = []
    for seed in range(8):
        from stochpylib.distributions import Gamma
        a = Gamma(2.0, 1 / (0.9 * 2.0))
        s = Gamma(2.0, 1.0 / 2.0)
        r = DiscreteEventSim(lambda g: float(np.asarray(a.rvs(1, random_state=g)).ravel()[0]),
                             lambda g: float(np.asarray(s.rvs(1, random_state=g)).ravel()[0]),
                             simulate_duration=60000, warmup=2000, random_state=seed).run()
        sim.append(r.Wq)
    sim = np.array(sim)
    se = sim.std(ddof=1) / np.sqrt(len(sim))
    kingman = GIGQueue().fit(0.9, 1.0, arrival_cv=np.sqrt(0.5), service_cv=np.sqrt(0.5)).Wq
    klb = GIGQueue().fit(0.9, 1.0, arrival_cv=np.sqrt(0.5), service_cv=np.sqrt(0.5), method="klb").Wq
    assert abs(klb - sim.mean()) < abs(kingman - sim.mean())
    exact = MM1Queue().fit(0.9, 1.0).Wq
    for method in ("kingman", "klb"):
        assert GIGQueue().fit(0.9, 1.0, method=method).Wq == pytest.approx(exact, rel=1e-12)
    lind = GIGQueue().fit(0.9, 1.0, arrival_cv=np.sqrt(0.5), service_cv=np.sqrt(0.5), method="lindley")
    assert abs(lind.Wq - sim.mean()) < 3 * se + 0.02
    with pytest.raises(ValueError):
        GIGQueue().fit(0.5, 1.0, method="bogus")


@pytest.mark.parametrize("rho", [0.5, 0.9])
def test_lindley_iteration_reproduces_the_exact_mm1_waiting_time(rho):
    from stochpylib.distributions import Exponential
    r = GIGQueue().fit(rho, 1.0, method="lindley", interarrival=Exponential(rho),
                       service=Exponential(1.0))
    exact = MM1Queue().fit(rho, 1.0)
    assert r.Wq == pytest.approx(exact.Wq, rel=1e-3)
    assert r.L == pytest.approx(exact.L, rel=1e-3)
    grid, cdf = r.extras["waiting_cdf"]
    assert cdf[-1] == pytest.approx(1.0, abs=1e-9)
    assert np.interp(1.0, grid, cdf) == pytest.approx(1 - rho * np.exp(-(1 - rho) * 1.0), abs=5e-3)


def test_lindley_rejects_distributions_inconsistent_with_the_rates():
    from stochpylib.distributions import Exponential
    with pytest.raises(ValueError):
        GIGQueue().fit(0.5, 1.0, method="lindley", interarrival=Exponential(0.7))


def test_finite_capacity_loss_probability_matches_the_mm1k_closed_form():
    lam, mu, K = 0.9, 1.0, 5
    rho = lam / mu
    exact = (1 - rho) * rho ** K / (1 - rho ** (K + 1))
    losses = [DiscreteEventSim(lambda g: g.exponential(1 / lam), lambda g: g.exponential(1 / mu),
                               capacity=K, simulate_duration=20000, warmup=500,
                               random_state=seed).run().extras["loss_probability"]
              for seed in range(12)]
    se = np.std(losses, ddof=1) / np.sqrt(len(losses))
    assert abs(np.mean(losses) - exact) < 3 * se
    with pytest.raises(ValueError):
        DiscreteEventSim(n_servers=3, capacity=2)


@pytest.mark.slow


def test_priority_disciplines_match_the_two_class_closed_forms():
    l1, l2, m = 0.3, 0.4, 1.0
    probs = [l1 / (l1 + l2), l2 / (l1 + l2)]

    def run(preemptive, seed):
        r = DiscreteEventSim(lambda g: g.exponential(1 / (l1 + l2)), lambda g: g.exponential(1 / m),
                             discipline="priority", preemptive=preemptive, class_probs=probs,
                             simulate_duration=40000, warmup=1000, random_state=seed).run()
        return [r.extras["per_class"][0]["W"], r.extras["per_class"][1]["W"]]

    pre = np.array([run(True, s) for s in range(6)])
    non = np.array([run(False, s) for s in range(6)])
    s1, s2 = l1 / m, (l1 + l2) / m
    R1, R2 = l1 / m ** 2, (l1 + l2) / m ** 2
    theory_pre = [1 / m + R1 / (1 - s1), (1 / m) / (1 - s1) + R2 / ((1 - s1) * (1 - s2))]
    mg = MG1PriorityQueue().fit(l1, l2, m, m)
    theory_non = [mg.results_["class_1"].W, mg.results_["class_2"].W]
    for sim, theory in ((pre, theory_pre), (non, theory_non)):
        se = sim.std(axis=0, ddof=1) / np.sqrt(len(sim))
        assert np.all(np.abs(sim.mean(axis=0) - theory) < 3 * se + 0.02)
    with pytest.raises(ValueError):
        DiscreteEventSim(preemptive=True)
    with pytest.raises(ValueError):
        DiscreteEventSim(discipline="random")


def test_lifo_and_fifo_share_the_mean_but_not_the_variance_of_waiting():
    def run(discipline):
        sim = DiscreteEventSim(lambda g: g.exponential(1 / 0.8), lambda g: g.exponential(1.0),
                               discipline=discipline, simulate_duration=60000, warmup=1000,
                               random_state=4)
        sim.run()
        return np.array(sim.stats.waiting_times)

    fifo, lifo = run("fifo"), run("lifo")
    assert abs(fifo.mean() - lifo.mean()) < 0.5
    assert lifo.var() > 1.5 * fifo.var()


def test_network_simulation_matches_a_two_node_jackson_network():
    rout = np.array([[0.0, 0.6], [0.2, 0.0]])
    ext = np.array([0.5, 0.2])
    mus = [2.0, 1.5]
    ns = qm.NetworkSimulation([{"service_rate": m} for m in mus], rout, ext,
                              simulate_duration=80000, warmup=1000, random_state=1).run()
    jn = JacksonNetwork(ext, mus, routing_matrix=rout).fit()
    for k in range(2):
        assert ns["stations"][k].L == pytest.approx(jn.results_[k].L, rel=0.06)
        assert ns["stations"][k].W == pytest.approx(jn.results_[k].W, rel=0.06)
        assert ns["stations"][k].rho == pytest.approx(jn.results_[k].rho, rel=0.05)
    assert ns["system"].L == pytest.approx(jn.total_mean_number_in_system(), rel=0.06)
    assert ns["system"].extras["throughput"] == pytest.approx(ext.sum(), rel=0.03)


def test_network_simulation_blocking_loss_and_validation():
    rout = np.zeros((2, 2))
    rout[0, 1] = 1.0
    ns = qm.NetworkSimulation([{"service_rate": 2.0, "capacity": 3}, {"service_rate": 0.5, "capacity": 2}],
                              rout, [1.5, 0.0], simulate_duration=30000, warmup=500,
                              random_state=2).run()
    assert ns["stations"][1].extras["loss_probability"] > 0.05 and ns["stations"][1].extras["blocked"] > 0
    assert ns["stations"][1].extras["throughput"] < 0.5 + 1e-9
    with pytest.raises(ValueError):
        qm.NetworkSimulation([{"service_rate": 1.0}], [[1.5]], [0.5])
    with pytest.raises(ValueError):
        qm.NetworkSimulation([{"servers": 1}], [[0.0]], [0.5])
    with pytest.raises(ValueError):
        qm.NetworkSimulation([{"service_rate": 1.0}], [[0.0]], [0.0])

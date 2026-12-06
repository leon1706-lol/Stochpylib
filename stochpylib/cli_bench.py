"""``spl bench`` -- time the performance options on real workloads.

Every row also checks the answer: a configuration that is fast and wrong fails, so a
speed-up can never hide a bug. Workloads are module-level functions (picklable, so the
process backend can run them); each returns ``(estimate, reference, std_error)`` where
``reference`` is a known value (checked within 4 SE) or ``None`` (checked finite).

    spl bench --quick                     default configuration only
    spl bench --matrix --save             every sensible configuration
    spl bench --n-jobs -1 --dtype float32 default vs. one custom configuration
"""

import json
import math
import socket
import statistics
import sys
import time
from datetime import datetime, timezone

from stochpylib.cli_machine import EXIT_FAIL, EXIT_OK, EXIT_USAGE, emit, fail, stochpylib_home


def _drift(t, x):
    return -0.5 * x


def _diffusion(t, x):
    return 0.3 + 0.0 * x


def _normal_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bs_call(S, K, T, r, sigma):
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    return S * _normal_cdf(d1) - K * math.exp(-r * T) * _normal_cdf(d1 - sigma * math.sqrt(T))


def _std_normal_logp(theta):
    import numpy as np

    return -0.5 * float(np.sum(np.asarray(theta) ** 2))


def wl_pi_mc(quick):
    from stochpylib import montecarlo as mc

    r = mc.pi_estimation(2_000_000 if quick else 20_000_000, random_state=1)
    return r.estimate, math.pi, r.std_error


def wl_gbm_option(quick):
    from stochpylib import financial_stochastics as fs

    r = fs.MonteCarloOptionPricing(100.0, 100.0, 1.0, 0.05, 0.2).price(
        "call", n_paths=400_000 if quick else 4_000_000, antithetic=False, random_state=2)
    return r.estimate, _bs_call(100.0, 100.0, 1.0, 0.05, 0.2), r.std_error


def wl_sde_paths(quick):
    import numpy as np

    from stochpylib import levy_processes as lv

    n, steps = (20_000, 64) if quick else (200_000, 252)
    sde = lv.SDE(_drift, _diffusion, 1.0)
    paths = lv.Euler_Maruyama(sde, 1.0, steps, n, random_state=3)
    end = np.asarray(paths)[:, -1].astype(np.float64)
    return float(end.mean()), math.exp(-0.5), float(end.std(ddof=1) / math.sqrt(n))


def wl_bootstrap(quick):
    import numpy as np

    from stochpylib import statistics as st

    n, boots = (2_000, 2_000) if quick else (10_000, 20_000)
    x = np.random.default_rng(4).standard_normal(n)
    r = st.bootstrap_ci(x, np.mean, n_boot=boots, random_state=5)
    ref = float(x.std(ddof=1) / math.sqrt(n))
    return r.std_error, ref, ref / math.sqrt(2.0 * boots)


def wl_garch_fit(quick):
    import numpy as np

    from stochpylib import timeseries as ts

    y = np.random.default_rng(6).standard_normal(1_500 if quick else 4_000)
    g = ts.GARCH(1, 1).fit(y)
    return float(g.persistence_), None, None


def wl_mcmc_rwm(quick):
    import numpy as np

    from stochpylib import advanced_mcmc as am

    n = 4_000 if quick else 20_000
    s = am.MetropolisHastings(_std_normal_logp, n_samples=n, n_warmup=1_000, n_chains=4).sample(np.zeros(2), random_state=7)
    draws = s.get_samples()
    return float(draws.mean()), 0.0, float(draws.std() / math.sqrt(n / 20.0))


# name -> (function, option fields the workload honours)
WORKLOADS = {
    "pi_mc": (wl_pi_mc, {"n_jobs", "parallel_backend", "chunk_size", "dtype", "device"}),
    "gbm_option": (wl_gbm_option, {"n_jobs", "parallel_backend", "chunk_size", "dtype", "device"}),
    "sde_paths": (wl_sde_paths, {"n_jobs", "parallel_backend", "chunk_size", "dtype", "device"}),
    "bootstrap": (wl_bootstrap, {"n_jobs", "parallel_backend", "chunk_size"}),
    "garch_fit": (wl_garch_fit, {"jit"}),
    "mcmc_rwm": (wl_mcmc_rwm, {"n_jobs", "parallel_backend"}),
}

OPTION_FLAGS = ("n_jobs", "parallel_backend", "device", "dtype", "jit")


def standard_matrix(*, cupy=False, numba=False):
    configs = {
        "default": {},
        "threads-all": {"n_jobs": -1, "parallel_backend": "thread"},
        "processes-all": {"n_jobs": -1, "parallel_backend": "process"},
        "float32": {"dtype": "float32"},
    }
    if numba:
        configs["numba"] = {"jit": "numba"}
    if cupy:
        configs["cuda-f64"] = {"device": "cuda"}
        configs["cuda-f32"] = {"device": "cuda", "dtype": "float32"}
    return configs


def check_row(value, ref, se):
    """``ok`` / ``FAIL``: within 4 SE of the reference, or finite when there is none."""
    if value is None or not math.isfinite(value):
        return "FAIL"
    if ref is None:
        return "ok"
    return "ok" if abs(value - ref) <= 4.0 * max(se or 0.0, 1e-12) else "FAIL"


def run_one(workload, cfg, quick, repeat, *, clock=time.perf_counter):
    """Time ``workload`` under ``cfg`` (one untimed warm-up, then the median of ``repeat``)."""
    from stochpylib import _config

    fn = WORKLOADS[workload][0]
    with _config.options(**cfg):
        fn(True)
        times, last = [], None
        for _ in range(max(1, repeat)):
            t0 = clock()
            last = fn(quick)
            times.append(clock() - t0)
    value, ref, se = last
    return {"seconds": statistics.median(times), "estimate": value, "reference": ref,
            "check": check_row(value, ref, se)}


def run_bench(configs, workloads, quick, repeat, *, runner=run_one):
    """Rows for every ``(config, workload)``; unsupported combinations are ``n/a`` and a
    raising run is an ``error`` row, never a crash."""
    rows = []
    for cname, cfg in configs.items():
        for wname in workloads:
            row = {"config": cname, "workload": wname}
            if cfg and not set(cfg) <= WORKLOADS[wname][1]:
                row["check"] = "n/a"
                rows.append(row)
                continue
            try:
                row.update(runner(wname, cfg, quick, repeat))
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"[:200]
            rows.append(row)
    base = {r["workload"]: r["seconds"] for r in rows if r["config"] == "default" and "seconds" in r}
    for r in rows:
        if "seconds" in r and r["workload"] in base and r["seconds"] > 0:
            r["speedup_vs_default"] = base[r["workload"]] / r["seconds"]
    return rows


def render_bench(rows):
    out = [f"{'config':<15}{'workload':<13}{'seconds':>9}{'speedup':>9}  {'estimate':>12}  check"]
    for r in rows:
        if "error" in r:
            out.append(f"{r['config']:<15}{r['workload']:<13}{'ERROR':>9}{'':>9}  {r['error']}")
        elif r.get("check") == "n/a":
            out.append(f"{r['config']:<15}{r['workload']:<13}{'n/a':>9}")
        else:
            sp = r.get("speedup_vs_default")
            out.append(f"{r['config']:<15}{r['workload']:<13}{r['seconds']:>9.3f}"
                       f"{(f'{sp:.2f}x' if sp else '-'):>9}  {r['estimate']:>12.5g}  {r['check']}")
    return "\n".join(out)


def cmd_bench(args, runner=run_one, hardware=None):
    from stochpylib import _config
    from stochpylib.utils import _backends

    names = args.workload or list(WORKLOADS)
    unknown = [n for n in names if n not in WORKLOADS]
    if unknown:
        return fail("bench", f"unknown workload(s) {unknown}; choose from {sorted(WORKLOADS)}", EXIT_USAGE)
    flags = {k: getattr(args, k) for k in OPTION_FLAGS if getattr(args, k, None) is not None}
    try:
        _config.make(None, **flags)
    except ValueError as exc:
        return fail("bench", str(exc), EXIT_USAGE)
    if args.matrix:
        facts_cupy = hardware["cupy"] if hardware else _backends.cupy_facts()
        facts_numba = hardware["numba"] if hardware else _backends.numba_facts()
        configs = standard_matrix(cupy=bool(facts_cupy.get("device_count")),
                                  numba=bool(facts_numba.get("installed") and not facts_numba.get("error")))
    else:
        configs = {"default": {}}
        if flags:
            configs["flags"] = flags
    rows = run_bench(configs, names, args.quick, args.repeat, runner=runner)
    report = {"host": socket.gethostname(), "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "python": sys.version.split()[0], "quick": bool(args.quick), "rows": rows}
    if args.save:
        out = stochpylib_home() / "bench" / f"{report['host']}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
        report["saved"] = str(out)
    emit(report, args.json, lambda d: render_bench(d["rows"]) + (f"\nsaved {d['saved']}" if "saved" in d else ""))
    done = [r for r in rows if r.get("check") != "n/a"]
    return EXIT_FAIL if done and all("error" in r for r in done) else EXIT_OK


def add_parser(sub):
    p = sub.add_parser("bench", help="time the performance options on real workloads (and check the answers)")
    p.add_argument("--matrix", action="store_true", help="every sensible configuration")
    p.add_argument("--workload", action="append", metavar="NAME", help=f"one of {', '.join(WORKLOADS)} (repeatable)")
    p.add_argument("--quick", action="store_true", help="smaller sizes")
    p.add_argument("--repeat", type=int, default=3, help="timed runs per row (median is reported)")
    p.add_argument("--save", action="store_true", help="write ~/.stochpylib/bench/<host>.json")
    p.add_argument("--json", action="store_true")
    p.add_argument("--n-jobs", dest="n_jobs", type=int, default=None)
    p.add_argument("--parallel-backend", dest="parallel_backend", default=None,
                   choices=("serial", "thread", "process", "auto"))
    p.add_argument("--device", default=None, choices=("cpu", "cuda", "auto"))
    p.add_argument("--dtype", default=None, choices=("float64", "float32"))
    p.add_argument("--jit", default=None, choices=("off", "auto", "numba"))
    return p

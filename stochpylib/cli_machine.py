"""``spl hardware`` -- what this machine is, whether the fast paths work on it, and the
saved performance profile.

* ``spl hardware show``    detected CPU/RAM/GPU/CuPy/numba, the machine class and hints.
* ``spl hardware verify``  the arrival proof: every performance path is run and compared
                           against the plain CPU result (a fast path that is wrong fails).
* ``spl hardware profile`` show / write / clear the saved profile (``~/.stochpylib``); it
                           applies only after ``stochpylib.utils.use_profile()`` or with
                           ``STOCHPYLIB_PROFILE=1``.

Every probe takes injectable ``run=``/``which=``/``facts=`` arguments with real defaults,
so the tests exercise every branch without a GPU. numpy/scipy are imported lazily so
``spl --version`` and the other light commands stay fast.
"""

import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_USAGE = 2

SMALL_RAM_GB = 8.0
WORKSTATION_RAM_GB = 24.0
SERVER_RAM_GB = 32.0
SERVER_LOGICAL_CORES = 16
GB_PER_TEST_WORKER = 1.5
MIN_DRIVER_FOR_CUDA13 = 580
BLACKWELL_MIN_CUDA_RUNTIME = 12080


def emit(data, as_json, render):
    """Print ``data`` as JSON, or ``render(data)`` as text."""
    if as_json:
        print(json.dumps(data, indent=2, sort_keys=True, default=str))
    else:
        print(render(data))


def fail(command, message, code=EXIT_FAIL):
    print(f"spl {command}: {message}", file=sys.stderr)
    return code


def stochpylib_home():
    from stochpylib import _config
    return _config.stochpylib_home()


def run_capture(cmd, timeout=15):
    """``(returncode, stdout)``; ``(127, "")`` when the program is missing or hangs."""
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return 127, ""
    return proc.returncode, proc.stdout


def _is_windows(windows=None):
    return sys.platform == "win32" if windows is None else windows


def ram_gb(*, windows=None, run=run_capture, sysconf=None):
    """Installed RAM in GB (1e9 bytes) or ``None`` when it cannot be read."""
    if _is_windows(windows):
        try:
            import ctypes

            class _Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                            ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                            ("tpage", ctypes.c_ulonglong), ("apage", ctypes.c_ulonglong),
                            ("tvirt", ctypes.c_ulonglong), ("avirt", ctypes.c_ulonglong),
                            ("ext", ctypes.c_ulonglong)]

            status = _Status()
            status.length = ctypes.sizeof(_Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return round(status.total / 1e9, 1)
        except Exception:
            return None
        return None
    if sys.platform == "darwin":
        code, out = run(["sysctl", "-n", "hw.memsize"])
        try:
            return round(int(out.strip()) / 1e9, 1) if code == 0 else None
        except ValueError:
            return None
    try:
        conf = sysconf or os.sysconf
        return round(conf("SC_PAGE_SIZE") * conf("SC_PHYS_PAGES") / 1e9, 1)
    except (ValueError, OSError, AttributeError):
        return None


def _physical_from_cpuinfo(text):
    pairs, name = set(), None
    phys = core = None
    for line in text.splitlines() + [""]:
        if not line.strip():
            if phys is not None and core is not None:
                pairs.add((phys, core))
            phys = core = None
            continue
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if key == "model name" and name is None:
            name = value
        elif key == "physical id":
            phys = value
        elif key == "core id":
            core = value
    return name, (len(pairs) or None)


def cpu_facts(run=run_capture, *, windows=None, cpuinfo_text=None):
    """``{name, logical, physical}``; physical falls back to the logical count."""
    logical = os.cpu_count() or 1
    name = platform.processor() or "unknown"
    physical = None
    if _is_windows(windows):
        code, out = run(["powershell", "-NoProfile", "-Command",
                         'Get-CimInstance Win32_Processor | ForEach-Object '
                         '{ "$($_.Name)|$($_.NumberOfCores)" }'])
        if code == 0:
            names, cores = [], 0
            for line in out.splitlines():
                label, _, count = line.partition("|")
                if count.strip().isdigit():
                    names.append(label.strip())
                    cores += int(count)
            if cores:
                physical, name = cores, names[0]
    elif sys.platform == "darwin":
        code, out = run(["sysctl", "-n", "hw.physicalcpu"])
        if code == 0 and out.strip().isdigit():
            physical = int(out.strip())
    else:
        text = cpuinfo_text
        if text is None:
            try:
                text = Path("/proc/cpuinfo").read_text(errors="replace")
            except OSError:
                text = ""
        found_name, physical = _physical_from_cpuinfo(text)
        name = found_name or name
    return {"name": name, "logical": logical, "physical": physical or logical}


def gpu_facts(run=run_capture):
    """First NVIDIA GPU from ``nvidia-smi`` or ``None``."""
    code, out = run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap",
                     "--format=csv,noheader"])
    if code != 0 or not out.strip():
        return None
    parts = [p.strip() for p in out.strip().splitlines()[0].split(",")]
    if len(parts) < 4:
        return None
    digits = "".join(ch for ch in parts[1].split()[0] if ch.isdigit())
    return {"name": parts[0], "vram_gb": round(int(digits) * 1.048576 / 1000, 1) if digits else None,
            "driver": parts[2], "capability": parts[3]}


def blas_facts():
    try:
        import numpy as np

        cfg = np.show_config(mode="dicts")
        return (cfg.get("Build Dependencies", {}).get("blas", {}) or {}).get("name", "unknown")
    except Exception:
        return "unknown"


def default_probes():
    from stochpylib.utils import _backends
    return {
        "cpu": cpu_facts,
        "ram_gb": ram_gb,
        "gpu": gpu_facts,
        "cupy": _backends.cupy_facts,
        "numba": _backends.numba_facts,
        "blas": blas_facts,
    }


def recommended_workers(physical, ram):
    """Parallel test shards: one per physical core, at most one per 1.5 GB of RAM."""
    if ram is None:
        return max(1, int(physical))
    return max(1, min(int(physical), int(ram // GB_PER_TEST_WORKER)))


def detect_hardware(probes=None, env=None):
    """Everything ``spl hardware show`` reports, as a plain dict (probes injectable)."""
    from stochpylib import _config

    probes = {**default_probes(), **(probes or {})}
    env = os.environ if env is None else env
    cpu, ram = probes["cpu"](), probes["ram_gb"]()
    try:
        values, error = _config.read_profile(), None
    except ValueError as problem:
        values, error = None, str(problem)
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": cpu,
        "ram_gb": ram,
        "gpu": probes["gpu"](),
        "cupy": probes["cupy"](),
        "numba": probes["numba"](),
        "blas": probes["blas"](),
        "thread_env": {k: env.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                               "MKL_NUM_THREADS") if env.get(k)},
        "profile": {"path": str(_config.profile_path()), "values": values, "error": error,
                    "opted_in": _config.profile_opted_in()},
        "test_workers": recommended_workers(cpu["physical"], ram),
    }


def hardware_class(hw):
    """``small`` (< 8 GB) | ``workstation`` (>= 24 GB and an NVIDIA GPU) | ``server``
    (no GPU, >= 16 logical cores, >= 32 GB) | ``standard``."""
    ram = hw.get("ram_gb")
    if ram is not None and ram < SMALL_RAM_GB:
        return "small"
    if ram is not None and ram >= WORKSTATION_RAM_GB and hw.get("gpu"):
        return "workstation"
    if (not hw.get("gpu") and ram is not None and ram >= SERVER_RAM_GB
            and hw["cpu"]["logical"] >= SERVER_LOGICAL_CORES):
        return "server"
    return "standard"


def hardware_hints(hw):
    """One actionable line per gap between this machine and a working fast setup."""
    hints = []
    cls = hardware_class(hw)
    gpu, cupy, numba = hw.get("gpu"), hw.get("cupy") or {}, hw.get("numba") or {}
    if gpu:
        cap = float(gpu["capability"]) if gpu.get("capability", "").replace(".", "").isdigit() else 0.0
        if not cupy.get("installed"):
            hints.append('NVIDIA GPU found but CuPy is missing: pip install "stochpylib[gpu-cuda13]"')
        elif cupy.get("error"):
            hints.append(f"CuPy is installed but broken ({cupy['error']}): reinstall "
                         '"stochpylib[gpu-cuda13]" and update the NVIDIA driver')
        elif cupy.get("device_count", 1) == 0:
            hints.append("CuPy sees no CUDA device: update the NVIDIA driver and restart")
        elif cap >= 12.0 and cupy.get("cuda_runtime", BLACKWELL_MIN_CUDA_RUNTIME) < BLACKWELL_MIN_CUDA_RUNTIME:
            hints.append("this GPU (Blackwell, sm_120) needs a CuPy built for CUDA >= 12.8: "
                         'pip install "stochpylib[gpu-cuda13]"')
        driver = gpu.get("driver", "").split(".")[0]
        if driver.isdigit() and int(driver) < MIN_DRIVER_FOR_CUDA13 and cupy.get("installed"):
            hints.append(f"NVIDIA driver {gpu['driver']} is older than R{MIN_DRIVER_FOR_CUDA13}, "
                         "which CUDA 13 CuPy wheels need: update the driver")
    elif cls in ("workstation", "server", "standard") and cupy.get("installed") and not cupy.get("device_count"):
        hints.append("CuPy is installed but no NVIDIA GPU was found: the CPU paths are used")
    if cls in ("workstation", "server") and not numba.get("installed"):
        hints.append('numba is missing (jit="auto" stays on the legacy loops): pip install "stochpylib[numba]"')
    if numba.get("error"):
        hints.append(f"numba is installed but unusable ({numba['error']}); jit='auto' falls back to the "
                     "legacy loops (numba pins an older NumPy: use a fresh venv)")
    if hw.get("thread_env", {}).get("OMP_NUM_THREADS") == "1" and cls != "small":
        hints.append("OMP_NUM_THREADS=1 is set globally: BLAS/numpy run single-threaded here")
    if hw["profile"].get("error"):
        hints.append(hw["profile"]["error"])
    if cls == "small":
        hints.append("small machine: run the test suite in 1-3 module batches "
                     "(python development/scripts/run_tests.py --workers 1)")
    return hints


def render_hardware(hw):
    cpu, gpu, cupy, numba = hw["cpu"], hw["gpu"], hw["cupy"], hw["numba"]
    lines = [
        f"class:    {hardware_class(hw)}",
        f"os:       {hw['os']}",
        f"python:   {hw['python']}",
        f"cpu:      {cpu['name']} ({cpu['physical']} cores / {cpu['logical']} threads)",
        f"ram:      {hw['ram_gb']} GB" if hw["ram_gb"] is not None else "ram:      unknown",
        (f"gpu:      {gpu['name']} ({gpu['vram_gb']} GB, driver {gpu['driver']}, "
         f"sm_{gpu['capability'].replace('.', '')})") if gpu else "gpu:      none found (nvidia-smi)",
    ]
    if cupy.get("installed") and not cupy.get("error") and cupy.get("device_count"):
        lines.append(f"cupy:     {cupy['version']} (CUDA runtime {cupy['cuda_runtime']}, "
                     f"{cupy.get('name', '?')})")
    elif cupy.get("installed"):
        lines.append(f"cupy:     installed, not usable ({cupy.get('error', 'no device')})")
    else:
        lines.append("cupy:     not installed")
    lines.append(f"numba:    {numba.get('version', 'not installed')}"
                 if numba.get("installed") and not numba.get("error")
                 else (f"numba:    installed, not usable ({numba['error']})" if numba.get("error")
                       else "numba:    not installed"))
    lines.append(f"blas:     {hw['blas']}")
    prof = hw["profile"]
    state = ("error: " + prof["error"]) if prof["error"] else (
        f"{prof['values']}" if prof["values"] is not None else "none saved")
    lines.append(f"profile:  {state}  [{'opted in' if prof['opted_in'] else 'not applied by default'}]")
    lines.append(f"tests:    {hw['test_workers']} parallel shard(s) fit this machine")
    lines += [f"hint:     {h}" for h in hw.get("hints", [])]
    return "\n".join(lines)


def cmd_hardware_show(args, probes=None):
    hw = detect_hardware(probes)
    hw["class"] = hardware_class(hw)
    hw["hints"] = hardware_hints(hw)
    emit(hw, args.json, render_hardware)
    return EXIT_OK


def _row(name, status, detail):
    return {"name": name, "status": status, "detail": detail}


def _guard(name, fn):
    try:
        return fn()
    except Exception as exc:
        return _row(name, "fail", f"{type(exc).__name__}: {exc}")


def _check_parallel_invariance(quick):
    from stochpylib import montecarlo as mc

    n = 40_000 if quick else 400_000
    a = mc.pi_estimation(n, random_state=7, n_jobs=1)
    b = mc.pi_estimation(n, random_state=7, n_jobs=2, parallel_backend="thread")
    ok = a.estimate == b.estimate and a.std_error == b.std_error
    return _row("parallel-invariance", "ok" if ok else "fail",
                f"pi={a.estimate:.5f} with 1 and 2 workers" if ok else
                f"1 worker {a.estimate!r} != 2 workers {b.estimate!r}")


def _check_parallel_paths(quick):
    import numpy as np

    from stochpylib import levy_processes as lv

    sde = lv.SDE(lambda t, x: -0.5 * x, lambda t, x: 0.3 + 0 * x, 1.0)
    n = 2_000 if quick else 20_000
    a = lv.Euler_Maruyama(sde, 1.0, 50, n, random_state=3, n_jobs=1)
    b = lv.Euler_Maruyama(sde, 1.0, 50, n, random_state=3, n_jobs=2, parallel_backend="thread")
    ok = bool(np.array_equal(a, b))
    return _row("parallel-paths", "ok" if ok else "fail",
                f"{n} Euler-Maruyama paths identical for 1 and 2 workers" if ok
                else "paths differ between worker counts")


def _check_float32(quick):
    import numpy as np

    from stochpylib import levy_processes as lv

    sde = lv.SDE(lambda t, x: -0.5 * x, lambda t, x: 0.3 + 0 * x, 1.0)
    n = 20_000 if quick else 200_000
    p64 = lv.Euler_Maruyama(sde, 1.0, 50, n, random_state=3)
    p32 = lv.Euler_Maruyama(sde, 1.0, 50, n, random_state=3, dtype="float32")
    se = float(p64[:, -1].std() / np.sqrt(n))
    gap = abs(float(p32[:, -1].mean(dtype=np.float64)) - float(p64[:, -1].mean())) / se
    ok = p32.dtype == np.float32 and gap < 4.5
    return _row("float32", "ok" if ok else "fail",
                f"float32 end-mean within {gap:.1f} SE of float64 ({n} paths)")


def _check_numba():
    import numpy as np

    from stochpylib import _config, _kernels
    from stochpylib.utils import _backends

    facts = _backends.numba_facts()
    if not facts.get("installed"):
        return _row("numba", "skip", "numba not installed")
    if facts.get("error"):
        return _row("numba", "skip", facts["error"])
    rng = np.random.default_rng(1)
    e2 = rng.standard_normal(2_000) ** 2
    alpha, beta = np.array([0.08]), np.array([0.9])
    with _config.options(jit="numba"):
        jitted = _kernels.get("garch_variance")(e2, 0.05, alpha, beta, float(e2[:75].mean()))
    pure = _kernels.garch_variance(e2, 0.05, alpha, beta, float(e2[:75].mean()))
    err = float(np.max(np.abs(jitted - pure) / np.abs(pure)))
    return _row("numba", "ok" if err < 1e-12 else "fail", f"jitted GARCH filter vs pure: max rel err {err:.1e}")


def _cupy_ready():
    from stochpylib.utils import _backends
    return _backends.cupy_has_device()


def _check_cupy_device(hw_gpu):
    from stochpylib.utils import _backends

    facts = _backends.cupy_facts()
    if not facts.get("installed"):
        return _row("cupy-device", "fail" if hw_gpu else "skip",
                    "CuPy not installed but an NVIDIA GPU is present" if hw_gpu else "CuPy not installed")
    if facts.get("error") or not facts.get("device_count"):
        return _row("cupy-device", "fail" if hw_gpu else "skip", facts.get("error", "CuPy sees no device"))
    return _row("cupy-device", "ok", f"{facts.get('name', '?')} sm_{facts.get('capability', '?').replace('.', '')}, "
                f"CUDA runtime {facts['cuda_runtime']}")


def _check_cupy_kernel():
    from stochpylib.utils import _backends

    ok = _backends.cupy_kernel_check()
    return _row("cupy-kernel", "ok" if ok else "fail", "NVRTC compiled and ran a kernel for this GPU"
                if ok else "kernel result was wrong")


def _check_gpu_agreement(dtype, tol):
    import numpy as np

    from stochpylib.utils.performance import GPUBackend

    name = f"gpu-agreement-{'f32' if dtype == 'float32' else 'f64'}"
    cpu = GPUBackend("numpy", dtype="float64").simulate_gbm(100.0, 0.05, 0.2, 1.0, 64, 20_000, random_state=11)
    gpu = GPUBackend("cupy", dtype=dtype).simulate_gbm(100.0, 0.05, 0.2, 1.0, 64, 20_000, random_state=11)
    rel = float(np.max(np.abs(gpu.astype(np.float64) - cpu) / np.abs(cpu)))
    return _row(name, "ok" if rel <= tol else "fail", f"GBM paths vs numpy: max rel err {rel:.1e} (tol {tol:.0e})")


def _check_gpu_price(quick):
    import math

    from stochpylib import financial_stochastics as fs
    from stochpylib.utils.performance import GPUBackend

    n = 400_000 if quick else 4_000_000
    bs = fs.BlackScholes(100.0, 100.0, 1.0, 0.05, 0.2).price("call") \
        if hasattr(fs, "BlackScholes") else None
    gb = GPUBackend("cupy", native_rng=True, dtype="float32")
    res = fs.MonteCarloOptionPricing(100.0, 100.0, 1.0, 0.05, 0.2).price(
        "call", n_paths=n, random_state=5, backend=gb, antithetic=False)
    if bs is None:
        d1 = (math.log(1.0) + (0.05 + 0.02) * 1.0) / 0.2
        d2 = d1 - 0.2
        cdf = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))  # noqa: E731
        bs = 100.0 * cdf(d1) - 100.0 * math.exp(-0.05) * cdf(d2)
    z = abs(res.estimate - float(bs)) / res.std_error
    return _row("gpu-mc-price", "ok" if z < 4.0 else "fail",
                f"{n} GPU float32 paths: {res.estimate:.4f} vs Black-Scholes {float(bs):.4f} ({z:.1f} SE)")


def verify_hardware(*, cpu_only=False, quick=False, gpu_present=None, checks=None):
    """Ordered checks as ``{name, status: ok|fail|skip, detail}``; a raising check is a
    ``fail`` row, never a crash. ``checks`` replaces the GPU group (tests inject fakes)."""
    if gpu_present is None:
        gpu_present = gpu_facts() is not None
    rows = [
        _guard("parallel-invariance", lambda: _check_parallel_invariance(quick)),
        _guard("parallel-paths", lambda: _check_parallel_paths(quick)),
        _guard("float32", lambda: _check_float32(quick)),
        _guard("numba", _check_numba),
    ]
    gpu_checks = checks or [
        ("cupy-device", lambda: _check_cupy_device(gpu_present)),
        ("cupy-kernel", _check_cupy_kernel),
        ("gpu-agreement-f64", lambda: _check_gpu_agreement("float64", 1e-12)),
        ("gpu-agreement-f32", lambda: _check_gpu_agreement("float32", 1e-4)),
        ("gpu-mc-price", lambda: _check_gpu_price(quick)),
    ]
    if cpu_only:
        rows += [_row(n, "skip", "--cpu-only") for n, _ in gpu_checks]
        return rows
    device_row = None
    for name, fn in gpu_checks:
        if device_row is not None and device_row["status"] != "ok":
            rows.append(_row(name, "skip", "no usable CuPy device"))
            continue
        row = _guard(name, fn)
        rows.append(row)
        if name == "cupy-device":
            device_row = row
    return rows


def render_verify(report):
    out = []
    for row in report["checks"]:
        tag = {"ok": "[ok  ]", "fail": "[FAIL]", "skip": "[skip]"}[row["status"]]
        out.append(f"{tag} {row['name']}: {row['detail']}")
    out.append("PASSED" if report["passed"] else "FAILED")
    return "\n".join(out)


def cmd_hardware_verify(args, probes=None, checks=None):
    hw = detect_hardware(probes)
    rows = verify_hardware(cpu_only=args.cpu_only, quick=args.quick, gpu_present=bool(hw["gpu"]),
                           checks=checks)
    passed = not any(r["status"] == "fail" for r in rows)
    report = {"host": socket.gethostname(), "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "class": hardware_class(hw), "hardware": hw, "checks": rows, "passed": passed,
              "cpu_only": bool(args.cpu_only)}
    out = Path(args.out) if args.out else stochpylib_home() / "hardware" / f"{report['host']}-verify.json"
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"spl hardware verify: could not write {out}: {exc}", file=sys.stderr)
    emit(report, args.json, render_verify)
    return EXIT_OK if passed else EXIT_FAIL


def parse_option_pairs(pairs):
    """``["n_jobs=-1", "dtype=float32"]`` -> a validated options dict."""
    values = {}
    for pair in pairs or []:
        key, sep, raw = pair.partition("=")
        if not sep:
            raise ValueError(f"--option expects KEY=VALUE, got {pair!r}")
        raw = raw.strip()
        if raw.lower() in ("none", "null"):
            value = None
        else:
            try:
                value = json.loads(raw)
            except ValueError:
                value = raw
        values[key.strip()] = value
    return values


def cmd_hardware_profile(args, probes=None):
    from stochpylib import _config

    path = _config.profile_path()
    if args.set and args.clear:
        return fail("hardware profile", "--set and --clear cannot be combined", EXIT_USAGE)
    try:
        extra = parse_option_pairs(args.option)
    except ValueError as exc:
        return fail("hardware profile", str(exc), EXIT_USAGE)
    if args.clear or args.set == "default":
        if args.dry_run:
            print(f"would clear {path}")
            return EXIT_OK
        print(f"cleared {path}" if _config.clear_profile() else f"no profile at {path}")
        return EXIT_OK
    if args.set or extra:
        values = dict(_config.PRESETS.get(args.set, {})) if args.set else {}
        values.update(extra)
        try:
            _config.from_dict(values)
        except ValueError as exc:
            return fail("hardware profile", str(exc), EXIT_USAGE)
        if args.set and not args.yes:
            cls = hardware_class(detect_hardware(probes))
            wanted = {"workstation": "workstation", "server": "server"}.get(args.set)
            if wanted and cls != wanted:
                return fail("hardware profile",
                            f"this machine is class {cls!r}, not {wanted!r}; add --yes to write it anyway",
                            EXIT_USAGE)
        if args.dry_run:
            print(f"would write {path}: {json.dumps(values, sort_keys=True)}")
            return EXIT_OK
        _config.write_profile(values)
        print(f"wrote {path}: {json.dumps(values, sort_keys=True)}\n"
              "applies only with STOCHPYLIB_PROFILE=1 or stochpylib.utils.use_profile()")
        return EXIT_OK
    try:
        values = _config.read_profile()
    except ValueError as exc:
        return fail("hardware profile", str(exc))
    data = {"path": str(path), "values": values, "opted_in": _config.profile_opted_in()}

    def render(d):
        state = "no profile saved (defaults: n_jobs=None, float64, cpu)" if d["values"] is None else json.dumps(d["values"], sort_keys=True)
        return (f"{d['path']}\n{state}\napplied by default: {'yes (STOCHPYLIB_PROFILE set)' if d['opted_in'] else 'no (opt in with STOCHPYLIB_PROFILE=1 or utils.use_profile())'}")

    emit(data, args.json, render)
    return EXIT_OK


def add_parsers(sub):
    """Register ``hardware`` on an argparse subparsers object."""
    p = sub.add_parser("hardware", help="detect this machine, prove the fast paths, manage the profile")
    hs = p.add_subparsers(dest="hardware_command", metavar="<show|verify|profile>")
    p_show = hs.add_parser("show", help="CPU/RAM/GPU/CuPy/numba, machine class and hints")
    p_show.add_argument("--json", action="store_true")
    p_ver = hs.add_parser("verify", help="run every performance path and compare it with the CPU result")
    p_ver.add_argument("--cpu-only", action="store_true", help="skip the GPU checks")
    p_ver.add_argument("--quick", action="store_true", help="smaller sizes")
    p_ver.add_argument("--out", metavar="FILE", help="report path (default ~/.stochpylib/hardware/<host>-verify.json)")
    p_ver.add_argument("--json", action="store_true")
    p_prof = hs.add_parser("profile", help="show, write or clear the saved performance profile")
    p_prof.add_argument("--set", choices=("workstation", "server", "default"))
    p_prof.add_argument("--option", action="append", metavar="KEY=VALUE", help="set one option (repeatable)")
    p_prof.add_argument("--clear", action="store_true")
    p_prof.add_argument("--yes", action="store_true", help="write a preset even if the machine class differs")
    p_prof.add_argument("--dry-run", action="store_true", dest="dry_run")
    p_prof.add_argument("--json", action="store_true")
    return p


def run_hardware(args):
    command = getattr(args, "hardware_command", None)
    if command == "show":
        return cmd_hardware_show(args)
    if command == "verify":
        return cmd_hardware_verify(args)
    if command == "profile":
        return cmd_hardware_profile(args)
    return fail("hardware", "choose one of: show, verify, profile", EXIT_USAGE)


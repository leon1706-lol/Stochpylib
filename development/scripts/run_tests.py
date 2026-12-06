"""Parallel test runner without extra dependencies (no pytest-xdist).

    python development/scripts/run_tests.py [--workers N|auto] [--only a,b] [-m EXPR]
                                            [--timeout S] [--list]

Each ``tests/<folder>`` is one shard: a separate ``pytest`` process with single-threaded
BLAS, at most ``--workers`` at a time, longest shards first. ``auto`` sizes the pool from
``spl hardware`` (one worker per physical core, at most one per 1.5 GB of RAM), so a 4 GB
laptop gets 1 and a 32 GB workstation gets all its cores. Exits 1 if any shard failed or
timed out.
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"
SINGLE_THREAD_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def discover_shards(tests_dir=TESTS):
    """Test folders (any directory holding a ``tests.py``), largest test file first."""
    shards = []
    for sub in sorted(p for p in Path(tests_dir).iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        files = list(sub.glob("*.py"))
        if (sub / "tests.py").is_file():
            shards.append((sub.name, sum(f.stat().st_size for f in files)))
    return [name for name, _ in sorted(shards, key=lambda s: (-s[1], s[0]))]


def parse_junit(path):
    """``(passed, failed, skipped)`` from a junit file; ``None`` if it is missing or broken."""
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return None
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    total = sum(int(s.get("tests", 0)) for s in suites)
    failed = sum(int(s.get("failures", 0)) + int(s.get("errors", 0)) for s in suites)
    skipped = sum(int(s.get("skipped", 0)) for s in suites)
    return total - failed - skipped, failed, skipped


def run_shard(name, junit_dir, *, marker=None, timeout=None, python=sys.executable, runner=subprocess.run):
    """Run one shard; the result row is ``{shard, passed, failed, skipped, seconds, status}``."""
    junit = Path(junit_dir) / f"{name}.xml"
    cmd = [python, "-m", "pytest", f"tests/{name}", "-q", "-p", "no:cacheprovider", f"--junitxml={junit}"]
    if marker:
        cmd += ["-m", marker]
    env = {**os.environ, **{k: os.environ.get(k, v) for k, v in SINGLE_THREAD_ENV.items()}}
    start = time.perf_counter()
    try:
        proc = runner(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
        code, tail = proc.returncode, (proc.stdout or "")[-1500:]
        status = "ok" if code in (0, 5) else "FAIL"
    except subprocess.TimeoutExpired:
        code, tail, status = None, "", "TIMEOUT"
    counts = parse_junit(junit) or (0, 0, 0)
    if status == "ok" and counts[1]:
        status = "FAIL"
    return {"shard": name, "passed": counts[0], "failed": counts[1], "skipped": counts[2],
            "seconds": time.perf_counter() - start, "status": status, "code": code, "tail": tail}


def run_all(shards, workers, *, marker=None, timeout=None, runner=subprocess.run, junit_dir=None):
    junit_dir = junit_dir or tempfile.mkdtemp(prefix="spl-junit-")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(run_shard, s, junit_dir, marker=marker, timeout=timeout, runner=runner)
                   for s in shards]
        return [f.result() for f in futures]


def auto_workers():
    sys.path.insert(0, str(ROOT))
    from stochpylib.cli_machine import cpu_facts, ram_gb, recommended_workers

    return recommended_workers(cpu_facts()["physical"], ram_gb())


def render(rows):
    out = [f"{'shard':<24}{'passed':>8}{'failed':>8}{'skipped':>9}{'seconds':>9}  status"]
    for r in rows:
        out.append(f"{r['shard']:<24}{r['passed']:>8}{r['failed']:>8}{r['skipped']:>9}{r['seconds']:>9.1f}  {r['status']}")
    out.append(f"{'total':<24}{sum(r['passed'] for r in rows):>8}{sum(r['failed'] for r in rows):>8}"
               f"{sum(r['skipped'] for r in rows):>9}")
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="run_tests.py", description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--workers", default="auto", help="N or 'auto' (default)")
    parser.add_argument("--only", help="comma-separated shard names")
    parser.add_argument("-m", dest="marker", help="pytest -m expression")
    parser.add_argument("--timeout", type=float, default=None, help="seconds per shard")
    parser.add_argument("--list", action="store_true", help="print the shards and exit")
    args = parser.parse_args(argv)
    shards = discover_shards()
    if args.only:
        wanted = [s.strip() for s in args.only.split(",") if s.strip()]
        unknown = [w for w in wanted if w not in shards]
        if unknown:
            print(f"run_tests.py: unknown shard(s) {unknown}; choose from {shards}", file=sys.stderr)
            return 2
        shards = [s for s in shards if s in wanted]
    if args.list:
        print("\n".join(shards))
        return 0
    try:
        workers = auto_workers() if args.workers == "auto" else int(args.workers)
    except ValueError:
        print(f"run_tests.py: --workers expects a number or 'auto', got {args.workers!r}", file=sys.stderr)
        return 2
    workers = max(1, min(workers, len(shards)))
    print(f"{len(shards)} shard(s), {workers} worker(s)", flush=True)
    rows = run_all(shards, workers, marker=args.marker, timeout=args.timeout)
    print(render(rows))
    for r in rows:
        if r["status"] != "ok":
            print(f"\n--- {r['shard']} ({r['status']}) ---\n{r['tail']}")
    return 0 if all(r["status"] == "ok" for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())

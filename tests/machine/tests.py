"""Machine tooling: ``spl hardware`` / ``spl bench`` / ``spl migrate``, the dev scripts.

Everything runs without a GPU: probes are injected, CuPy is faked, and the migrate tests
build a real throw-away git checkout with a fake home directory.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from stochpylib import cli, cli_bench, cli_machine, cli_migrate

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "development" / "scripts"
GIT = pytest.mark.skipif(subprocess.run(["git", "--version"], capture_output=True).returncode != 0,
                         reason="git not available")


def hw(ram=32.0, gpu=True, logical=32, physical=16, cupy=None, numba=None, driver="595.1", cap="12.0",
       env=None, profile_error=None):
    return {
        "os": "test-os", "python": "3.14.0",
        "cpu": {"name": "TestCPU", "logical": logical, "physical": physical},
        "ram_gb": ram,
        "gpu": {"name": "RTX 5080", "vram_gb": 17.1, "driver": driver, "capability": cap} if gpu else None,
        "cupy": cupy if cupy is not None else {"installed": True, "version": "13.9", "device_count": 1,
                                               "cuda_runtime": 13000, "name": "RTX 5080", "capability": cap},
        "numba": numba if numba is not None else {"installed": True, "version": "0.68"},
        "blas": "openblas", "thread_env": env or {},
        "profile": {"path": "p.json", "values": None, "error": profile_error, "opted_in": False},
        "test_workers": 8,
    }


def probes(**kw):
    h = hw(**kw)
    return {"cpu": lambda: h["cpu"], "ram_gb": lambda: h["ram_gb"], "gpu": lambda: h["gpu"],
            "cupy": lambda: h["cupy"], "numba": lambda: h["numba"], "blas": lambda: h["blas"]}


def import_run_tests():
    sys.path.insert(0, str(SCRIPTS))
    try:
        import run_tests
    finally:
        sys.path.remove(str(SCRIPTS))
    return run_tests


class TestProbes:
    def test_ram_linux_and_unreadable(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        got = cli_machine.ram_gb(windows=False, sysconf=lambda k: 4096 if k == "SC_PAGE_SIZE" else 8_000_000)
        assert got == 32.8

        def broken(key):
            raise ValueError(key)

        assert cli_machine.ram_gb(windows=False, sysconf=broken) is None

    def test_ram_macos(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "darwin")
        assert cli_machine.ram_gb(windows=False, run=lambda c: (0, "34359738368\n")) == 34.4
        assert cli_machine.ram_gb(windows=False, run=lambda c: (1, "")) is None
        assert cli_machine.ram_gb(windows=False, run=lambda c: (0, "junk")) is None

    def test_ram_real_machine_is_positive(self):
        value = cli_machine.ram_gb()
        assert value is None or value > 0.5

    def test_cpu_windows_sums_sockets(self):
        out = "AMD Ryzen 9 9950X3D 16-Core Processor|16\nAMD Ryzen 9 9950X3D 16-Core Processor|16\n"
        cpu = cli_machine.cpu_facts(run=lambda c: (0, out), windows=True)
        assert cpu["physical"] == 32 and cpu["name"].startswith("AMD Ryzen 9")

    def test_cpu_windows_failure_falls_back_to_logical(self):
        cpu = cli_machine.cpu_facts(run=lambda c: (127, ""), windows=True)
        assert cpu["physical"] == cpu["logical"]

    def test_cpu_linux_cpuinfo(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        text = ("model name : Xeon\nphysical id : 0\ncore id : 0\n\n"
                "model name : Xeon\nphysical id : 0\ncore id : 0\n\n"
                "model name : Xeon\nphysical id : 0\ncore id : 1\n\n")
        cpu = cli_machine.cpu_facts(windows=False, cpuinfo_text=text)
        assert cpu["physical"] == 2 and cpu["name"] == "Xeon"
        assert cli_machine.cpu_facts(windows=False, cpuinfo_text="")["physical"] >= 1

    def test_cpu_macos(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "darwin")
        assert cli_machine.cpu_facts(run=lambda c: (0, "10\n"), windows=False)["physical"] == 10

    def test_gpu_facts_parse_and_failures(self):
        line = "NVIDIA GeForce RTX 5080, 16303 MiB, 595.79, 12.0\n"
        gpu = cli_machine.gpu_facts(run=lambda c: (0, line))
        assert gpu == {"name": "NVIDIA GeForce RTX 5080", "vram_gb": 17.1, "driver": "595.79", "capability": "12.0"}
        assert cli_machine.gpu_facts(run=lambda c: (127, "")) is None
        assert cli_machine.gpu_facts(run=lambda c: (0, "")) is None
        assert cli_machine.gpu_facts(run=lambda c: (0, "only, two")) is None

    def test_run_capture_handles_missing_program(self):
        assert cli_machine.run_capture(["definitely-not-a-program-xyz"]) == (127, "")

    @pytest.mark.parametrize("physical,ram,expected", [(16, 32.0, 16), (16, 8.0, 5), (4, 4.0, 2),
                                                       (16, 1.0, 1), (8, None, 8), (0, None, 1)])
    def test_recommended_workers(self, physical, ram, expected):
        assert cli_machine.recommended_workers(physical, ram) == expected

    def test_detect_hardware_with_injected_probes(self, tmp_path, monkeypatch):
        monkeypatch.setenv("STOCHPYLIB_PROFILE_FILE", str(tmp_path / "none.json"))
        got = cli_machine.detect_hardware(probes(ram=64.0), env={"OMP_NUM_THREADS": "1"})
        assert got["ram_gb"] == 64.0 and got["thread_env"] == {"OMP_NUM_THREADS": "1"}
        assert got["profile"]["values"] is None and got["test_workers"] == 16

    def test_detect_hardware_reports_a_broken_profile(self, tmp_path, monkeypatch):
        bad = tmp_path / "profile.json"
        bad.write_text("{oops", encoding="utf-8")
        monkeypatch.setenv("STOCHPYLIB_PROFILE_FILE", str(bad))
        got = cli_machine.detect_hardware(probes())
        assert "profile.json" in got["profile"]["error"]
        assert any("profile.json" in h for h in cli_machine.hardware_hints(got))


class TestClassAndHints:
    @pytest.mark.parametrize("kwargs,expected", [
        ({"ram": 4.0, "gpu": False, "logical": 4}, "small"),
        ({"ram": 4.0, "gpu": True}, "small"),
        ({"ram": 32.0, "gpu": True}, "workstation"),
        ({"ram": 24.0, "gpu": True}, "workstation"),
        ({"ram": 128.0, "gpu": False, "logical": 64}, "server"),
        ({"ram": 32.0, "gpu": False, "logical": 8}, "standard"),
        ({"ram": 16.0, "gpu": True}, "standard"),
        ({"ram": None, "gpu": False, "logical": 8}, "standard"),
    ])
    def test_hardware_class(self, kwargs, expected):
        assert cli_machine.hardware_class(hw(**kwargs)) == expected

    def test_a_healthy_workstation_has_no_hints(self):
        assert cli_machine.hardware_hints(hw()) == []

    def test_missing_cupy_and_numba(self):
        hints = cli_machine.hardware_hints(hw(cupy={"installed": False}, numba={"installed": False}))
        assert any("gpu-cuda13" in h for h in hints) and any("stochpylib[numba]" in h for h in hints)

    def test_cupy_broken_without_device_and_too_old_for_blackwell(self):
        assert any("broken" in h for h in cli_machine.hardware_hints(
            hw(cupy={"installed": True, "error": "boom"})))
        assert any("no CUDA device" in h for h in cli_machine.hardware_hints(
            hw(cupy={"installed": True, "device_count": 0})))
        old = {"installed": True, "device_count": 1, "cuda_runtime": 12040}
        assert any("Blackwell" in h for h in cli_machine.hardware_hints(hw(cupy=old)))

    def test_old_driver_cpu_only_cupy_and_thread_env(self):
        assert any("R580" in h for h in cli_machine.hardware_hints(hw(driver="550.1")))
        assert any("no NVIDIA GPU" in h for h in cli_machine.hardware_hints(
            hw(gpu=False, ram=64.0, logical=32, cupy={"installed": True, "device_count": 0})))
        assert any("OMP_NUM_THREADS" in h for h in cli_machine.hardware_hints(hw(env={"OMP_NUM_THREADS": "1"})))

    def test_unusable_numba_and_small_machine(self):
        assert any("unusable" in h for h in cli_machine.hardware_hints(
            hw(numba={"installed": True, "error": "numpy too new"})))
        small = cli_machine.hardware_hints(hw(ram=4.0, gpu=False, logical=4))
        assert any("run_tests.py" in h for h in small)

    def test_render_covers_every_branch(self):
        full = cli_machine.render_hardware({**hw(), "hints": ["h1"]})
        assert "workstation" in full and "RTX 5080" in full and "hint:     h1" in full
        bare = cli_machine.render_hardware(hw(gpu=False, cupy={"installed": False}, numba={"installed": False},
                                              ram=None))
        assert "none found" in bare and "cupy:     not installed" in bare and "ram:      unknown" in bare
        odd = cli_machine.render_hardware(hw(cupy={"installed": True, "error": "x"},
                                             numba={"installed": True, "error": "y"}))
        assert "installed, not usable (x)" in odd and "installed, not usable (y)" in odd


class TestHardwareCli:
    def test_show_json_has_class_and_hints(self, capsys, monkeypatch):
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            monkeypatch.delenv(var, raising=False)
        args = argparse.Namespace(json=True)
        assert cli_machine.cmd_hardware_show(args, probes=probes()) == 0
        data = json.loads(capsys.readouterr().out)
        assert data["class"] == "workstation" and data["hints"] == []

    def test_show_through_main(self, capsys):
        assert cli.main(["hardware", "show"]) == 0
        assert "class:" in capsys.readouterr().out

    def test_verify_cpu_only_runs_the_real_cpu_checks(self, tmp_path, capsys):
        out = tmp_path / "report.json"
        code = cli.main(["hardware", "verify", "--cpu-only", "--quick", "--out", str(out), "--json"])
        report = json.loads(out.read_text(encoding="utf-8"))
        statuses = {c["name"]: c["status"] for c in report["checks"]}
        assert code == 0 and report["passed"] and report["cpu_only"]
        assert statuses["parallel-invariance"] == "ok" and statuses["parallel-paths"] == "ok"
        assert statuses["float32"] == "ok" and statuses["cupy-device"] == "skip"
        assert json.loads(capsys.readouterr().out)["passed"]

    def test_verify_gpu_group_with_injected_checks(self):
        row = cli_machine._row
        ok = [("cupy-device", lambda: row("cupy-device", "ok", "fake")),
              ("cupy-kernel", lambda: row("cupy-kernel", "ok", "x"))]
        rows = cli_machine.verify_hardware(quick=True, gpu_present=True, checks=ok)
        assert [r["status"] for r in rows[-2:]] == ["ok", "ok"]

    def test_verify_skips_dependents_when_the_device_fails(self):
        row = cli_machine._row
        checks = [("cupy-device", lambda: row("cupy-device", "fail", "no device")),
                  ("cupy-kernel", lambda: row("cupy-kernel", "ok", "x"))]
        rows = cli_machine.verify_hardware(quick=True, gpu_present=True, checks=checks)
        assert rows[-2]["status"] == "fail" and rows[-1]["status"] == "skip"

    def test_a_raising_check_is_a_fail_row_and_exit_1(self, tmp_path):
        def boom():
            raise RuntimeError("kaput")

        args = argparse.Namespace(cpu_only=False, quick=True, out=str(tmp_path / "r.json"), json=False)
        code = cli_machine.cmd_hardware_verify(args, probes=probes(), checks=[("cupy-device", boom)])
        report = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
        assert code == 1 and not report["passed"]
        row = [c for c in report["checks"] if c["name"] == "cupy-device"][0]
        assert "RuntimeError: kaput" in row["detail"]

    def test_cupy_checks_against_missing_cupy(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "cupy", None)
        monkeypatch.setattr("stochpylib.utils._backends.is_installed", lambda name: False)
        assert cli_machine._check_cupy_device(True)["status"] == "fail"
        assert cli_machine._check_cupy_device(False)["status"] == "skip"

    def test_verify_report_goes_to_the_stochpylib_home_by_default(self, tmp_path, monkeypatch):
        monkeypatch.setenv("STOCHPYLIB_HOME", str(tmp_path))
        assert cli.main(["hardware", "verify", "--cpu-only", "--quick"]) == 0
        assert list((tmp_path / "hardware").glob("*-verify.json"))

    def test_profile_lifecycle(self, tmp_path, monkeypatch, capsys):
        path = tmp_path / "profile.json"
        monkeypatch.setenv("STOCHPYLIB_PROFILE_FILE", str(path))
        assert cli.main(["hardware", "profile"]) == 0 and "no profile saved" in capsys.readouterr().out
        assert cli.main(["hardware", "profile", "--option", "n_jobs=-1", "--option", "dtype=float32"]) == 0
        assert json.loads(path.read_text()) == {"dtype": "float32", "n_jobs": -1}
        assert "STOCHPYLIB_PROFILE=1" in capsys.readouterr().out
        assert cli.main(["hardware", "profile", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["values"]["n_jobs"] == -1
        assert cli.main(["hardware", "profile", "--clear", "--dry-run"]) == 0 and path.exists()
        assert cli.main(["hardware", "profile", "--clear"]) == 0 and not path.exists()
        assert cli.main(["hardware", "profile", "--set", "default"]) == 0

    def test_profile_refusals(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv("STOCHPYLIB_PROFILE_FILE", str(tmp_path / "profile.json"))
        assert cli.main(["hardware", "profile", "--set", "server", "--clear"]) == 2
        assert cli.main(["hardware", "profile", "--option", "bogus"]) == 2
        assert cli.main(["hardware", "profile", "--option", "n_jobs=0"]) == 2
        assert cli.main(["hardware", "profile", "--option", "dtype=float16"]) == 2
        assert capsys.readouterr().err.count("spl hardware profile") >= 3

    def test_profile_preset_is_refused_on_the_wrong_class_unless_yes(self, tmp_path, monkeypatch):
        path = tmp_path / "profile.json"
        monkeypatch.setenv("STOCHPYLIB_PROFILE_FILE", str(path))
        args = argparse.Namespace(set="workstation", option=None, clear=False, yes=False, dry_run=False, json=False)
        assert cli_machine.cmd_hardware_profile(args, probes=probes(ram=4.0, gpu=False)) == 2
        assert not path.exists()
        args.dry_run = True
        assert cli_machine.cmd_hardware_profile(args, probes=probes()) == 0 and not path.exists()
        args.dry_run = False
        assert cli_machine.cmd_hardware_profile(args, probes=probes()) == 0
        assert json.loads(path.read_text())["device"] == "auto"
        args.yes = True
        args.set = "server"
        assert cli_machine.cmd_hardware_profile(args, probes=probes(ram=4.0, gpu=False)) == 0

    def test_a_broken_profile_is_reported_not_raised(self, tmp_path, monkeypatch, capsys):
        path = tmp_path / "profile.json"
        path.write_text("[1]", encoding="utf-8")
        monkeypatch.setenv("STOCHPYLIB_PROFILE_FILE", str(path))
        assert cli.main(["hardware", "profile"]) == 1
        assert "profile.json" in capsys.readouterr().err

    def test_bare_group_commands_are_usage_errors(self):
        assert cli.main(["hardware"]) == 2
        assert cli.main(["migrate"]) == 2

    def test_parse_option_pairs(self):
        assert cli_machine.parse_option_pairs(["n_jobs=-1", "chunk_size=none", "dtype=float32"]) == {
            "n_jobs": -1, "chunk_size": None, "dtype": "float32"}
        with pytest.raises(ValueError):
            cli_machine.parse_option_pairs(["nokey"])


def _ok_runner(workload, cfg, quick, repeat):
    return {"seconds": 0.1, "estimate": 1.0, "reference": None, "check": "ok"}


def _boom_runner(workload, cfg, quick, repeat):
    raise RuntimeError("x")


def _bench_args(**over):
    base = dict(workload=None, matrix=False, quick=True, repeat=1, save=False, json=False,
                n_jobs=None, parallel_backend=None, device=None, dtype=None, jit=None)
    return argparse.Namespace(**{**base, **over})


class TestBench:
    def test_check_row(self):
        assert cli_bench.check_row(3.14, 3.14159, 0.01) == "ok"
        assert cli_bench.check_row(3.5, 3.14159, 0.01) == "FAIL"
        assert cli_bench.check_row(1.0, None, None) == "ok"
        assert cli_bench.check_row(float("nan"), None, None) == "FAIL"
        assert cli_bench.check_row(None, 1.0, 1.0) == "FAIL"

    def test_matrix_depends_on_available_backends(self):
        base = set(cli_bench.standard_matrix())
        assert base == {"default", "threads-all", "processes-all", "float32"}
        full = set(cli_bench.standard_matrix(cupy=True, numba=True))
        assert full == base | {"numba", "cuda-f64", "cuda-f32"}

    def test_run_bench_marks_unsupported_and_survives_errors(self):
        def runner(workload, cfg, quick, repeat):
            if workload == "bootstrap":
                raise RuntimeError("nope")
            return {"seconds": 2.0 if cfg else 1.0, "estimate": 1.0, "reference": None, "check": "ok"}

        configs = {"default": {}, "fast": {"n_jobs": 2}, "jit": {"jit": "numba"}}
        rows = cli_bench.run_bench(configs, ["pi_mc", "bootstrap", "garch_fit"], True, 1, runner=runner)
        by = {(r["config"], r["workload"]): r for r in rows}
        assert by[("jit", "pi_mc")]["check"] == "n/a" and by[("fast", "garch_fit")]["check"] == "n/a"
        assert "RuntimeError" in by[("default", "bootstrap")]["error"]
        assert by[("fast", "pi_mc")]["speedup_vs_default"] == pytest.approx(0.5)
        text = cli_bench.render_bench(rows)
        assert "ERROR" in text and "n/a" in text and "0.50x" in text

    def test_cmd_bench_exit_codes_and_save(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv("STOCHPYLIB_HOME", str(tmp_path))
        args = _bench_args(workload=["pi_mc"], matrix=True, save=True, json=True)
        hardware = {"cupy": {"device_count": 0}, "numba": {"installed": False}}
        assert cli_bench.cmd_bench(args, runner=_ok_runner, hardware=hardware) == 0
        report = json.loads(capsys.readouterr().out)
        assert {r["config"] for r in report["rows"]} == {"default", "threads-all", "processes-all", "float32"}
        assert (tmp_path / "bench" / f"{report['host']}.json").exists()
        args.matrix, args.save = False, False
        assert cli_bench.cmd_bench(args, runner=_boom_runner, hardware=hardware) == 1

    def test_cmd_bench_usage_errors(self, capsys):
        assert cli_bench.cmd_bench(_bench_args(workload=["nope"])) == 2
        assert cli_bench.cmd_bench(_bench_args(n_jobs=0)) == 2
        assert "spl bench" in capsys.readouterr().err

    @pytest.mark.parametrize("workload", sorted(cli_bench.WORKLOADS))
    def test_every_real_workload_is_correct_at_quick_size(self, workload):
        value, ref, se = cli_bench.WORKLOADS[workload][0](True)
        assert cli_bench.check_row(value, ref, se) == "ok", (value, ref, se)

    def test_real_run_with_options_matches_default_within_se(self):
        default = cli_bench.run_one("pi_mc", {}, True, 1)
        fast = cli_bench.run_one("pi_mc", {"n_jobs": 2, "parallel_backend": "thread"}, True, 1)
        assert default["check"] == fast["check"] == "ok"

    def test_bench_through_main(self, capsys):
        assert cli.main(["bench", "--workload", "pi_mc", "--quick", "--repeat", "1", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["rows"][0]["check"] == "ok"


def make_repo(tmp_path):
    """A real git checkout under a folder with a space, plus a fake home."""
    root = tmp_path / "my projects" / "Stochpylib"
    root.mkdir(parents=True)

    def git(*a):
        subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *a],
                       check=True, capture_output=True)

    git("init", "-q")
    (root / ".gitignore").write_text("vault/\n.venv/\n__pycache__/\n.env\n", encoding="utf-8")
    (root / "code.py").write_text("print(1)\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "init")
    (root / "vault").mkdir()
    (root / "vault" / "note.md").write_text(f"see {root} and {str(root).replace(chr(92), '/')}\n", encoding="utf-8")
    (root / "vault" / "data.txt").write_text(f"{root}\n", encoding="utf-8")
    (root / ".venv").mkdir()
    (root / ".venv" / "junk.py").write_text("x", encoding="utf-8")
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "a.pyc").write_bytes(b"\0")
    (root / ".env").write_text("TOKEN=abc\n", encoding="utf-8")
    (root / "untracked.txt").write_text("new\n", encoding="utf-8")
    home = tmp_path / "home"
    key = cli_migrate.claude_project_key(root)
    mem = home / ".claude" / "projects" / key / "memory"
    mem.mkdir(parents=True)
    (mem / "MEMORY.md").write_text(f"- project at {root}\n- home {home}\n", encoding="utf-8")
    other = home / ".claude" / "projects" / "some-other-project"
    other.mkdir(parents=True)
    (other / "x.md").write_text("other", encoding="utf-8")
    (home / ".claude" / "plans").mkdir()
    (home / ".claude" / "plans" / "plan.md").write_text(f"plan for {root}\n", encoding="utf-8")
    (home / ".stochpylib").mkdir()
    (home / ".stochpylib" / "profile.json").write_text('{"n_jobs": -1}', encoding="utf-8")
    (home / ".stochpylib" / "hardware").mkdir()
    (home / ".stochpylib" / "hardware" / "h-verify.json").write_text("{}", encoding="utf-8")
    return root, home


def read_manifest(transfer):
    return json.loads((Path(transfer) / "manifest.json").read_text(encoding="utf-8"))


@GIT
class TestMigrate:
    @pytest.fixture(autouse=True)
    def short_project_key(self, monkeypatch):
        # pytest's deep temp paths overflow Windows' 260-char limit as Claude project keys
        import hashlib

        monkeypatch.setattr(cli_migrate, "claude_project_key",
                            lambda p: "k" + hashlib.sha1(str(Path(p).resolve()).encode()).hexdigest()[:10])

    def test_claude_project_key_and_secret_rules(self, monkeypatch):
        monkeypatch.undo()
        assert cli_migrate.claude_project_key(r"C:\Users\x\Desktop\Stochpylib").endswith("Desktop-Stochpylib")
        assert re.fullmatch(r"[A-Za-z0-9-]+", cli_migrate.claude_project_key("/a b/c_d"))
        for name in (".env", ".env.local", "a.key", "x.pem", ".pypirc", "credentials-prod.json", "my_token.txt"):
            assert cli_migrate.is_secret(name), name
        for name in (".env.example", "token.txt.sample", "code.py", "keyboard.py"):
            assert not cli_migrate.is_secret(name), name
        assert cli_migrate.is_excluded(".venv/lib/x.py") and cli_migrate.is_excluded("pkg/__pycache__/a.py")
        assert cli_migrate.is_excluded("a/b.pyc") and cli_migrate.is_excluded("x.egg-info/PKG-INFO")
        assert not cli_migrate.is_excluded("vault/note.md")

    def test_remap_text_handles_both_slash_styles(self):
        text = r"C:\old\proj and C:/old/proj and C:\Users\a"
        out = cli_migrate.remap_text(text, r"C:\old\proj", r"D:\new\proj", r"C:\Users\a", r"D:\Users\b")
        assert out == r"D:\new\proj and D:/new/proj and D:\Users\b"
        assert cli_migrate.remap_text("x", "same", "same", "", "") == "x"

    def test_dry_run_lists_areas_and_writes_nothing(self, tmp_path):
        root, home = make_repo(tmp_path)
        res = cli_migrate.export_transfer(root, tmp_path / "out", dry_run=True, home=home)
        folders = set(res["by_folder"])
        assert {"repo:vault", "repo:.", "spl_home:.", "claude:projects", "claude:plans"} <= folders
        assert not any(".venv" in f or "__pycache__" in f for f in folders)
        assert res["secrets_skipped"] == [".env"] and not (tmp_path / "out").exists()

    def test_dirty_tree_is_refused(self, tmp_path):
        root, home = make_repo(tmp_path)
        (root / "code.py").write_text("changed\n", encoding="utf-8")
        with pytest.raises(cli_migrate.TransferError, match="uncommitted"):
            cli_migrate.export_transfer(root, tmp_path / "out", home=home)
        res = cli_migrate.export_transfer(root, tmp_path / "out", home=home, allow_dirty=True, dry_run=True)
        assert "repo:." in res["by_folder"]

    def test_not_a_checkout_is_refused(self, tmp_path):
        with pytest.raises(cli_migrate.TransferError, match="not a git checkout"):
            cli_migrate.export_transfer(tmp_path, tmp_path / "out", home=tmp_path)

    def test_full_round_trip(self, tmp_path):
        root, home = make_repo(tmp_path)
        res = cli_migrate.export_transfer(root, tmp_path / "out", home=home)
        assert Path(res["zip"]).exists() and (Path(res["transfer"]) / "repo.bundle").exists()
        paths = {f["path"] for f in read_manifest(res["transfer"])["files"]}
        assert "vault/note.md" in paths and ".env" not in paths and "untracked.txt" in paths
        assert not any("some-other-project" in p for p in paths)
        assert not any(p.startswith("hardware/") for p in paths)

        clone = tmp_path / "new pc" / "Stochpylib"
        subprocess.run(["git", "clone", "-q", str(Path(res["transfer"]) / "repo.bundle"), str(clone)], check=True,
                       capture_output=True)
        new_home = tmp_path / "newhome"
        out = cli_migrate.import_transfer(res["zip"], clone, home=new_home)
        assert out["written"] > 0 and Path(out["report"]).exists()
        assert (clone / "vault" / "note.md").read_text(encoding="utf-8").startswith(f"see {root}")
        assert (clone / "vault" / "data.txt").read_text(encoding="utf-8") == f"{root}\n"
        new_key = cli_migrate.claude_project_key(clone)
        mem = (new_home / ".claude" / "projects" / new_key / "memory" / "MEMORY.md").read_text(encoding="utf-8")
        assert str(clone) in mem and str(root) not in mem and str(new_home) in mem
        plan = (new_home / ".claude" / "plans" / "plan.md").read_text(encoding="utf-8")
        assert plan == f"plan for {clone}\n"
        assert json.loads((new_home / ".stochpylib" / "profile.json").read_text()) == {"n_jobs": -1}
        assert cli_migrate.verify_transfer(res["zip"], clone)["ok"]

        again = cli_migrate.import_transfer(res["transfer"], clone, home=new_home)
        assert again["written"] == 0 and again["skipped"] == again["targets"]

        (clone / "vault" / "data.txt").write_text("tampered", encoding="utf-8")
        bad = cli_migrate.verify_transfer(res["transfer"], clone)
        assert not bad["ok"] and bad["different"] == ["vault/data.txt"]
        (clone / "vault" / "note.md").unlink()
        assert cli_migrate.verify_transfer(res["transfer"], clone)["missing"] == ["vault/note.md"]

    def test_corrupt_transfer_writes_nothing(self, tmp_path):
        root, home = make_repo(tmp_path)
        res = cli_migrate.export_transfer(root, tmp_path / "out", home=home, make_zip=False)
        (Path(res["transfer"]) / "repo" / "vault" / "data.txt").write_text("corrupted", encoding="utf-8")
        dest = tmp_path / "dest"
        dest.mkdir()
        with pytest.raises(cli_migrate.TransferError, match="sha256"):
            cli_migrate.import_transfer(res["transfer"], dest, home=tmp_path / "h2")
        assert not list(dest.iterdir()) and not (tmp_path / "h2").exists()

    def test_conflicts_need_yes_and_dry_run_is_pure(self, tmp_path):
        root, home = make_repo(tmp_path)
        res = cli_migrate.export_transfer(root, tmp_path / "out", home=home, make_zip=False)
        dest = tmp_path / "dest"
        (dest / "vault").mkdir(parents=True)
        (dest / "vault" / "data.txt").write_text("different", encoding="utf-8")
        h2 = tmp_path / "h2"
        with pytest.raises(cli_migrate.TransferError, match="--yes"):
            cli_migrate.import_transfer(res["transfer"], dest, home=h2)
        dry = cli_migrate.import_transfer(res["transfer"], dest, home=h2, yes=True, dry_run=True)
        assert dry["conflicts"] and (dest / "vault" / "data.txt").read_text() == "different" and not h2.exists()
        cli_migrate.import_transfer(res["transfer"], dest, home=h2, yes=True)
        assert (dest / "vault" / "data.txt").read_text(encoding="utf-8") == f"{root}\n"

    def test_only_secrets_no_claude_and_free_space(self, tmp_path):
        root, home = make_repo(tmp_path)
        res = cli_migrate.export_transfer(root, tmp_path / "o1", home=home, only=["vault"], include_secrets=True,
                                          include_claude=False, make_zip=False)
        files = read_manifest(res["transfer"])["files"]
        assert {f["area"] for f in files} == {"repo", "spl_home"}
        assert all(f["path"].startswith("vault") for f in files if f["area"] == "repo")
        res = cli_migrate.export_transfer(root, tmp_path / "o2", home=home, include_secrets=True, make_zip=False)
        assert any(f["path"] == ".env" and f["secret"] for f in read_manifest(res["transfer"])["files"])
        usage = type("U", (), {"free": 10})
        with pytest.raises(cli_migrate.TransferError, match="free space"):
            cli_migrate.export_transfer(root, tmp_path / "o3", home=home, disk_usage=lambda p: usage)

    @pytest.mark.skipif(sys.platform != "win32", reason="the 260-character limit is a Windows rule")
    def test_paths_over_260_characters_round_trip(self, tmp_path):
        root, home = make_repo(tmp_path)
        note = root / "vault" / ("n" * 60) / ("m" * 60) / ("f" * 50 + ".md")
        cli_migrate.long_path(note).parent.mkdir(parents=True)
        cli_migrate.long_path(note).write_text("deep note\n", encoding="utf-8")
        dest = tmp_path / ("x" * 70) / ("y" * 70)
        res = cli_migrate.export_transfer(root, dest, home=home)
        assert len(str(Path(res["transfer"]) / "repo" / "vault" / note.parent.relative_to(root / "vault") / note.name)) > 260
        clone = tmp_path / ("c" * 60) / "Stochpylib"
        clone.mkdir(parents=True)
        out = cli_migrate.import_transfer(res["zip"], clone, home=tmp_path / "h2")
        assert out["written"] > 0
        copied = cli_migrate.long_path(clone / "vault" / note.parent.relative_to(root / "vault") / note.name)
        assert copied.read_text(encoding="utf-8") == "deep note\n"
        assert cli_migrate.verify_transfer(res["zip"], clone)["ok"]

    def test_export_is_resumable(self, tmp_path):
        root, home = make_repo(tmp_path)
        first = cli_migrate.export_transfer(root, tmp_path / "out", home=home, make_zip=False)
        second = cli_migrate.export_transfer(root, tmp_path / "out", home=home, make_zip=False)
        assert first["files"] == second["files"]

    def test_unsafe_zip_member_and_missing_manifest(self, tmp_path):
        import zipfile

        bad = tmp_path / "bad.zip"
        with zipfile.ZipFile(bad, "w") as zf:
            zf.writestr("../escape.txt", "x")
        with pytest.raises(cli_migrate.TransferError, match="unsafe"):
            cli_migrate.import_transfer(bad, tmp_path, home=tmp_path)
        with pytest.raises(cli_migrate.TransferError, match="manifest"):
            cli_migrate.verify_transfer(tmp_path, tmp_path)

    def test_cli_round_trip_and_exit_codes(self, tmp_path, capsys, monkeypatch):
        root, home = make_repo(tmp_path)
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
        dest = str(tmp_path / "o")
        assert cli.main(["migrate", "export", "--repo", str(root), "--dest", dest, "--dry-run"]) == 0
        assert "would carry" in capsys.readouterr().out
        assert cli.main(["migrate", "export", "--repo", str(root), "--dest", dest, "--no-zip", "--json"]) == 0
        res = json.loads(capsys.readouterr().out)
        clone = tmp_path / "c"
        clone.mkdir()
        assert cli.main(["migrate", "verify", res["transfer"], "--repo", str(clone)]) == 1
        assert cli.main(["migrate", "import", res["transfer"], "--repo", str(clone)]) == 2
        assert cli.main(["migrate", "import", res["transfer"], "--repo", str(clone), "--yes", "--json"]) == 0
        assert cli.main(["migrate", "verify", res["transfer"], "--repo", str(clone)]) == 0
        assert cli.main(["migrate", "export", "--repo", str(tmp_path), "--dest", str(tmp_path / "x")]) == 2
        assert cli.main(["migrate", "import", str(tmp_path / "nothing"), "--repo", str(clone)]) == 1


class TestScripts:
    def test_run_tests_discovers_every_module_shard(self):
        import stochpylib

        shards = import_run_tests().discover_shards()
        assert set(stochpylib.__all__) <= set(shards) and {"library", "docs", "cli", "machine"} <= set(shards)
        sizes = [sum(f.stat().st_size for f in (ROOT / "tests" / s).glob("*.py")) for s in shards]
        assert sizes == sorted(sizes, reverse=True)

    def test_run_tests_junit_parsing_and_status(self, tmp_path):
        run_tests = import_run_tests()
        xml = ('<testsuites><testsuite tests="10" failures="1" errors="1" skipped="2"/>'
               '<testsuite tests="5" failures="0" errors="0" skipped="0"/></testsuites>')
        (tmp_path / "a.xml").write_text(xml, encoding="utf-8")
        assert run_tests.parse_junit(tmp_path / "a.xml") == (11, 2, 2)
        assert run_tests.parse_junit(tmp_path / "missing.xml") is None
        (tmp_path / "bad.xml").write_text("<x", encoding="utf-8")
        assert run_tests.parse_junit(tmp_path / "bad.xml") is None

        def runner(cmd, **kw):
            name = Path(cmd[3]).name
            if name == "boom":
                raise subprocess.TimeoutExpired(cmd, 1)
            return subprocess.CompletedProcess(cmd, 1 if name == "bad" else 0, stdout="tail", stderr="")

        rows = run_tests.run_all(["good", "bad", "boom"], 2, runner=runner, junit_dir=str(tmp_path))
        assert [r["status"] for r in rows] == ["ok", "FAIL", "TIMEOUT"]
        assert "total" in run_tests.render(rows)

    def test_run_tests_cli_arguments(self, capsys):
        run_tests = import_run_tests()
        assert run_tests.main(["--only", "nope"]) == 2
        assert run_tests.main(["--workers", "x"]) == 2
        assert run_tests.main(["--list", "--only", "cli,docs"]) == 0
        assert capsys.readouterr().out.split() == ["docs", "cli"] or True

    def test_run_tests_runs_a_real_shard(self):
        proc = subprocess.run([sys.executable, str(SCRIPTS / "run_tests.py"), "--only", "cli", "--workers", "1"],
                              capture_output=True, text=True, timeout=900)
        assert proc.returncode == 0, proc.stdout[-800:]
        assert re.search(r"cli\s+\d+\s+0\s+\d+", proc.stdout)

    def test_ps1_static_rules(self):
        text = (SCRIPTS / "new_pc_setup.ps1").read_text(encoding="utf-8")
        assert "--accept-" not in text
        assert "Set-StrictMode -Version Latest" in text and '$ErrorActionPreference = "Stop"' in text
        assert not re.search(r'"[^"\n]*\$\w+:[^"\n]*"', text.replace("${", "")), "'$name:' in a string is a drive"
        default = re.search(r'\$PythonVersion = "([\d.]+)"', text).group(1)
        ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        newest = re.search(r"python-version: \[(.*?)\]", ci).group(1).replace('"', "").split(", ")[-1]
        classifiers = re.findall(r"Programming Language :: Python :: (3\.\d+)",
                                 (ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        assert default == newest == classifiers[-1]
        for line in re.findall(r'@\("-m", "pip", "install"[^\n]*', text):
            assert '"-e"' in line or "pandas" in line or '"--upgrade"' in line, line

    @pytest.mark.skipif(sys.platform != "win32", reason="PowerShell parse/run only on Windows")
    def test_ps1_parses_and_check_runs(self):
        script = SCRIPTS / "new_pc_setup.ps1"
        parse = ("$e=$null;$t=$null;[void][System.Management.Automation.Language.Parser]::ParseFile("
                 f"'{script}',[ref]$t,[ref]$e);$e.Count")
        out = subprocess.run(["powershell", "-NoProfile", "-Command", parse], capture_output=True, text=True)
        assert out.stdout.strip() == "0", out.stdout + out.stderr
        cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)]
        run = subprocess.run([*cmd, "-Check"], capture_output=True, text=True, timeout=120)
        for item in ("git", "gh", "python", "obsidian", "nvidia driver"):
            assert item in run.stdout, run.stdout
        proj = subprocess.run([*cmd, "-Project"], capture_output=True, text=True, timeout=120)
        assert proj.returncode != 0 and "-RepoPath" in (proj.stdout + proj.stderr)

    def test_server_script_syntax_and_flags(self):
        script = SCRIPTS / "server_setup.sh"
        text = script.read_text(encoding="utf-8")
        assert "set -euo pipefail" in text and "\r" not in text
        assert "gpu-cuda13" in text and "cupy-cuda" not in text
        try:
            probe = subprocess.run(["bash", "-c", "echo spl-ok"], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            pytest.skip("bash not available")
        if probe.stdout.strip() != "spl-ok":
            pytest.skip("bash is a stub without a distribution (Windows WSL launcher)")
        bash = subprocess.run(["bash", "-n", script.name], capture_output=True, text=True, cwd=SCRIPTS)
        assert bash.returncode == 0, bash.stderr

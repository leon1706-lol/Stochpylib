# infrastructure

Build, packaging, CI and release infrastructure for stochpylib. This project is
deliberately infrastructure-light — pure Python/NumPy/SciPy, no compilers, no
Docker, and a GPU only if you want one (optional CuPy) — so the entire operational surface is: a `pip`-installable
package, one console command (`spl`), and three GitHub Actions workflows.

- **Runtime deps**: NumPy + SciPy, nothing else. `scipy.stats`/`statsmodels`/
  `lifelines`/`pytest` are dev-only extras (`pip install -e ".[dev]"`), never
  runtime dependencies. `matplotlib` is an optional, lazily-imported `viz` backend
  (`stochpylib/viz/_mpl.py` only) for `Figure.to_matplotlib()`/raster-PDF output — `viz`
  itself and its default SVG rendering never need it installed. pandas/torch/jax/numba/
  cupy are likewise optional, lazily-imported `utils` interop confined to
  `stochpylib/utils/_backends.py` (extras: `[pandas]`/`[torch]`/`[jax]`/`[numba]`/`[gpu]`/`[gpu-cuda13]`,
  or `[all]` for the first four) — `import stochpylib` and `import stochpylib.utils` never
  need any of them installed.
- **Packaging**: `pyproject.toml` (setuptools backend). Version lives in
  `pyproject.toml` *and* `stochpylib/__init__.py` — both must be bumped
  together (semver policy in [`CONTRIBUTING.md`](../CONTRIBUTING.md)).

## Local setup

```bash
git clone https://github.com/leon1706-lol/Stochpylib.git
cd Stochpylib
pip install -e ".[dev]"     # runtime deps + pytest
pytest tests/ -v            # full suite must be green before you change anything
spl --version               # verify the editable install
spl --test                  # embedded self-check (302 checks), no pytest needed
```

The full suite is heavy (statistical convergence tests; tens of minutes on a
laptop — `timeseries` and `copulas` dominate). CI runs the same suite, so a
locally slow but green run is normal; a red run is not.

## The `spl` CLI

Registered by every install (PyPI wheel or `pip install -e .`) via
`[project.scripts]` in `pyproject.toml` → `stochpylib/cli.py`:

| Command | What it does |
|---|---|
| `spl` / `spl --help` | Full library inventory: modules with public-name counts, public functions, all distribution classes (generated dynamically from the package's `__all__`, never stale), the common interface, quick-start snippet |
| `spl --version` | Installed version (pip metadata, falling back to the in-code `__version__`) plus the latest version on PyPI — 4 s timeout, 24 h on-disk cache, offline-safe, `STOCHPYLIB_SKIP_UPDATE_CHECK=1` disables all PyPI traffic |
| `spl --version --list` | Lists every version ever published on PyPI in release order; installed marked `* installed`, newest marked `latest`. Always fetches fresh (never from the cache) |
| `spl --test` | The embedded self-check suite (`stochpylib/selftest.py`, 302 checks): package sanity, per-module spec conformance, one closed-form spot check per distribution family, MC convergence sanity, cross-module workflows, offline CLI-helper logic. Exits non-zero on any failure; works after any plain `pip install` |
| `spl update [--vers X] [--yes] [--dry-run] [--force]` | Switches the pip-installed package to any published version (default: latest). Validates the target against PyPI's release list, refuses editable/source installs without `--force`, prints the exact pip command, prompts unless `--yes`; `--dry-run` executes nothing |
| `spl info` | Environment report: install mode, python/platform, numpy/scipy versions, module inventory with public-name counts |
| `spl show <Name>` | Qualified path + signature + docstring of any public name; close-match suggestions and non-zero exit on a miss |
| `spl demo [module]` | Runs a live deterministic mini-example per implemented module (bare: lists demos) — `stochpylib/cli_demo.py` |
| `spl cite` | Plain-text + BibTeX citation, versioned with the installed release |
| `spl hardware show\|verify\|profile` | Detected CPU/RAM/GPU/CuPy/numba and the machine class; nine checks proving every performance path against the CPU result (JSON report in `~/.stochpylib/hardware/`); the opt-in performance profile (`stochpylib/cli_machine.py`) |
| `spl bench [--matrix] [--save]` | Times seven workloads per configuration and checks every answer (`stochpylib/cli_bench.py`) |
| `spl migrate export\|import\|verify` | Hashed transfer of what git does not carry — vault, ignored files, `~/.stochpylib`, Claude memory — to another machine (`stochpylib/cli_migrate.py`) |

Heavy imports are lazy: `spl --version`, `cite` and `migrate` load no subpackage, and `spl info`
detects backends with `find_spec` instead of importing them.

## GitHub Actions

Three workflows in `.github/workflows/`:

- **`ci.yml`** — every push/PR:
  - `test` — matrix Python 3.10–3.14 × ubuntu/windows (`fail-fast: false`); full
    `pytest tests/ -v`, then `spl --version`/`spl --test` install smoke-check.
  - `module-smoke` (`smoke (<module>)`, ubuntu, py3.12, one cell per module in
    `stochpylib.__all__`) — the module's oracle suite, its end-to-end API sweep, `spl demo <module>`.
  - `viz-matplotlib` (ubuntu + windows) — the only job that installs matplotlib; runs the
    real-backend checks (`tests/viz/backend_mpl.py`) plus `viz`'s suites again, proving
    matplotlib's presence changes nothing about the native-SVG numbers.
  - `utils-optional` (ubuntu + windows) — installs CPU torch/pandas/numba/jax; runs the
    real-backend checks (`tests/utils/backend_optional.py`) plus `utils`'s suites again
    (cupy/CUDA has no hosted-runner equivalent, so it stays untested here).
  - `cross-suite` (ubuntu) — `pytest tests/library tests/docs tests/cli tests/machine`, then `spl --test`.
  - `update-stats-badge` (ubuntu, push to `main` only, after every job above is green) —
    recomputes `development/stats.json` (`development/scripts/update_stats.py`) and commits
    it (`[skip ci]`) if it changed; README's `tests`/`public names` badges are shields.io
    `dynamic/json` badges reading that file live over raw.githubusercontent.com, so they
    self-update with no README edit.
  - `install-smoke` (ubuntu) — builds + installs the wheel, verifies every spec name of
    every module imports from it (stdlib `statistics` still resolves separately), `spl --test`.
- **`publish.yml`** — on a `v*` tag: full pytest, then build sdist + wheel, smoke-verify it
  (`spl --version`/`--test`/`demo <module>` for every module), publish to PyPI via Trusted
  Publisher (OIDC, no stored tokens).
- **`release.yml`** — on a `v*` tag: creates the matching GitHub Release with
  auto-generated changelog notes.

## Machines

`spl hardware show` classifies the machine: `small` (< 8 GB RAM), `workstation` (>= 24 GB RAM and an
NVIDIA GPU), `server` (no GPU, >= 16 logical cores, >= 32 GB) or `standard`. The development PC is
`small` (4 GB, no GPU): run the suite in 1-3-module batches. The target workstation is a Ryzen 9
9950X3D, 32 GB DDR5 and an RTX 5080 (Blackwell, sm_120; needs CUDA >= 12.8, i.e.
`stochpylib[gpu-cuda13]`, and a driver >= R580). On any machine other than `small`:
`python development/scripts/run_tests.py --workers auto` runs one pytest process per test folder.
The performance options and what each changes numerically are in
[`performance.md`](performance.md).

## Moving to a new machine

Old PC: commit and push, then `spl migrate export --dest D:\ --dry-run`, review, and
`spl migrate export --dest D:\` (secrets are listed, not copied, unless `--include-secrets`).
New PC (arrival checklist):

1. NVIDIA driver >= R580; `powershell -File development\scripts
ew_pc_setup.ps1 -Check`, then `-InstallTools`.
2. `new_pc_setup.ps1 -Project -RepoPath C:\dev\Stochpylib -FromBundle <transfer>epo.bundle -Gpu -Optional`
   (Linux servers: `development/scripts/server_setup.sh --gpu --numba`).
3. `spl migrate import <zip> --repo C:\dev\Stochpylib`, then `spl migrate verify <zip> --repo ...`;
   open the vault in Obsidian.
4. `spl hardware show` (class `workstation`, no hints), `spl hardware verify` (all nine ok),
   `spl bench --matrix --save`; optionally `spl hardware profile --set workstation`.
5. `python development/scripts/run_tests.py --workers auto`, then the monolithic `pytest tests/ -v` once, and
   `STOCHPYLIB_REQUIRE_BACKENDS=1 pytest tests/utils/backend_optional.py` with real CuPy and numba.
6. Close Probleme #205 with the verify report and record the bench speedups in `performance.md`.

## Release process

1. Bump the version in `pyproject.toml` **and** `stochpylib/__init__.py`
   (semver — deprecation policy in `CONTRIBUTING.md`).
2. Tag and push:
   ```bash
   git tag vX.Y.Z && git push origin vX.Y.Z
   ```
3. CI runs the full matrix, builds + smoke-verifies the wheel, publishes to
   PyPI, and opens the GitHub Release automatically.

One-time prerequisite: configure the Trusted Publisher on pypi.org → your
project → Publishing (pointing at this repo + `publish.yml`). No other manual
step exists — deliberately no release on every push to `main`, only on
explicit version tags.

## Wheel hygiene

Tests live outside the package (`tests/`) precisely so they never ship in the
wheel (`development/Probleme.md` [3]); `spl --test` exists so any end user can
verify an install without pytest or a source checkout. After any packaging
change, build and inspect:

```bash
python -m build
python -c "import zipfile,glob; print('\n'.join(zipfile.ZipFile(glob.glob('dist/*.whl')[0]).namelist()))"
```

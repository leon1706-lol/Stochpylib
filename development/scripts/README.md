# development/scripts/

- `update_stats.py` — recomputes `development/stats.json` (collected/passing test counts and
  spec-name progress) that the root README's live badges read. Run by the CI job
  `update-stats-badge` on pushes to `main`; run it locally after adding tests so
  `tests/docs` stays green.
- `gen_direction_numbers.py` — dev-time generator for `stochpylib/montecarlo/_direction_numbers.py`
  (compact Joe-Kuo polynomial + initial-value literals for up to 1111 Sobol dimensions). It reads
  `scipy/stats/_sobol_direction_numbers.npz` once; the library never imports scipy.stats at runtime.
- `run_tests.py` — dependency-free parallel test runner (no pytest-xdist): one `pytest` process per
  `tests/<folder>`, longest first, `--workers N|auto` (`auto` = one per physical core, at most one per
  1.5 GB RAM), `--only a,b`, `-m`, `--timeout`; prints a table and exits 1 on any failed shard.
- `new_pc_setup.ps1` — Windows setup: `-Check` (default), `-InstallTools` (winget), `-Project -RepoPath ...
  [-FromBundle repo.bundle] [-Gpu] [-Optional]` (clone, venv, editable install, `spl hardware show`).
  Idempotent; never installs GPU drivers.
- `server_setup.sh` — the Linux/server equivalent (`--gpu`, `--numba`): venv, editable install, `spl hardware verify --quick`.

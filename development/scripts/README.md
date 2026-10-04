# development/scripts/

- `update_stats.py` — recomputes `development/stats.json` (collected/passing test counts and
  spec-name progress) that the root README's live badges read. Run by the CI job
  `update-stats-badge` on pushes to `main`; run it locally after adding tests so
  `tests/docs` stays green.
- `gen_direction_numbers.py` — dev-time generator for `stochpylib/montecarlo/_direction_numbers.py`
  (compact Joe-Kuo polynomial + initial-value literals for up to 1111 Sobol dimensions). It reads
  `scipy/stats/_sobol_direction_numbers.npz` once; the library never imports scipy.stats at runtime.

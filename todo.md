# To-Do — Objectives Canvas

This is the owner's planning space, not a generated backlog. Whatever is written below is
the current objective(s) and any personal notes/context for it — read it before starting
work in this repo, and treat it as the live brief for what an AI agent should do next.
Expect this file to be rewritten or cleared out entirely as objectives change; it does not
accumulate history (that's what `development/CHANGELOG.md` and `development/Probleme.md`
are for — see `AGENTS.md`).

-----

## V0.20.5 — done

Every known limitation is closed, Probleme #20 is rewritten, and the AGENTS.md verification
tasks and CI-suite tests are in (see `development/CHANGELOG.md`, Phase 40). The tag
`v0.20.5` has not been created or pushed — that step waits for the owner.

## Open

- **Real hardware validation of `GPUBackend("cupy")`.** CI can only exercise it through an
  injected fake module (hosted runners have no GPU); it needs a CUDA machine.
- **Push the `v0.20.5` tag** so PyPI catches up (`git tag v0.20.5` then `git push origin v0.20.5`;
  `publish.yml` builds, smoke-tests and publishes through the Trusted Publisher).
- Anything else you want next — no decision made; ask, or pick one and say so.

-----

## Blocked by environment, not by choice

- Full monolithic `pytest tests/ -v` run: this dev sandbox's ~4GB RAM reliably OOM-kills
  it partway through; verify in per-module/per-chunk batches (1-3 modules per invocation)
  instead. Not expected to be an issue in real CI (GitHub Actions runners have far more
  headroom). The dev sandbox also runs Python subprocess startup and heavy test runs at
  highly variable, often very slow wall-clock speed (minutes of wall time for near-zero CPU
  time on some invocations; single test-file runs have taken 10-40 minutes of wall clock)
  — an I/O/scheduling artifact of this box, not a code performance issue; budget generous
  timeouts and prefer background runs (`run_in_background`) for anything beyond a single
  module. `pytest --collect-only -q tests/` (no execution, just AST collection) completes
  fast even though a full run doesn't — use it to get an exact test count.
- **Don't poll for background results.** A `run_in_background` command delivers its own
  completion notification automatically the moment it finishes — repeatedly calling
  `ReadNotifications`/checking process CPU in a tight loop while waiting burns tokens for
  no new information (see AGENTS.md §5 step 4). Just continue the turn, or arm one
  `Monitor` on the run if you need an earlier signal than full completion.

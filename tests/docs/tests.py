"""Documentation-consistency suite: every number the docs claim must match reality.

The root README, package README, development index and Implementation-Checklist
carry live facts (test counts, spec-name counts, versions, module tables). These
tests fail the suite the moment a doc drifts from the actual package — the same
contract Aether-Quant enforces with auto-generated markers, enforced here by
assertions instead of a rewriting tool.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
README = REPO / "README.md"
PKG_README = REPO / "stochpylib" / "README.md"
DEV_README = REPO / "development" / "README.md"
CHECKLIST = REPO / "development" / "Implementation-Checklist.md"
SPEC_JSON = REPO / "tests" / "library" / "_spec_names.json"
STATS_JSON = REPO / "development" / "stats.json"
STATS_RAW_URL = (
    "raw.githubusercontent.com%2Fleon1706-lol%2FStochpylib%2Fmain%2Fdevelopment%2Fstats.json"
)

# The two permanently skipped tests are the VonMises and Kumaraswamy scipy cross-checks (no direct
# scipy mapping), covered by dedicated checks. A change here fails the suite first.
KNOWN_CONDITIONAL_SKIPS = 2

IMPLEMENTED = (
    "probability", "distributions", "montecarlo", "timeseries",
    "gaussian_processes", "copulas", "survival", "queueing",
    "information_theory", "levy_processes", "financial_stochastics",
    "statistics", "random_matrix", "advanced_mcmc", "numerical_methods",
    "bayesian", "robust_statistics", "nonparametric", "optimization",
    "experimental_design", "spatial_statistics", "viz", "utils",
)


def _read(path):
    return path.read_text(encoding="utf-8")


def _pytest_collect_count():
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "tests/",
         "-p", "no:cacheprovider"],
        cwd=REPO, capture_output=True, text=True, timeout=600,
    )
    match = re.search(r"(\d+) tests collected", out.stdout)
    assert match, f"could not parse collection count:\n{out.stdout[-2000:]}"
    return int(match.group(1))


def test_readme_test_and_names_badges_are_live_dynamic_json_badges():
    """README's tests/public-names badges no longer bake the numbers into the badge URL --
    they're shields.io dynamic/json badges reading development/stats.json live from
    raw.githubusercontent.com, so a fresh number never requires a README edit at all. This
    only checks the badges point at the right file/field; test_stats_json_matches_live_reality
    checks the numbers themselves."""
    readme = _read(README)
    assert STATS_RAW_URL in readme, "README badge doesn't reference development/stats.json"
    assert "query=%24.tests_badge" in readme, "README lacks the tests_badge dynamic query"
    assert "query=%24.spec_names_badge" in readme, (
        "README lacks the spec_names_badge dynamic query"
    )


def test_stats_json_matches_live_reality():
    collected = _pytest_collect_count()
    expected_passing = collected - KNOWN_CONDITIONAL_SKIPS
    spec = json.loads(SPEC_JSON.read_text(encoding="utf-8"))
    spec_total = sum(len(v) + (13 if k == "distributions" else 0) for k, v in spec.items())
    text = _read(CHECKLIST)
    sections = re.findall(r"^## \[[a-z_]+\][^\n]*\((\d+)/(\d+)\)", text, re.MULTILINE)
    spec_done = sum(int(done) for done, _ in sections)

    stats = json.loads(_read(STATS_JSON))
    assert stats["tests_collected"] == collected, "development/stats.json is stale (collected)"
    assert stats["tests_passed"] == expected_passing, "development/stats.json is stale (passed)"
    assert stats["tests_skipped"] == KNOWN_CONDITIONAL_SKIPS
    assert stats["tests_badge"] == f"{expected_passing} of {collected} passing"
    assert stats["spec_names_total"] == spec_total == 794
    assert stats["spec_names_done"] == spec_done
    assert stats["spec_names_badge"] == f"{spec_done} of {spec_total}"


def test_readme_test_suite_section_states_pass_and_skip():
    collected = _pytest_collect_count()
    expected_passing = collected - KNOWN_CONDITIONAL_SKIPS
    readme = _read(README)
    match = re.search(r"\*\*(\d+) passed / (\d+) skipped\*\*", readme)
    assert match, "README 'N passed / M skipped' statement not found"
    assert int(match.group(1)) == expected_passing
    assert int(match.group(2)) == KNOWN_CONDITIONAL_SKIPS


def test_spl_test_check_count_matches_readme():
    out = subprocess.run(
        [sys.executable, "-m", "stochpylib.cli", "--test"],
        cwd=REPO, capture_output=True, text=True, timeout=600,
    )
    assert out.returncode == 0, f"spl --test failed:\n{out.stdout[-2000:]}"
    match = re.search(r"(\d+) checks", out.stdout)
    assert match, f"could not parse selftest check count:\n{out.stdout[-500:]}"
    checks = int(match.group(1))
    for doc in (README, PKG_README, DEV_README.parent / "infrastructure.md",
                REPO / "tests" / "README.md"):
        assert re.search(rf"{checks}[ -]checks?", _read(doc)), (
            f"{doc.name} does not state the live selftest count ({checks} checks)"
        )


def test_version_strings_agree_everywhere():
    import stochpylib
    pyproject = _read(REPO / "pyproject.toml")
    match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    assert match, "pyproject.toml version not found"
    assert match.group(1) == stochpylib.__version__, (
        f"pyproject {match.group(1)} != __init__ {stochpylib.__version__}"
    )
    readme = _read(README)
    version_block = re.search(r"```[a-z]*\n\$ spl --version\n(\S+)\n", readme)
    assert version_block, "README spl --version example block not found"
    assert version_block.group(1) == stochpylib.__version__, (
        f"README version example {version_block.group(1)} != {stochpylib.__version__}"
    )


def test_readme_status_table_covers_every_subpackage_with_true_counts():
    spec = json.loads(SPEC_JSON.read_text(encoding="utf-8"))
    pkg_dir = REPO / "stochpylib"
    subpackages = sorted(
        p.name for p in pkg_dir.iterdir()
        if p.is_dir() and (p / "__init__.py").exists() and p.name != "__pycache__"
    )
    assert subpackages == sorted(IMPLEMENTED), "IMPLEMENTED tuple out of sync"
    readme = _read(README)
    for name in subpackages:
        assert (pkg_dir / name / "README.md").exists(), f"{name}/ lacks README.md"
        row = re.search(rf"\| `stochpylib\.{name}` \| (\d+) \|", readme)
        assert row, f"README Current Status table lacks a row for {name}"
        claimed = int(row.group(1))
        if name == "distributions":
            expected = len(spec[name]) + 13
        else:
            expected = len(spec[name])
        assert claimed == expected, (
            f"{name}: README claims {claimed} public names, spec has {expected}"
        )


def test_package_readme_table_covers_every_subpackage():
    pkg_dir = REPO / "stochpylib"
    subpackages = sorted(
        p.name for p in pkg_dir.iterdir()
        if p.is_dir() and (p / "__init__.py").exists() and p.name != "__pycache__"
    )
    readme = _read(PKG_README)
    for name in subpackages:
        assert re.search(rf"\| `{name}/` \|", readme), (
            f"stochpylib/README.md table lacks {name}/"
        )


def test_development_readme_lists_every_dev_doc():
    dev_dir = REPO / "development"
    docs = sorted(p.name for p in dev_dir.glob("*.md") if p.name != "README.md")
    readme = _read(DEV_README)
    for name in docs:
        assert f"[`{name}`]({name})" in readme, f"development/README.md lacks {name}"


def test_readme_relative_links_resolve():
    readme = _read(README)
    for target in re.findall(r"\]\(([^)#]+?\.md)\)", readme):
        assert not target.startswith("http"), f"unexpected absolute link: {target}"
        assert (REPO / target).exists(), f"README links to missing file: {target}"


def test_readme_toc_anchors_resolve():
    readme = _read(README)
    headings = re.findall(r"^#{2,3} (.+)$", readme, re.MULTILINE)

    def slug(text):
        text = text.lower().strip()
        text = re.sub(r"[^\w\s-]", "", text)
        return re.sub(r"\s+", "-", text)

    anchors = {slug(h) for h in headings}
    for anchor in re.findall(r"\]\(#([^)]+)\)", readme):
        assert anchor in anchors, f"README TOC anchor '#{anchor}' has no heading"


def test_no_stale_claims_in_readme():
    readme = _read(README)
    for stale in (r"\b288\b", r"\b287\b", r"\b496\b", r"\b329\b", r"\b257\b",
                  r"\b229\b", r"\b133 checks\b", r"\b130 checks\b",
                  r"spl --version\n0\.1\.0\b", r"\b136 checks\b",
                  r"\b136-check\b", r"seven modules", r"eight modules",
                  r"\bnine modules\b", r"\b317\b", r"\b572 passing\b",
                  r"\b572 passed\b", r"\b139 checks\b", r"\b350\b",
                  r"\bten modules\b", r"\b145 checks\b", r"\b145-check\b",
                  r"\b612 passed\b", r"\b612 passing\b", r"\b400\b",
                  r"\beleven modules\b", r"\b152 checks\b", r"\b152-check\b",
                  r"\b727 passed\b", r"\b727 passing\b", r"\b448\b",
                  r"\b848 passed\b", r"\b848 passing\b", r"\b160 checks\b",
                  r"\b160-check\b", r"\btwelve modules\b", r"\b471\b",
                  r"\b1447 passed\b", r"\b1447 passing\b", r"\b168 checks\b",
                  r"\b168-check\b", r"\bthirteen modules\b", r"\b506\b",
                  r"\b1538 passed\b", r"\b1538 passing\b", r"\b177 checks\b",
                  r"\b177-check\b", r"\bfourteen modules\b", r"\b544\b",
                  r"\b1671 passed\b", r"\b1671 passing\b", r"\b187 checks\b",
                  r"\b187-check\b", r"\bfifteen modules\b", r"\b569\b",
                  r"\b1756 passed\b", r"\b1756 passing\b", r"\b199 checks\b",
                  r"\b199-check\b", r"\bsixteen modules\b", r"\b597\b",
                  r"\b1911 passed\b", r"\b1911 passing\b", r"\b212 checks\b",
                  r"\b212-check\b", r"\bseventeen modules\b",
                  r"\b628\b", r"\b2016 passed\b", r"\b2016 passing\b", r"\b222 checks\b",
                  r"\b222-check\b", r"\beighteen modules\b",
                  r"\b660\b", r"\b2201 passed\b", r"\b2201 passing\b", r"\b235 checks\b",
                  r"\b235-check\b", r"\bnineteen modules\b",
                  r"\b689\b", r"\b2371 passed\b", r"\b2371 passing\b", r"\b250 checks\b",
                  r"\b250-check\b", r"\btwenty modules\b",
                  r"\b721\b", r"\b2520 passed\b", r"\b2520 passing\b", r"\b264 checks\b",
                  r"\b264-check\b", r"\btwenty-one modules\b",
                  r"\b756\b", r"\b2707 passed\b", r"\b2707 passing\b", r"\b275 checks\b",
                  r"\b275-check\b", r"\btwenty-two modules\b"):
        assert not re.search(stale, readme), f"stale claim survived: {stale}"


def test_implementation_checklist_progress_line_matches_reality():
    spec = json.loads(SPEC_JSON.read_text(encoding="utf-8"))
    text = _read(CHECKLIST)
    sections = re.findall(
        r"^## \[([a-z_]+)\][^\n]*\((\d+)/(\d+)\)(.*?)(?=^## |\Z)",
        text, re.MULTILINE | re.DOTALL,
    )
    assert sections, "could not parse checklist sections"
    total_done, total_spec = 0, 0
    for name, done, planned, body in sections:
        done, planned = int(done), int(planned)
        total_done += done
        total_spec += planned
        if name in IMPLEMENTED:
            assert done == planned, f"{name} marked implemented but section says {done}/{planned}"
            assert "- [ ]" not in body, f"{name} complete but has unchecked boxes"
    assert total_spec == 794, f"checklist totals {total_spec}, expected 794"
    progress = re.search(r"\*\*Progress: (\d+) / 794 public names implemented\.\*\*", text)
    assert progress, "progress line missing from checklist"
    assert int(progress.group(1)) == total_done, (
        f"progress line says {progress.group(1)}, sections sum to {total_done}"
    )
    expected_total = sum(
        len(spec[n]) + (13 if n == "distributions" else 0) for n in IMPLEMENTED
    )
    assert total_done == expected_total == 794, (
        f"checklist progress {total_done} != true spec total {expected_total}"
    )


def test_probleme_entries_numbered_continuously():
    text = _read(REPO / "development" / "Probleme.md")
    numbers = [int(n) for n in re.findall(r"^### (\d+)\.", text, re.MULTILINE)]
    assert numbers, "no Probleme entries found"
    assert numbers == list(range(1, len(numbers) + 1)), (
        f"Probleme numbering has gaps or duplicates: {numbers}"
    )


def test_logo_present_and_referenced():
    assert (REPO / "development" / "logo.png").exists(), "development/logo.png missing"
    assert "development/logo.png" in _read(README), "README banner does not use the logo"


def test_spl_help_invents_every_module():
    out = subprocess.run(
        [sys.executable, "-m", "stochpylib.cli", "--help"],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 0
    for name in IMPLEMENTED:
        assert name in out.stdout, f"spl --help inventory lacks module {name}"


def test_every_module_has_unit_suite_and_e2e_sweep():
    import stochpylib
    for name in stochpylib.__all__:
        folder = REPO / "tests" / name
        for fname in ("__init__.py", "tests.py", "e2e.py"):
            assert (folder / fname).exists(), f"tests/{name}/{fname} missing"


def test_ci_runs_one_smoke_job_per_module():
    """ci.yml's module-smoke matrix must list exactly the implemented modules, so every
    module gets its own visible check, and must not fail-fast."""
    import stochpylib
    ci = _read(REPO / ".github" / "workflows" / "ci.yml")
    flow = re.search(r"^\s*module:\s*\[([^\]]+)\]", ci, re.MULTILINE)
    if flow:
        listed = [m.strip() for m in flow.group(1).replace("\n", ",").split(",") if m.strip()]
    else:
        block = re.search(r"^(\s*)module:\s*\n((?:\1\s+-\s+\S+\s*\n)+)", ci, re.MULTILINE)
        assert block, "ci.yml lacks a `module:` smoke matrix"
        listed = re.findall(r"-\s+(\S+)", block.group(2))
    assert sorted(listed) == sorted(stochpylib.__all__), (sorted(listed), sorted(stochpylib.__all__))
    assert re.search(r"fail-fast:\s*false", ci), "smoke matrix must not fail-fast"


def test_probleme_badge_matches_entry_count():
    text = _read(REPO / "development" / "Probleme.md")
    entries = len(re.findall(r"^### \d+\.", text, re.MULTILINE))
    badge = re.search(r"problems-(\d+)%20entries", text)
    assert badge, "Probleme.md problem-count badge not found"
    assert int(badge.group(1)) == entries, f"badge says {badge.group(1)}, file has {entries} entries"
    assert re.search(rf'alt="{entries} problem entries"', text)


def test_changelog_has_a_phase_for_the_current_version():
    import stochpylib

    text = _read(REPO / "development" / "CHANGELOG.md")
    assert re.search(rf"^## Phase \d+ .*V?{re.escape(stochpylib.__version__)}", text, re.MULTILINE | re.IGNORECASE), (
        f"CHANGELOG has no phase heading for version {stochpylib.__version__}")


def test_every_package_and_development_folder_has_a_readme():
    for base in (REPO / "stochpylib", REPO / "development"):
        for d in [base] + [p for p in base.rglob("*") if p.is_dir()]:
            if d.name == "__pycache__" or any(part.startswith(".") for part in d.parts):
                continue
            if not any(f.suffix == ".py" or f.suffix == ".md" for f in d.iterdir() if f.is_file()):
                continue
            assert (d / "README.md").exists(), f"{d.relative_to(REPO)} has no README.md"


def test_known_limitations_sections_contain_no_deferral_language():
    deferral = re.compile(r"(?i)not (yet )?implemented|out of scope|deferred|deliberately|TODO|no \w+ yet|"
                          r"is not constructed")
    docs = [README] + sorted((REPO / "stochpylib").glob("*/README.md"))
    for doc in docs:
        text = _read(doc)
        m = re.search(r"^## Known [Ll]imitations\s*\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
        if not m:
            continue
        assert not deferral.search(m.group(1)), f"{doc.relative_to(REPO)}: deferral language in Known limitations"


def test_ci_jobs_all_gate_the_stats_badge():
    ci = _read(REPO / ".github" / "workflows" / "ci.yml")
    jobs = re.findall(r"^  ([a-z][a-z0-9-]*):\s*$", ci.split("\njobs:\n", 1)[1], re.MULTILINE)
    needs = re.search(r"update-stats-badge:.*?needs:\s*\[([^\]]*)\]", ci, re.DOTALL)
    assert needs, "update-stats-badge has no needs: list"
    gated = {n.strip() for n in needs.group(1).split(",")}
    assert set(jobs) - {"update-stats-badge"} <= gated, sorted(set(jobs) - {"update-stats-badge"} - gated)


def test_ci_python_matrix_matches_pyproject_classifiers():
    ci = _read(REPO / ".github" / "workflows" / "ci.yml")
    matrix = re.search(r'matrix:\s*python-version: \[([^\]]*)\]', ci, re.DOTALL)
    assert matrix
    versions = {v.strip().strip('"') for v in matrix.group(1).split(",")}
    pyproject = _read(REPO / "pyproject.toml")
    classifiers = set(re.findall(r"Programming Language :: Python :: (3\.\d+)", pyproject))
    assert versions == classifiers, (versions, classifiers)
    assert re.search(r'requires-python = ">=' + min(versions, key=lambda v: int(v.split(".")[1])), pyproject)


def test_no_stale_test_or_check_counts_survive_in_the_docs():
    for doc in (README, PKG_README, REPO / "tests" / "README.md", REPO / "development" / "infrastructure.md"):
        text = _read(doc)
        for stale in (r"\b2937 passed\b", r"\b2939\b", r"\b291 checks\b", r"\b291-check\b"):
            assert not re.search(stale, text), f"{doc.name}: stale claim {stale}"

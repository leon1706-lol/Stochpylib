"""``spl migrate`` -- move development to another machine.

Git carries the committed code (clone it, or use the bundle). Everything git does not carry
travels in one hashed transfer: the private vault and other ignored/untracked files, the
per-user state in ``~/.stochpylib``, and this project's Claude memory/plans.

    spl migrate export --dest D:/            # old machine: writes D:/spl-transfer(+ .zip)
    spl migrate import D:/spl-transfer-....zip --repo C:/dev/Stochpylib   # new machine
    spl migrate verify D:/spl-transfer-....zip --repo C:/dev/Stochpylib

The virtualenv, caches and build output are never copied (rebuild them); secrets are listed
and skipped unless ``--include-secrets``. Import hashes everything before it writes anything
and is idempotent.
"""

import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from stochpylib.cli_machine import EXIT_FAIL, EXIT_OK, EXIT_USAGE, emit, fail

TRANSFER_DIR = "spl-transfer"
CHUNK = 1 << 20
FREE_SPACE_MARGIN = 1.05
EXCLUDED_DIRS = {".venv", "venv", "env", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
                 ".hypothesis", "build", "dist", ".eggs", "node_modules", ".cache", ".tox"}
EXCLUDED_SUFFIXES = (".pyc", ".pyd", ".so")
SECRET_PATTERNS = (".env", ".env.*", "*.key", "*.pem", ".pypirc", "credentials*.json", "*token*",
                   "*secret*")
SECRET_SAFE_SUFFIXES = (".example", ".sample", ".template")
SPL_HOME_SKIP = ("hardware", "bench", "migrate")


class TransferError(Exception):
    """A refused or failed transfer step (one human-readable line)."""


def claude_project_key(path):
    """How Claude Code names a project folder under ``~/.claude/projects``."""
    return re.sub(r"[^A-Za-z0-9-]", "-", str(Path(path).resolve()))


def is_secret(rel):
    name = Path(rel).name.lower()
    if name.endswith(SECRET_SAFE_SUFFIXES):
        return False
    return any(fnmatch.fnmatch(name, pat) for pat in SECRET_PATTERNS)


def is_excluded(rel):
    parts = Path(rel).parts
    if any(p in EXCLUDED_DIRS or p.endswith(".egg-info") for p in parts):
        return True
    return str(rel).endswith(EXCLUDED_SUFFIXES)


def remap_text(text, old_root, new_root, old_home, new_home):
    """Rewrite absolute paths of the old machine in ``text`` (as written, ``/`` and ``\\``)."""
    for old, new in ((old_root, new_root), (old_home, new_home)):
        old, new = str(old), str(new)
        if not old or old == new:
            continue
        for a, b in ((old, new), (old.replace("\\", "/"), new.replace("\\", "/")),
                     (old.replace("/", "\\"), new.replace("/", "\\"))):
            text = text.replace(a, b)
    return text


EXTENDED_PREFIX = chr(92) * 2 + "?" + chr(92)
EXTENDED_UNC = EXTENDED_PREFIX + "UNC" + chr(92)


def long_path(path):
    """``path`` in extended-length form on Windows, where paths over 260 characters
    (the vault's generated note names) fail otherwise; unchanged elsewhere."""
    if sys.platform != "win32":
        return Path(path)
    text = os.path.abspath(str(path))
    if text.startswith(EXTENDED_PREFIX):
        return Path(text)
    if text.startswith(chr(92) * 2):
        return Path(EXTENDED_UNC + text[2:])
    return Path(EXTENDED_PREFIX + text)


def sha256_copy(src, dst):
    """Copy ``src`` to ``dst`` and return its sha256 in one pass (metadata kept)."""
    src, dst = long_path(src), long_path(dst)
    h = hashlib.sha256()
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        while True:
            block = fin.read(CHUNK)
            if not block:
                break
            h.update(block)
            fout.write(block)
    shutil.copystat(src, dst)
    return h.hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(long_path(path), "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _git(root, args, run=None):
    if run is not None:
        code, out = run(["git", *args], root)
    else:
        try:
            proc = subprocess.run(["git", "-c", "core.longpaths=true", *args], cwd=root, capture_output=True)
        except OSError as exc:
            raise TransferError(f"git is not available ({exc})") from exc
        code, out = proc.returncode, proc.stdout
    if code != 0:
        raise TransferError(f"git {' '.join(args)} failed (exit {code})")
    return out


def _nul_list(raw):
    text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
    return [p for p in text.split("\0") if p]


def plan_export(root, home, *, include_secrets=False, only=None, allow_dirty=False,
                include_claude=True, run=None):
    """What would travel: ``{entries, secrets, warnings}`` (entries carry area/rel/src/size)."""
    root = Path(root)
    if not allow_dirty and _git(root, ["status", "--porcelain", "--untracked-files=no"], run).strip():
        raise TransferError("tracked files have uncommitted changes: commit them, or pass --allow-dirty")
    rels = set(_nul_list(_git(root, ["ls-files", "-z", "--others", "--ignored", "--exclude-standard"], run)))
    rels |= set(_nul_list(_git(root, ["ls-files", "-z", "--others", "--exclude-standard"], run)))
    if allow_dirty:
        rels |= set(_nul_list(_git(root, ["diff", "--name-only", "-z", "HEAD"], run)))
    only = [o.strip("/\\").replace("\\", "/") for o in (only or [])]
    entries, secrets, warnings = [], [], []
    for rel in sorted(rels):
        if is_excluded(rel) or (only and not any(rel == o or rel.startswith(o + "/") for o in only)):
            continue
        src = long_path(root / rel)
        if not src.is_file():
            continue
        if is_secret(rel) and not include_secrets:
            secrets.append(rel)
            continue
        entries.append({"area": "repo", "rel": rel, "src": src, "size": src.stat().st_size,
                        "secret": is_secret(rel)})
    spl_home = long_path(Path(home) / ".stochpylib")
    if spl_home.is_dir():
        for src in sorted(p for p in spl_home.rglob("*") if p.is_file()):
            rel = src.relative_to(spl_home).as_posix()
            if rel.split("/")[0] in SPL_HOME_SKIP:
                continue
            entries.append({"area": "spl_home", "rel": rel, "src": src, "size": src.stat().st_size,
                            "secret": False})
    if include_claude:
        claude = long_path(Path(home) / ".claude")
        for sub in (Path("projects") / claude_project_key(root), Path("plans")):
            base = claude / sub
            if base.is_dir():
                for src in sorted(p for p in base.rglob("*") if p.is_file()):
                    entries.append({"area": "claude", "rel": src.relative_to(claude).as_posix(),
                                    "src": src, "size": src.stat().st_size, "secret": False})
    try:
        worktrees = _git(root, ["worktree", "list", "--porcelain"], run)
        if (worktrees.decode() if isinstance(worktrees, bytes) else worktrees).count("worktree ") > 1:
            warnings.append("extra git worktrees exist: only the main checkout's files are carried")
    except TransferError:
        pass
    return {"entries": entries, "secrets": secrets, "warnings": warnings}


def summarize(entries):
    by_folder = {}
    for e in entries:
        top = e["rel"].split("/")[0] if "/" in e["rel"] else "."
        slot = by_folder.setdefault(f"{e['area']}:{top}", {"files": 0, "bytes": 0})
        slot["files"] += 1
        slot["bytes"] += e["size"]
    return by_folder


def export_transfer(root, destination, *, include_secrets=False, only=None, allow_dirty=False,
                    include_claude=True, make_zip=True, dry_run=False, run=None, home=None,
                    disk_usage=shutil.disk_usage, log=None):
    """Write the transfer under ``destination``; returns a summary dict."""
    root = Path(root).resolve()
    home = Path(home) if home is not None else Path.home()
    log = log or (lambda msg: None)
    if not (root / ".git").exists():
        raise TransferError(f"{root} is not a git checkout")
    plan = plan_export(root, home, include_secrets=include_secrets, only=only, allow_dirty=allow_dirty,
                       include_claude=include_claude, run=run)
    entries = plan["entries"]
    total = sum(e["size"] for e in entries)
    result = {"root": str(root), "files": len(entries), "bytes": total, "by_folder": summarize(entries),
              "secrets_skipped": plan["secrets"], "warnings": plan["warnings"], "dry_run": dry_run}
    if dry_run:
        return result
    destination = Path(destination)
    long_path(destination).mkdir(parents=True, exist_ok=True)
    free = disk_usage(destination).free
    if free < total * FREE_SPACE_MARGIN:
        raise TransferError(f"not enough free space at {destination}: need {total * FREE_SPACE_MARGIN / 1e9:.2f} GB, "
                            f"have {free / 1e9:.2f} GB")
    out = long_path(destination / TRANSFER_DIR)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="spl-bundle-") as scratch:
        _git(root, ["bundle", "create", str(Path(scratch) / "repo.bundle"), "--all"], run)
        sha256_copy(Path(scratch) / "repo.bundle", out / "repo.bundle")
    files = []
    for i, e in enumerate(entries, 1):
        dst = out / e["area"] / e["rel"]
        if dst.is_file() and dst.stat().st_size == e["size"] and sha256_file(dst) == sha256_file(e["src"]):
            digest = sha256_file(dst)
        else:
            digest = sha256_copy(e["src"], dst)
        files.append({"path": e["rel"], "area": e["area"], "size": e["size"], "secret": e["secret"],
                      "sha256": digest})
        if i % 500 == 0:
            log(f"copied {i}/{len(entries)} files")
    try:
        from stochpylib import __version__ as version
    except Exception:  # pragma: no cover
        version = "unknown"
    head = _git(root, ["rev-parse", "HEAD"], run)
    manifest = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "source_root": str(root), "source_home": str(home),
                "claude_key": claude_project_key(root),
                "git_head": (head.decode() if isinstance(head, bytes) else head).strip(),
                "python": sys.version.split()[0], "stochpylib_version": version, "files": files}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    (out / "README.txt").write_text(
        "Stochpylib transfer\n\nOn the new machine:\n"
        "  git clone repo.bundle Stochpylib   (or clone from GitHub)\n"
        "  spl migrate import <this folder or the .zip> --repo <path to the clone>\n"
        "  spl migrate verify <this folder or the .zip> --repo <path to the clone>\n"
        "  spl hardware show && spl hardware verify\n"
        + ("\nSecrets were skipped; copy by hand:\n" + "\n".join(f"  {s}" for s in plan["secrets"]) + "\n"
           if plan["secrets"] else ""), encoding="utf-8")
    result["transfer"] = str(destination / TRANSFER_DIR)
    if make_zip:
        zip_path = destination / f"{TRANSFER_DIR}-{datetime.now().strftime('%Y%m%d')}.zip"
        base = long_path(destination)
        with zipfile.ZipFile(long_path(zip_path), "w", zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(p for p in out.rglob("*") if p.is_file()):
                zf.write(path, path.relative_to(base).as_posix())
        result["zip"] = str(zip_path)
    return result


def _open_source(source):
    """``(directory containing manifest.json, cleanup)`` for a transfer folder or zip."""
    source = Path(source)
    cleanup = None
    if long_path(source).is_file() and source.suffix.lower() == ".zip":
        tmp = long_path(tempfile.mkdtemp(prefix="spl-import-"))
        with zipfile.ZipFile(long_path(source)) as zf:
            for name in zf.namelist():
                parts = name.replace(chr(92), "/").split("/")
                if name.startswith(("/", chr(92))) or ".." in parts or ":" in parts[0]:
                    raise TransferError(f"unsafe path in zip: {name}")
            for info in zf.infolist():
                target = tmp / info.filename
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as fin, open(target, "wb") as fout:
                    shutil.copyfileobj(fin, fout)
        source, cleanup = tmp, tmp
    if long_path(source / "manifest.json").is_file():
        return source, cleanup
    if long_path(source / TRANSFER_DIR / "manifest.json").is_file():
        return source / TRANSFER_DIR, cleanup
    if cleanup:
        shutil.rmtree(cleanup, ignore_errors=True)
    raise TransferError(f"no manifest.json under {source}")


def _load_manifest(directory):
    try:
        return json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TransferError(f"unreadable manifest.json ({exc})") from exc


def import_transfer(source, repo, *, home=None, yes=False, dry_run=False):
    """Hash everything, then write; returns ``{files, targets, conflicts, written, skipped, ...}``."""
    repo = Path(repo).resolve()
    home = Path(home) if home is not None else Path.home()
    directory, cleanup = _open_source(source)
    directory = long_path(directory)
    try:
        manifest = _load_manifest(directory)
        bad = [f["path"] for f in manifest["files"]
               if not (directory / f["area"] / f["path"]).is_file()
               or sha256_file(directory / f["area"] / f["path"]) != f["sha256"]]
        if bad:
            raise TransferError(f"{len(bad)} file(s) failed their sha256 check, nothing was written")
        new_key = claude_project_key(repo)
        old_key = manifest.get("claude_key", "")
        targets = []
        repo_fs, home_fs = long_path(repo), long_path(home)
        for f in manifest["files"]:
            src = directory / f["area"] / f["path"]
            if f["area"] == "repo":
                targets.append((src, repo_fs / f["path"], False))
            elif f["area"] == "spl_home":
                targets.append((src, home_fs / ".stochpylib" / f["path"], False))
            else:
                rel = f["path"]
                targets.append((src, home_fs / ".claude" / rel, True))
                prefix = f"projects/{old_key}/"
                if old_key and old_key != new_key and rel.startswith(prefix):
                    targets.append((src, home_fs / ".claude" / "projects" / new_key / rel[len(prefix):], True))
        conflicts, plan = [], []
        for src, dst, is_claude in targets:
            data = src.read_bytes()
            if is_claude and dst.suffix == ".md":
                data = remap_text(data.decode("utf-8", "replace"), manifest["source_root"], repo,
                                  manifest["source_home"], home).encode("utf-8")
            same = dst.is_file() and hashlib.sha256(dst.read_bytes()).digest() == hashlib.sha256(data).digest()
            if dst.is_file() and not same:
                conflicts.append(str(dst).removeprefix(EXTENDED_PREFIX))
            plan.append((dst, data, same))
        result = {"files": len(manifest["files"]), "targets": len(plan), "conflicts": conflicts,
                  "claude_key": new_key, "dry_run": dry_run, "written": 0,
                  "skipped": sum(1 for _, _, same in plan if same)}
        if conflicts and not yes:
            raise TransferError(f"{len(conflicts)} existing file(s) differ and would be overwritten "
                                f"(first: {conflicts[0]}); pass --yes to overwrite")
        if dry_run:
            return result
        for dst, data, same in plan:
            if same:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            result["written"] += 1
        report = home_fs / ".stochpylib" / "migrate" / f"import-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps({**result, "source": str(source), "repo": str(repo)}, indent=2), encoding="utf-8")
        result["report"] = str(home / ".stochpylib" / "migrate" / report.name)
        return result
    finally:
        if cleanup:
            shutil.rmtree(cleanup, ignore_errors=True)


def verify_transfer(source, repo):
    """Rehash the repo-area files in place: ``{checked, missing, different, ok}``."""
    repo = Path(repo).resolve()
    directory, cleanup = _open_source(source)
    try:
        manifest = _load_manifest(directory)
    finally:
        if cleanup:
            shutil.rmtree(cleanup, ignore_errors=True)
    missing, different, checked = [], [], 0
    repo_fs = long_path(repo)
    for f in manifest["files"]:
        if f["area"] != "repo":
            continue
        path = repo_fs / f["path"]
        checked += 1
        if not path.is_file():
            missing.append(f["path"])
        elif sha256_file(path) != f["sha256"]:
            different.append(f["path"])
    return {"checked": checked, "missing": missing, "different": different, "ok": not missing and not different}


def _human(n):
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{n / 1e3:.1f} KB"


def cmd_export(args, **kw):
    root = Path(args.repo) if args.repo else Path.cwd()
    try:
        res = export_transfer(root, args.dest, include_secrets=args.include_secrets, only=args.only,
                              allow_dirty=args.allow_dirty, include_claude=not args.no_claude,
                              make_zip=not args.no_zip, dry_run=args.dry_run,
                              log=lambda m: print(m, file=sys.stderr), **kw)
    except TransferError as exc:
        return fail("migrate export", str(exc), EXIT_USAGE if "not a git" in str(exc) else EXIT_FAIL)

    def render(r):
        lines = [f"{'would carry' if r['dry_run'] else 'carried'} {r['files']} files, {_human(r['bytes'])}"]
        lines += [f"  {k:<40} {v['files']:>6} files  {_human(v['bytes']):>10}" for k, v in sorted(r["by_folder"].items())]
        if r["secrets_skipped"]:
            lines.append("copy by hand (secrets): " + ", ".join(r["secrets_skipped"]))
        lines += [f"warning: {w}" for w in r["warnings"]]
        if "transfer" in r:
            lines.append(f"transfer: {r['transfer']}" + (f"\nzip:      {r['zip']}" if "zip" in r else ""))
        return "\n".join(lines)

    emit(res, args.json, render)
    return EXIT_OK


def cmd_import(args, **kw):
    try:
        res = import_transfer(args.source, args.repo or Path.cwd(), yes=args.yes, dry_run=args.dry_run, **kw)
    except TransferError as exc:
        return fail("migrate import", str(exc), EXIT_USAGE if "pass --yes" in str(exc) else EXIT_FAIL)

    def render(r):
        head = "would write" if r["dry_run"] else "wrote"
        return (f"{head} {r['targets'] - r['skipped']} of {r['targets']} files ({r['skipped']} already identical)\n"
                "next: spl migrate verify <source> --repo <repo>, spl hardware show, spl hardware verify")

    emit(res, args.json, render)
    return EXIT_OK


def cmd_verify(args):
    try:
        res = verify_transfer(args.source, args.repo or Path.cwd())
    except TransferError as exc:
        return fail("migrate verify", str(exc))
    emit(res, args.json, lambda r: (f"checked {r['checked']} files: " + ("all match" if r["ok"] else
                                    f"{len(r['missing'])} missing, {len(r['different'])} different")))
    return EXIT_OK if res["ok"] else EXIT_FAIL


def add_parser(sub):
    p = sub.add_parser("migrate", help="move development to another machine (hashed bundle)")
    ms = p.add_subparsers(dest="migrate_command", metavar="<export|import|verify>")
    e = ms.add_parser("export", help="pack what git does not carry")
    e.add_argument("--dest", required=True, help="folder to write spl-transfer/ (and the zip) into")
    e.add_argument("--repo", default=None, help="checkout to export (default: current directory)")
    e.add_argument("--include-secrets", action="store_true")
    e.add_argument("--only", action="append", metavar="PATH", help="restrict repo files to this prefix (repeatable)")
    e.add_argument("--allow-dirty", action="store_true", help="carry uncommitted changes of tracked files too")
    e.add_argument("--no-claude", action="store_true", help="skip ~/.claude project memory and plans")
    e.add_argument("--no-zip", action="store_true")
    e.add_argument("--dry-run", action="store_true", dest="dry_run")
    e.add_argument("--json", action="store_true")
    i = ms.add_parser("import", help="unpack a transfer into a checkout")
    i.add_argument("source", help="spl-transfer folder or .zip")
    i.add_argument("--repo", default=None, help="the cloned checkout (default: current directory)")
    i.add_argument("--yes", action="store_true", help="overwrite differing files")
    i.add_argument("--dry-run", action="store_true", dest="dry_run")
    i.add_argument("--json", action="store_true")
    v = ms.add_parser("verify", help="rehash the carried repo files in the checkout")
    v.add_argument("source", help="spl-transfer folder, .zip or manifest folder")
    v.add_argument("--repo", default=None)
    v.add_argument("--json", action="store_true")
    return p


def run_migrate(args):
    command = getattr(args, "migrate_command", None)
    if command == "export":
        return cmd_export(args)
    if command == "import":
        return cmd_import(args)
    if command == "verify":
        return cmd_verify(args)
    return fail("migrate", "choose one of: export, import, verify", EXIT_USAGE)

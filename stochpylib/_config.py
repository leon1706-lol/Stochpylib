"""Opt-in performance options: parallelism, device, precision and JIT.

Every option defaults to the legacy behaviour, so a call with nothing set returns the
same numbers as before. Precedence: explicit keyword argument > :func:`options` context
> :func:`set_options` > an opted-in profile > defaults.

Private and dependency-free (numpy + stdlib only) so every module can import it with no
cycle; ``stochpylib.utils`` is the public face (``options``, ``set_options``, ...).
"""

import contextlib
import contextvars
import dataclasses
import json
import os
import threading
from pathlib import Path

import numpy as np

class _Unset:
    def __repr__(self):
        return "<unset>"

    def __reduce__(self):
        return "_UNSET"


_UNSET = _Unset()

DEVICES = ("cpu", "cuda", "auto")
DTYPES = ("float64", "float32")
JITS = ("off", "auto", "numba")
BACKENDS = ("serial", "thread", "process", "auto")

PRESETS = {
    "exact": {},
    "fast": {"n_jobs": -1, "parallel_backend": "auto", "jit": "auto"},
    "gpu": {"n_jobs": -1, "parallel_backend": "auto", "jit": "auto",
            "device": "auto", "dtype": "float32"},
    "server": {"n_jobs": -1, "parallel_backend": "process", "device": "cpu", "jit": "auto"},
    "workstation": {"n_jobs": -1, "parallel_backend": "auto", "device": "auto", "jit": "auto"},
}
PROFILE_PRESETS = ("workstation", "server", "default")


@dataclasses.dataclass(frozen=True)
class PerformanceOptions:
    """Every field's default reproduces the pre-options behaviour exactly."""

    n_jobs: int | None = None
    parallel_backend: str = "thread"
    chunk_size: int | None = None
    device: str = "cpu"
    dtype: str = "float64"
    jit: str = "off"
    blas_threads: int | None = None
    source: str = "default"

    def is_default(self):
        return all(getattr(self, f.name) == f.default
                   for f in dataclasses.fields(self) if f.name != "source")

    def as_dict(self):
        return dataclasses.asdict(self)

    @property
    def np_dtype(self):
        return np.dtype(self.dtype)


_FIELDS = tuple(f.name for f in dataclasses.fields(PerformanceOptions))
_SETTABLE = tuple(n for n in _FIELDS if n != "source")


def _norm_dtype(value):
    try:
        name = np.dtype(value).name
    except TypeError:
        raise ValueError(f"unknown dtype {value!r}; expected one of {DTYPES}") from None
    if name not in DTYPES:
        raise ValueError(f"unknown dtype {value!r}; expected one of {DTYPES}")
    return name


def validate(opts):
    """Raise a one-line ``ValueError`` for any invalid field; returns ``opts``."""
    n_jobs = opts.n_jobs
    if n_jobs is not None and (isinstance(n_jobs, bool) or not isinstance(n_jobs, (int, np.integer))
                               or (n_jobs != -1 and n_jobs < 1)):
        raise ValueError(f"n_jobs must be None, -1 or an integer >= 1, got {n_jobs!r}")
    for name, allowed in (("parallel_backend", BACKENDS), ("device", DEVICES),
                          ("dtype", DTYPES), ("jit", JITS)):
        if getattr(opts, name) not in allowed:
            raise ValueError(f"{name} must be one of {allowed}, got {getattr(opts, name)!r}")
    for name in ("chunk_size", "blas_threads"):
        v = getattr(opts, name)
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1):
            raise ValueError(f"{name} must be None or an integer >= 1, got {v!r}")
    return opts


def make(base=None, *, preset=None, source="set", **kwargs):
    """A validated options object: ``base`` (or the defaults) + a preset + overrides."""
    unknown = sorted(set(kwargs) - set(_SETTABLE))
    if unknown:
        raise ValueError(f"unknown option(s) {unknown}; expected a subset of {list(_SETTABLE)}")
    values = (base or PerformanceOptions()).as_dict()
    if preset is not None:
        if preset not in PRESETS:
            raise ValueError(f"unknown preset {preset!r}; expected one of {sorted(PRESETS)}")
        values.update(PRESETS[preset])
    values.update(kwargs)
    if "dtype" in values:
        values["dtype"] = _norm_dtype(values["dtype"])
    values["source"] = source
    return validate(PerformanceOptions(**values))


def from_dict(data, source="set"):
    """Options from a plain dict (a profile, a worker payload); unknown keys raise."""
    data = dict(data)
    data.pop("source", None)
    return make(None, source=source, **data)


def compute_record(opts=None):
    """``None`` for default options, else the non-default fields plus ``source``;
    stored in ``MCResult.extras['compute']`` so a run records how it was computed."""
    opts = opts or current()
    if opts.is_default():
        return None
    defaults = PerformanceOptions()
    rec = {f: getattr(opts, f) for f in _SETTABLE if getattr(opts, f) != getattr(defaults, f)}
    rec["source"] = opts.source
    return rec


_LOCK = threading.Lock()
_GLOBAL = {"opts": None, "profile_checked": False}
_CTX = contextvars.ContextVar("stochpylib_options", default=None)


def stochpylib_home():
    """Per-user state folder: ``$STOCHPYLIB_HOME`` or ``~/.stochpylib``."""
    env = os.environ.get("STOCHPYLIB_HOME")
    return Path(env) if env else Path.home() / ".stochpylib"


def profile_path(path=None):
    if path is not None:
        return Path(path)
    env = os.environ.get("STOCHPYLIB_PROFILE_FILE")
    return Path(env) if env else stochpylib_home() / "profile.json"


def read_profile(path=None):
    """The saved profile as a dict, or ``None`` if the file does not exist.

    Raises ``ValueError`` naming the file when it is unreadable, not a JSON object, or
    holds an unknown/invalid option."""
    p = profile_path(path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"profile {p}: unreadable ({exc})") from exc
    if not isinstance(data, dict):
        raise ValueError(f"profile {p}: expected a JSON object")
    try:
        from_dict(data, source=f"profile:{p}")
    except ValueError as exc:
        raise ValueError(f"profile {p}: {exc}") from exc
    return data


def write_profile(values, path=None):
    """Validate and write ``values`` (only non-default fields are kept)."""
    opts = from_dict(values)
    data = {f: getattr(opts, f) for f in _SETTABLE
            if getattr(opts, f) != getattr(PerformanceOptions(), f)}
    p = profile_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return p


def clear_profile(path=None):
    p = profile_path(path)
    if p.is_file():
        p.unlink()
        return True
    return False


def profile_opted_in():
    return os.environ.get("STOCHPYLIB_PROFILE", "") not in ("", "0")


def use_profile(path=None):
    """Apply the saved profile process-wide (an explicit opt-in); returns the options."""
    data = read_profile(path)
    if data is None:
        raise ValueError(f"no profile at {profile_path(path)}; create one with "
                         "'spl hardware profile --set workstation'")
    opts = from_dict(data, source=f"profile:{profile_path(path)}")
    with _LOCK:
        _GLOBAL["opts"] = opts
    return opts


def _forget():
    """Drop all process-wide state (tests: re-reads ``STOCHPYLIB_PROFILE`` on the next call)."""
    with _LOCK:
        _GLOBAL["opts"] = None
        _GLOBAL["profile_checked"] = False
    _BACKEND_CACHE.clear()


def current():
    """The options in force: context > ``set_options`` > opted-in profile > defaults."""
    ctx = _CTX.get()
    if ctx is not None:
        return ctx
    opts = _GLOBAL["opts"]
    if opts is not None:
        return opts
    if not _GLOBAL["profile_checked"]:
        with _LOCK:
            _GLOBAL["profile_checked"] = True
        if profile_opted_in():
            data = read_profile()
            if data is not None:
                opts = from_dict(data, source=f"profile:{profile_path()}")
                with _LOCK:
                    _GLOBAL["opts"] = opts
                return opts
    return PerformanceOptions()


def set_options(*, preset=None, **kwargs):
    """Change the process-wide options (kept until :func:`reset_options`)."""
    opts = make(current(), preset=preset, source="set", **kwargs)
    with _LOCK:
        _GLOBAL["opts"] = opts
        _GLOBAL["profile_checked"] = True
    return opts


def reset_options():
    """Back to the defaults; an opted-in profile is not re-read until the next process."""
    with _LOCK:
        _GLOBAL["opts"] = None
        _GLOBAL["profile_checked"] = True
    return PerformanceOptions()


@contextlib.contextmanager
def options(*, preset=None, **kwargs):
    """Scoped options, visible to worker threads and processes started inside it."""
    opts = make(current(), preset=preset, source="context", **kwargs)
    token = _CTX.set(opts)
    try:
        yield opts
    finally:
        _CTX.reset(token)


def resolve(name, explicit=_UNSET):
    """``explicit`` unless it is the unset sentinel, else the option's current value."""
    return getattr(current(), name) if explicit is _UNSET else explicit


def np_dtype(dtype=_UNSET):
    """The numpy dtype in force (float64 unless float32 was asked for)."""
    value = resolve("dtype", dtype)
    return np.dtype(_norm_dtype(value) if value is not None else "float64")


_BACKEND_CACHE = {}


def resolve_backend(backend=_UNSET):
    """``None`` (plain numpy) or a ``GPUBackend``.

    A passed ``backend`` is returned as-is (``None`` keeps the legacy numpy path). Unset,
    the ``device`` option decides: ``cpu`` -> ``None``, ``cuda`` -> CuPy (error if there is
    no device), ``auto`` -> CuPy when a device is visible, else ``None``. Options-driven
    backends draw with the device's own RNG, so they are fast but not bit-reproducible
    against the CPU stream."""
    if backend is not _UNSET:
        return backend
    opts = current()
    if opts.device == "cpu":
        return None
    key = (opts.device, opts.dtype)
    if key not in _BACKEND_CACHE:
        from stochpylib.utils import _backends
        from stochpylib.utils.performance import GPUBackend

        if opts.device == "cuda":
            if not _backends.cupy_has_device():
                raise RuntimeError("device='cuda' but CuPy sees no CUDA device; install "
                                   "'stochpylib[gpu-cuda13]' (or [gpu]) and check the driver "
                                   "(see 'spl hardware show')")
            gb = GPUBackend("cupy", native_rng=True, dtype=opts.dtype)
        else:
            gb = GPUBackend("auto", native_rng=True, dtype=opts.dtype)
            if gb.name == "numpy":
                gb = None
        _BACKEND_CACHE[key] = gb
    return _BACKEND_CACHE[key]


def install(opts_dict):
    """Make ``opts_dict`` the options of a worker process (called once per task)."""
    opts = from_dict(opts_dict, source=opts_dict.get("source", "set"))
    _CTX.set(opts)
    return opts

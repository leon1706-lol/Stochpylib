"""Opt-in performance options: multi-core, GPU, float32, JIT and native samplers.

Everything defaults to the legacy behaviour (single stream, float64, numpy inverse-CDF
samplers), so results only change when an option is switched on. Precedence: explicit
keyword argument > :func:`options` context > :func:`set_options` > opted-in profile >
defaults. A saved profile (``spl hardware profile``) applies only after
:func:`use_profile` or with ``STOCHPYLIB_PROFILE=1``.
"""

from stochpylib import _config
from stochpylib._config import PerformanceOptions, options, reset_options, set_options, use_profile

__all__ = ["PerformanceOptions", "get_options", "options", "reset_options", "set_options",
           "use_profile"]


def get_options():
    """The :class:`PerformanceOptions` currently in force."""
    return _config.current()

"""Stochpylib: probability, distributions, stochastic processes and statistical computing.

Subpackages load on first access (``stochpylib.distributions`` imports only that package and
what it needs), so ``import stochpylib`` itself is near-instant.
"""

import importlib
from typing import TYPE_CHECKING

__all__ = [
    "advanced_mcmc",
    "bayesian",
    "copulas",
    "distributions",
    "experimental_design",
    "financial_stochastics",
    "gaussian_processes",
    "information_theory",
    "levy_processes",
    "montecarlo",
    "nonparametric",
    "numerical_methods",
    "optimization",
    "probability",
    "queueing",
    "random_matrix",
    "robust_statistics",
    "spatial_statistics",
    "statistics",
    "survival",
    "timeseries",
    "utils",
    "viz",
]

__version__ = "0.21.0"

if TYPE_CHECKING:  # pragma: no cover
    from stochpylib import (  # noqa: F401
        advanced_mcmc, bayesian, copulas, distributions, experimental_design,
        financial_stochastics, gaussian_processes, information_theory, levy_processes,
        montecarlo, nonparametric, numerical_methods, optimization, probability, queueing,
        random_matrix, robust_statistics, spatial_statistics, statistics, survival,
        timeseries, utils, viz,
    )
    from stochpylib.utils.config import options  # noqa: F401


def __getattr__(name):
    if name in __all__:
        module = importlib.import_module(f"stochpylib.{name}")
        globals()[name] = module
        return module
    if name == "options":
        from stochpylib.utils.config import options

        return options
    raise AttributeError(f"module 'stochpylib' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__) | {"options"})

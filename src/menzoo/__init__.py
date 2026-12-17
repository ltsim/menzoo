"""menzoo: Metaheuristic Evolutionary & Nature-inspired Zoo of Optimization.

A collection of optimization algorithms (GWO, PSO, DE, ...) built on ``cmenpy``.

The package also ships the global operator vocabulary
(``menzoo.operators``) and an MRO-aware kernel introspection helper
(``menzoo.prepare``). Benchmark functions are not vendored here: use
``opfunu-core`` (numerical) or ``enoppy-core`` (engineering), installed
separately.
"""

import cmenpy as cm

from menzoo.algorithms import (
    ALGORITHMS,
    GROUPS,
    OptimizerInfo,
    describe_optimizer,
    find_optimizers,
    get_optimizer,
)
from menzoo.runtime import kernels, prepare

__version__ = "2026a0"

__all__ = [
    "ALGORITHMS",
    "GROUPS",
    "OptimizerInfo",
    "__version__",
    "describe_optimizer",
    "find_optimizers",
    "get_optimizer",
    "kernels",
    "prepare",
]


def __getattr__(name: str) -> cm.TemplateOptimizerModel:
    """Resolve algorithm class names (e.g.``mz.GreyWolfOptimizer``)."""
    try:
        return ALGORITHMS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None

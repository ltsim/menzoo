"""Satin bowerbird optimizer (SBO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["SatinBowerbirdOptimizerOperatorMixin"]


@cm.module
class SatinBowerbirdOptimizerOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every SBO variant.

    Inheriting this mixin gives a template class the attraction step and
    the fitness-probability helper, plus the global ``clip``,``bounds``
    and ``greedy`` operators from
    [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def step(
        x: ScalarFloat,
        guide: ScalarFloat,
        gbest: ScalarFloat,
        lamda: ScalarFloat,
    ) -> ScalarFloat:
        """Step a bower toward the midpoint of its guide and the best.

        $x' = x + lamda * ((guide + gbest) / 2 - x)$. Pure elementwise
        arithmetic, hence ``@cm.vectorize``;``gbest`` broadcasts along the
        gene axis and ``lamda`` along the bower axis.

        Args:
            x: incumbent gene.
            guide: roulette-selected bower gene.
            gbest: global-best gene.
            lamda: attraction scale for this bower.

        Returns:
            the stepped gene."""
        return x + lamda * ((guide + gbest) / 2.0 - x)

    @staticmethod
    def roulette_probs(f: NDArray[np.float64], sense: str) -> NDArray[np.float64]:
        """Return non-negative selection probabilities from raw fitness.

        A plain helper: $w = f - min(f)$ for maximisation (or
        $max(f) - f$ for minimisation), shifted by $1e-12$ and
        normalised.

        Args:
            f: raw fitness values, shape ``(pop,)``.
            sense:``"min"``or``"max"``.

        Returns:
            selection probabilities summing to one, shape``(pop,) ``."""
        if str(sense).lower().startswith("max"):
            w = f - np.min(f) + 1e-12
        else:
            w = np.max(f) - f + 1e-12
        return np.asarray(w / (np.sum(w) + 1e-12), dtype=float)

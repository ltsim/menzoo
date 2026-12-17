"""Invasive weed optimization (IWO) operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["InvasiveWeedOptimizationOperatorMixin"]


@cm.module
class InvasiveWeedOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the invasive weed optimizer.

    Inheriting this mixin gives a template class the seed-dispersal step
    plus the global ``clip``,``bounds`` and ``score`` operators from
    [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def disperse(
        parent: ScalarFloat, step: ScalarFloat, sigma: ScalarFloat
    ) -> ScalarFloat:
        """Disperse one seed gene by a scaled Gaussian step.

        $seed = parent + sigma * step$, the standard IWO dispersal.
        Pure elementwise arithmetic, hence ``@cm.vectorize``; the parent
        block, the standard-normal draws and the scalar ``sigma``
        broadcast to a ``(seeds, ndim)`` matrix.

        Args:
            parent: parent gene value.
            step: standard-normal dispersal sample.
            sigma: current dispersal deviation.

        Returns:
            the dispersed seed gene."""
        return parent + sigma * step

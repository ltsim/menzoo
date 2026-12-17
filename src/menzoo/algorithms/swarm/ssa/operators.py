"""Sparrow search algorithm (SSA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["SparrowSearchAlgorithmOperatorMixin"]


@cm.module
class SparrowSearchAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the sparrow search variants.

        Inheriting this mixin gives a template class the producer/scrounger
        update (`forage`) plus every global operator (``uniform``,
    ``bounds``,``clip``,``greedy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        SCOUT_SCALE: scale of the scout gaussian kick"""

    #: scale of the scout gaussian kick.
    SCOUT_SCALE: cm.Constant[float, 0.1]

    @cm.vectorize
    def forage(
        x: ScalarFloat,
        best: ScalarFloat,
        worst: ScalarFloat,
        r1: ScalarFloat,
        alarm: ScalarFloat,
        st: ScalarFloat,
    ) -> ScalarFloat:
        """Producer/scrounger update; an alarm above ``st`` scatters.

        If $alarm < st$ the sparrow moves toward the best,
        $X' = X + r1 (best - X)$; otherwise it flees the worst,
        $X' = X + r1 (X - worst)$. Pure elementwise arithmetic with a
        scalar alarm branch, so a ``@cm.vectorize``kernel.

        Args:
            x: one sparrow coordinate.
            best: producer (best) coordinate.
            worst: worst coordinate.
            r1: uniform step draw.
            alarm: alarm value for this epoch.
            st: safety threshold `` ST``.

        Returns:
            one candidate coordinate."""
        if alarm < st:
            return x + r1 * (best - x)
        return x + r1 * (x - worst)

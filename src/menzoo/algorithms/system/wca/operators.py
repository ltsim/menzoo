"""Water cycle algorithm (WCA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["WaterCycleAlgorithmOperatorMixin"]


@cm.module
class WaterCycleAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators for the water cycle algorithm.

        Inheriting this mixin gives a template class the flow step
        (`flow`) plus every global operator (``greedy``,``clip``,
    ``bounds``,``uniform``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        RAIN_PROBABILITY: probability that an iteration triggers rain"""

    #: probability that an iteration triggers rain.
    RAIN_PROBABILITY: cm.Constant[float, 0.1]

    @cm.vectorize
    def flow(
        x: ScalarFloat, target: ScalarFloat, rand: ScalarFloat, coef: ScalarFloat
    ) -> ScalarFloat:
        """Flow step $x + rand * C (target - x)$, one gene.

        A stream (or river) moves a random fraction ``rand`` of the
        distance toward its guide with intensity $C = wc$ (Eq. 5). Pure
        per-element arithmetic, so a ``@cm.vectorize``ufunc; the caller
        broadcasts the per-row `` rand``draw to a full matrix.

        Args:
            x: current coordinate.
            target: guide coordinate (river or sea, same shape).
            rand: per-row uniform draw broadcast to the shape of `` x``.
            coef: flow intensity ``C`` (``wc``).

        Returns:
            one updated coordinate; call with arrays for a block."""
        return x + rand * coef * (target - x)

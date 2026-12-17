"""Squirrel search algorithm (SSA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["SquirrelSearchAlgorithmOperatorMixin"]


@cm.module
class SquirrelSearchAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the squirrel search algorithm.

        Inheriting this mixin gives a template class the gliding step
        (`glide`) plus every global operator (``uniform``,``bounds``,
    ``clip``,``greedy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def glide(
        x: ScalarFloat,
        targets: ScalarFloat,
        gc: ScalarFloat,
        r1: ScalarFloat,
    ) -> ScalarFloat:
        """Gliding step toward the assigned food source.

        $X' = X + gc * r1 * (target - X)$: a random-length glide toward
        the tree the squirrel was assigned. Pure elementwise arithmetic, so
        a ``@cm.vectorize`` kernel.

        Args:
            x: one squirrel coordinate.
            targets: assigned food-source coordinate.
            gc: gliding constant.
            r1: uniform glide draw.

        Returns:
            one candidate coordinate."""
        return x + gc * r1 * (targets - x)

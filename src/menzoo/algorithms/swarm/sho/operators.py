"""Spotted hyena optimizer (SHO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["SpottedHyenaOptimizerOperatorMixin"]


@cm.module
class SpottedHyenaOptimizerOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the spotted hyena optimizer.

        Inheriting this mixin gives a template class the encircling step
        (`encircle`) plus every global operator (``uniform``,``bounds``,
    ``clip``,``greedy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        BITE_SCALE: scale of the coefficients $B = 2r$ and $E = 2hr - h$"""

    #: scale of the coefficients $B = 2r$ and $E = 2hr - h$.
    BITE_SCALE: cm.Constant[float, 2.0]

    @cm.vectorize
    def encircle(
        x: ScalarFloat,
        best: ScalarFloat,
        b_mat: ScalarFloat,
        e_mat: ScalarFloat,
    ) -> ScalarFloat:
        """Spotted-hyena encircling step around the leading hyena.

        $X' = best - E * |B * best - X|$ where $B = 2 r$ is the prey
        weight and $E = 2 h r - h$ the control vector. Pure elementwise
        arithmetic, so a ``@cm.vectorize``kernel.

        Args:
            x: one hyena coordinate.
            best: leading-hyena coordinate.
            b_mat: prey-weight coefficient `` B``.
            e_mat: control coefficient ``E``.

        Returns:
            one candidate coordinate."""
        d = abs(b_mat * best - x)
        return best - e_mat * d

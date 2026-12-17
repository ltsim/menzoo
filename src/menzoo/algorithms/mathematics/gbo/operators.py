"""Gradient-based optimizer (GBO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["GradientBasedOptimizerOperatorMixin"]


@cm.module
class GradientBasedOptimizerOperatorMixin(OperatorMixin):
    """Vectorized operators for the gradient-based optimizer.

    Inheriting this mixin gives a template class the three-curve blend
    (`blend`) plus every global operator (``greedy``,``clip``,
    ...) from [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def blend(
        x1: ScalarFloat,
        x2: ScalarFloat,
        x3: ScalarFloat,
        ra: ScalarFloat,
        rb: ScalarFloat,
    ) -> ScalarFloat:
        """Blend the three GBO search curves for one gene.

        Implements $ra (rb x1 + (1 - rb) x2) + (1 - ra) x3$. Pure
        elementwise math, so a ``@cm.vectorize``ufunc: the per-row
        weights `` ra``/``rb`` are broadcast to full rows by the caller.

        Args:
            x1: first search-curve value.
            x2: second search-curve value.
            x3: third search-curve value.
            ra: first blend weight.
            rb: second blend weight.

        Returns:
            the blended gene value."""
        return ra * (rb * x1 + (1.0 - rb) * x2) + (1.0 - ra) * x3

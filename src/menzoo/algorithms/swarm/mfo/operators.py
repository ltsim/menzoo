"""Moth-flame optimization (MFO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, ScalarFloat

__all__ = ["MothFlameOptimizationOperatorMixin"]


@cm.module
class MothFlameOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every moth-flame optimizer.

        Inheriting this mixin gives a template class the spiral flight
        (`spiral`) plus every global operator (``uniform``,``clip``,
    ``greedy``,``oppose``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def spiral(
        x: FloatMatrix,
        flames: FloatMatrix,
        b: ScalarFloat,
        t: FloatMatrix,
    ) -> ScalarFloat:
        """Logarithmic spiral flight around the assigned flames.

                For moth ``i`` and dimension ``j``, with distance
                $D = |flame - X|$:

                $X' = D * exp(b * t) * cos(2 pi t) + flame$.

                Every gene depends only on its moth and flame genes, the scalar
                spiral tightness ``b`` and the spiral parameter ``t``, so a
        ``@cm.vectorize``kernel applies it elementwise.

                Args:
                    x: current moth positions `` (pop, ndim)``.
                    flames: flame assigned to each moth ``(pop, ndim)``.
                    b: spiral tightness (scalar).
                    t: spiral parameter ``(pop, ndim)`` in $[-1, 1]$.

                Returns:
                    candidate positions ``(pop, ndim)``."""
        d = abs(flames - x)
        return float(d * np.exp(b * t) * np.cos(2.0 * np.pi * t) + flames)

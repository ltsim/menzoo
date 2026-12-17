"""Jaya algorithm (JA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector, ScalarFloat

__all__ = ["JayaAlgorithmOperatorMixin"]


@cm.module
class JayaAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every Jaya variant.

        Inheriting this mixin gives a template class the Jaya move
        (`jaya`) plus every global operator (``uniform``,``clip``,
    ``greedy``,``levy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def jaya(
        x: FloatMatrix,
        best: FloatVector,
        worst: FloatVector,
        r1: FloatMatrix,
        r2: FloatMatrix,
    ) -> ScalarFloat:
        """Jaya move toward the best and away from the worst.

        For candidate ``i`` and dimension ``j``:

        $X' = X + r1 * (best - |X|) - r2 * (worst - |X|)$.

        The two uniform weights are independent per gene. Every gene is a
        scalar function of its own value, the per-dimension best/worst
        anchors and its random weights, so a ``@cm.vectorize``kernel
        applies the formula elementwise.

        Args:
            x: current positions `` (pop, ndim)``.
            best: best position found so far ``(ndim,)``.
            worst: worst position found so far ``(ndim,)``.
            r1: first random matrix ``(pop, ndim)`` in ``[0, 1]``.
            r2: second random matrix ``(pop, ndim)`` in ``[0, 1]``.

        Returns:
            candidate positions ``(pop, ndim)``."""
        return float(x + r1 * (best - abs(x)) - r2 * (worst - abs(x)))

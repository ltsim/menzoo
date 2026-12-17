"""Social spider optimization (SSpiderO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector

__all__ = ["SocialSpiderOptimizationOperatorMixin"]


@cm.module
class SocialSpiderOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the social spider optimization.

        Inheriting this mixin gives a template class the cooperative mating
        step (`cooperate`) plus every global operator (``uniform``,
    ``bounds``,``clip``,``greedy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        FEMALE_FRACTION: share of the group that follows the females"""

    #: share of the group that follows the females.
    FEMALE_FRACTION: cm.Constant[float, 0.7]

    @cm.precompile(parallel=True)
    def cooperate(
        x: FloatMatrix,
        best: FloatVector,
        r1: FloatMatrix,
        r2: FloatMatrix,
        female: FloatVector,
    ) -> FloatMatrix:
        """Female cooperative versus male dominance move toward the best.

        If spider ``i`` is female ($female[i] > 0.5$) it takes the
        cooperative step
        $X' = X + r1 (best - X) + r2 (best - 2 X)$; otherwise the male
        dominance step $X' = X + r1 (best - X)$. The choice is a per-row
        branch, so this is a ``@cm.precompile``kernel; rows are
        independent, so the outer stream uses `` cm.prange``.

        Args:
            x: current positions ``(pop, ndim)``.
            best: best-spider position ``(ndim,)``.
            r1: vibration-weighted first draw ``(pop, ndim)``.
            r2: vibration-weighted second draw ``(pop, ndim)``.
            female: female indicator per spider ``(pop,)``.

        Returns:
            candidate positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                if female[i] > 0.5:
                    out[i, j] = (
                        x[i, j]
                        + r1[i, j] * (best[j] - x[i, j])
                        + r2[i, j] * (best[j] - 2.0 * x[i, j])
                    )
                else:
                    out[i, j] = x[i, j] + r1[i, j] * (best[j] - x[i, j])
        return out

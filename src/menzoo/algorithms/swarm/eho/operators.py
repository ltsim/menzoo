"""Elephant Herding Optimization (EHO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector

__all__ = ["ElephantHerdingOptimizationOperatorMixin"]


@cm.module
class ElephantHerdingOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every elephant herding variant.

        Inheriting this mixin gives a template class the clan update
        (`eho_update`) plus every global operator (``greedy``,``clip``,
    ``bounds``,``uniform``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.precompile(parallel=True)
    def eho_update(
        x: FloatMatrix,
        matriarch: FloatMatrix,
        center: FloatMatrix,
        alpha: FloatVector,
        beta: FloatVector,
        r: FloatVector,
        is_matriarch: FloatVector,
    ) -> FloatMatrix:
        """Clan update: matriarchs move toward the centre, others follow.

                $x' = beta * center$ for a matriarch and
                $x' = x + alpha * r * (matriarch - x)$ otherwise (Wang et al.
                2015, clan-updating operator). Rows are independent, so it is a
        ``@cm.precompile(parallel=True)``kernel.

                Args:
                    x: current positions `` (pop, ndim)``.
                    matriarch: clan matriarch per elephant ``(pop, ndim)``.
                    center: clan centre per elephant ``(pop, ndim)``.
                    alpha: follower scaling ``(pop,)``.
                    beta: matriarch scaling ``(pop,)``.
                    r: uniform draws ``(pop,)`` in ``[0, 1]``.
                    is_matriarch:``1`` for matriarchs,``0`` otherwise ``(pop,)``.

                Returns:
                    candidate positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                if is_matriarch[i] > 0.5:
                    out[i, j] = beta[i] * center[i, j]
                else:
                    out[i, j] = x[i, j] + alpha[i] * r[i] * (matriarch[i, j] - x[i, j])
        return out

"""Tuna swarm optimization (TSO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector

__all__ = ["TunaSwarmOptimizationOperatorMixin"]


@cm.module
class TunaSwarmOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the tuna swarm optimization.

        Inheriting this mixin gives a template class the tuna forage step
        (`forage`) plus every global operator (``uniform``,``bounds``,
    ``clip``,``greedy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        ALPHA_DECAY: decay of the behaviour weight $alpha = 1 - 0.5t$"""

    #: decay of the behaviour weight $alpha = 1 - 0.5t$.
    ALPHA_DECAY: cm.Constant[float, 0.5]

    @cm.precompile(parallel=True)
    def forage(
        x: FloatMatrix,
        best: FloatVector,
        r1: FloatMatrix,
        alpha: float,
        spiral: FloatVector,
        pick: FloatVector,
    ) -> FloatMatrix:
        """Tuna parabolic school versus spiral forage around the best.

        If $pick[i] < 0.5$ tuna ``i`` schools parabolically,
        $X' = X + alpha r1 (best - X)$; otherwise it forages along a
        spiral, $X' = best + alpha |best - X| cos(2 pi spiral)$. The
        choice is a per-row branch, so this is a ``@cm.precompile``kernel;
        rows are independent, so the outer stream uses `` cm.prange``.

        Args:
            x: current positions ``(pop, ndim)``.
            best: leading-tuna position ``(ndim,)``.
            r1: uniform step draws ``(pop, ndim)``.
            alpha: search weight for this epoch.
            spiral: spiral parameter per tuna ``(pop,)`` in $[-1, 1]$.
            pick: pattern selector per tuna ``(pop,)`` in ``[0, 1]``.

        Returns:
            candidate positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                if pick[i] < 0.5:
                    out[i, j] = x[i, j] + alpha * r1[i, j] * (best[j] - x[i, j])
                else:
                    out[i, j] = best[j] + alpha * abs(best[j] - x[i, j]) * np.cos(
                        2.0 * np.pi * spiral[i]
                    )
        return out

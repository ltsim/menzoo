"""Child Drawing Development Optimization (CDDO) operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector, ScalarFloat

__all__ = ["ChildDrawingDevelopmentOptimizationOperatorMixin"]


@cm.module
class ChildDrawingDevelopmentOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the CDDO family.

        Inheriting this mixin gives a template class the drawing update
        (`draw`), plus every global operator (``uniform``,``bounds``,
    ``clip``,``greedy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

        Attributes:
            RATE_MIN: lower bound $0.1$ of the initial level/skill rates
                (paper).
            RATE_MAX: upper bound $1.0$ of the initial level/skill rates
                (paper).
            GOLDEN_LOW: lower golden-ratio window $1.5$ (paper).
            GOLDEN_HIGH: upper golden-ratio window $2.0$ (paper)."""

    #: Lower bound 0.1 of the initial level/skill rates.
    RATE_MIN: cm.Constant[float, 0.1]
    #: Upper bound 1.0 of the initial level/skill rates.
    RATE_MAX: cm.Constant[float, 1.0]
    #: Lower bound 1.5 of the paper's golden-ratio window.
    GOLDEN_LOW: cm.Constant[float, 1.5]
    #: Upper bound 2.0 of the paper's golden-ratio window.
    GOLDEN_HIGH: cm.Constant[float, 2.0]

    @cm.precompile(parallel=True)
    def draw(
        x: FloatMatrix,
        plocal: FloatMatrix,
        gbest: FloatVector,
        gr: FloatVector,
        r1: FloatMatrix,
        r2: FloatMatrix,
        lr: ScalarFloat,
        sr: ScalarFloat,
    ) -> FloatMatrix:
        """Level/skill-rate drawing update toward local and global best.

                Each child redraws every coordinate as
                $gr + sr * r1 * (plocal - x) + lr * r2 * (gbest - x)$ (the
                paper's low hand-pressure rule). A
        ``@cm.precompile(parallel=True)``kernel: each row is independent
                but carries its own golden-ratio rate `` gr``.

                Args:
                    x: current drawings ``(pop, ndim)``.
                    plocal: personal-best drawing ``(pop, ndim)``.
                    gbest: global-best drawing ``(ndim,)``.
                    gr: golden-ratio rate per child ``(pop,)``.
                    r1: uniform weights toward the personal best ``(pop, ndim)``.
                    r2: uniform weights toward the global best ``(pop, ndim)``.
                    lr: level-rate weight of the global-best term.
                    sr: skill-rate weight of the personal-best term.

                Returns:
                    candidate drawings ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                out[i, j] = (
                    gr[i]
                    + sr * r1[i, j] * (plocal[i, j] - x[i, j])
                    + lr * r2[i, j] * (gbest[j] - x[i, j])
                )
        return out

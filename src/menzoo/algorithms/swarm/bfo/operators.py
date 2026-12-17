"""Bacterial foraging optimization (BFO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector, ScalarFloat

__all__ = ["BacterialForagingOptimizationOperatorMixin"]


@cm.module
class BacterialForagingOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the bacterial foraging optimizers.

        Inheriting this mixin gives a template class the tumble/swim step
        (`bfo_tumble`) and the guided chemotaxis step (`abfo_swim`),
        plus every global operator (``greedy``,``clip``,``score``,``beats``,
    ``uniform``,``bounds``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.precompile(parallel=True)
    def bfo_tumble(
        x: FloatMatrix, direction: FloatMatrix, step: FloatVector
    ) -> FloatMatrix:
        r"""Tumble/swim step $x + C(i)\Delta(i)/||\Delta(i)||$.

        Paper Eq. 3: a bacterium of unit run length swims along its
        normalised direction vector. The row norm couples the dimensions
        of one bacterium but not different bacteria, so this is a
        `@cm.precompile(parallel=True)` kernel over independent rows.

        Args:
            x: current positions `(pop, ndim)`.
            direction: raw tumble directions `(pop, ndim)`.
            step: per-bacterium run length `C(i)`, `(pop,)`.

        Returns:
            candidate positions `(pop, ndim)`."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            norm = 0.0
            for j in range(x.shape[1]):
                norm += direction[i, j] * direction[i, j]
            norm = np.sqrt(norm) + 1e-12
            for j in range(x.shape[1]):
                out[i, j] = x[i, j] + step[i] * direction[i, j] / norm
        return out

    @cm.vectorize
    def abfo_swim(
        x: ScalarFloat, direction: ScalarFloat, step: ScalarFloat
    ) -> ScalarFloat:
        r"""Guided chemotaxis step $x + step \cdot direction$, one gene.

        Adaptive variant: the bacterium swims along an already-normalised
        guided direction (toward `gbest` and `pbest`) with a per-dimension
        fitness-proportional step. Pure per-element arithmetic, so a
        `@cm.vectorize` ufunc.

                Args:
                    x: current coordinate.
                    direction: guided unit direction (same shape).
                    step: per-dimension step length (same shape).

                Returns:
                    one candidate coordinate; call with arrays for a block."""
        return x + step * direction

"""Manta ray foraging optimization (MRFO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector, ScalarFloat

__all__ = ["MantaRayForagingOptimizationOperatorMixin"]


@cm.module
class MantaRayForagingOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every manta ray optimizer.

        Inheriting this mixin gives a template class the foraging move
        (`forage`) plus every global operator (``uniform``,``clip``,
    ``greedy``,``oppose``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        CHAIN_SCALE: factor multiplying the chain-weight draw.
    """

    #: Factor ``2.0`` multiplying the sampled chain weight (Zhao et al.
    #: 2020, chain foraging equation).
    CHAIN_SCALE: cm.Constant[float, 2.0]

    @cm.precompile
    def forage(
        x: FloatMatrix,
        best: FloatVector,
        r: FloatMatrix,
        alpha: ScalarFloat,
        mode: FloatVector,
    ) -> FloatMatrix:
        """Chain/cyclone blend plus somersault around the best.

        For ray ``i`` and dimension ``j``, when $mode[i] < 0.5$ the ray
        chains:

        $X' = X + r * (prev - X) + alpha * (best - X)$,

        where ``prev`` is the previous row (or the best for the first
        ray). Otherwise it somersaults:

        $X' = best + r * (best - X) * alpha - r * (X - best)$.

        A ``@cm.precompile``kernel: the chain step reads the previous row
        (sequential across the population) and the branch depends on the
        per-row mode, so it is not elementwise and cannot be safely
        parallelized.

        Args:
            x: current positions `` (pop, ndim)``.
            best: best position found so far ``(ndim,)``.
            r: random matrix ``(pop, ndim)`` in ``[0, 1]``.
            alpha: chain weight for this epoch (scalar).
            mode: strategy selector per ray ``(pop,)`` in ``[0, 1]``.

        Returns:
            candidate positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                if mode[i] < 0.5:
                    prev = x[i - 1, j] if i > 0 else best[j]
                    out[i, j] = (
                        x[i, j]
                        + r[i, j] * (prev - x[i, j])
                        + alpha * (best[j] - x[i, j])
                    )
                else:
                    out[i, j] = (
                        best[j]
                        + r[i, j] * (best[j] - x[i, j]) * alpha
                        - r[i, j] * (x[i, j] - best[j])
                    )
        return out

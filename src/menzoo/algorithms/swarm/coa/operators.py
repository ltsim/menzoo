"""Coyote Optimization Algorithm (COA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector

__all__ = ["CoyoteOptimizationAlgorithmOperatorMixin"]


@cm.module
class CoyoteOptimizationAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every coyote optimizer variant.

        Inheriting this mixin gives a template class the social-condition
        update (`coa_update`) plus every global operator (``greedy``,
    ``clip``,``bounds``,``uniform``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

        Attributes:
            SCATTER_NOISE: scatter standard deviation of the pup around its
                parents, relative to the box width (Pierezan & Coelho 2018,
                pup breeding).
            PACK_EXCHANGE_RATE: base inter-pack exchange probability
                (Pierezan & Coelho 2018, pack swap)."""

    #: Scatter standard deviation of the pup around its parents, relative
    #: to the box width (Pierezan & Coelho 2018, pup breeding).
    SCATTER_NOISE: cm.Constant[float, 0.01]

    #: Base inter-pack exchange probability (Pierezan & Coelho 2018, pack
    #: swap).
    PACK_EXCHANGE_RATE: cm.Constant[float, 0.005]

    @cm.precompile(parallel=True)
    def coa_update(
        x: FloatMatrix,
        alpha: FloatMatrix,
        tendency: FloatMatrix,
        pick1: FloatMatrix,
        pick2: FloatMatrix,
        r1: FloatVector,
        r2: FloatVector,
    ) -> FloatMatrix:
        """Coyote social-condition update toward alpha and pack tendency.

        For coyote ``i`` the update is
        $x' = x + r1[i] (alpha[i] - pick1[i]) + r2[i] (tendency[i] - pick2[i])$,
        the social-condition rule of Pierezan & Coelho (2018). Rows are
        mutually independent, so it is a ``@cm.precompile(parallel=True)``
        kernel over the pack.

        Args:
            x: current coyote positions ``(pop, ndim)``.
            alpha: per-coyote alpha position ``(pop, ndim)``.
            tendency: per-coyote pack tendency ``(pop, ndim)``.
            pick1: first random companion per coyote ``(pop, ndim)``.
            pick2: second random companion per coyote ``(pop, ndim)``.
            r1: social weights ``(pop,)`` in ``[0, 1]``.
            r2: social weights ``(pop,)`` in ``[0, 1]``.

        Returns:
            candidate positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                out[i, j] = (
                    x[i, j]
                    + r1[i] * (alpha[i, j] - pick1[i, j])
                    + r2[i] * (tendency[i, j] - pick2[i, j])
                )
        return out

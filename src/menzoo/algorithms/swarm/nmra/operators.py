"""Naked mole-rat algorithm (NMRA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector

__all__ = ["NakedMoleRatAlgorithmOperatorMixin"]


@cm.module
class NakedMoleRatAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every naked mole-rat optimizer.

        Inheriting this mixin gives a template class the mating update
        (`mating`) plus every global operator (``uniform``,``clip``,
    ``greedy``,``oppose``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        MATING_SCALE: factor multiplying the sampled mating factor.
    """

    #: Factor ``10.0`` multiplying the sampled mating factor (Salgotra &
    #: Singh 2019, mating-factor equation).
    MATING_SCALE: cm.Constant[float, 10.0]

    @cm.precompile(parallel=True)
    def mating(
        x: FloatMatrix,
        best: FloatVector,
        lam: FloatVector,
        mate: FloatMatrix,
    ) -> FloatMatrix:
        """Mating blend toward the breeder plus a random-mate term.

        For worker ``i`` and dimension ``j``:

        $X' = (1 - lam_i) * X + lam_i * (best - X) + 0.1 * (mate - X)$.

        A ``@cm.precompile(parallel=True)``kernel (`` cm.prange``over the
        colony): rows are independent, but the per-worker `` lambda``
        vector cannot broadcast against the ``(pop, ndim)`` block as an
        elementwise ufunc.

        Args:
            x: current positions ``(pop, ndim)``.
            best: breeding rat (best) position ``(ndim,)``.
            lam: mating factor per worker ``(pop,)`` in ``[0, 1]``.
            mate: random mate per worker ``(pop, ndim)``.

        Returns:
            candidate positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                out[i, j] = (
                    (1.0 - lam[i]) * x[i, j]
                    + lam[i] * (best[j] - x[i, j])
                    + 0.1 * (mate[i, j] - x[i, j])
                )
        return out

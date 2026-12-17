"""Hunger games search (HGS) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector

__all__ = ["HungerGamesSearchOperatorMixin"]


@cm.module
class HungerGamesSearchOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every hunger games optimizer.

        Inheriting this mixin gives a template class the hunger move
        (`hunger`) plus every global operator (``uniform``,``clip``,
    ``greedy``,``oppose``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        HUNGER_SCALE: multiplier of the hungry weight ``2 * hungry + 1``.
        THRESHOLD_DIVISOR: denominator of the hunger threshold
            ``l_factor / 20``.
        VARIATION_SCALE: standard deviation of the Gaussian variation
            term.
        SHRINK_SCALE: multiplier of the shrinking random amplitude.
    """

    #: Multiplier of the hungry fitness weight ``2 * hungry + 1``
    #: (Yang et al. 2021, Eq. 8).
    HUNGER_SCALE: cm.Constant[float, 2.0]

    #: Denominator of the hunger threshold ``l_factor / 20``
    #: (Yang et al. 2021, Eq. 10).
    THRESHOLD_DIVISOR: cm.Constant[float, 20.0]

    #: Standard deviation of the Gaussian variation term
    #: (Yang et al. 2021, Eq. 11).
    VARIATION_SCALE: cm.Constant[float, 0.01]

    #: Multiplier of the shrinking random amplitude in the variation term
    #: (Yang et al. 2021, Eq. 11).
    SHRINK_SCALE: cm.Constant[float, 10.0]

    @cm.precompile(parallel=True)
    def hunger(
        x: FloatMatrix,
        best: FloatVector,
        w1: FloatVector,
        w2: FloatVector,
        e_fac: FloatVector,
        r: FloatMatrix,
        shrink: FloatMatrix,
    ) -> FloatMatrix:
        """Hunger-weighted move toward the best solution.

                For agent ``i`` and dimension ``j``:

                $X' = w1_i * X + e_fac_i * w2_i * (best - X) + shrink * r$.

                Here ``w1``,``w2`` and ``e_fac`` are the per-agent hunger weights
                and ``shrink * r`` is the decaying random variation. A
        ``@cm.precompile(parallel=True)``kernel (`` cm.prange``over the
                population): rows are independent, but the per-agent weight
                vectors cannot broadcast against the `` (pop, ndim)``block as an
                elementwise ufunc.

                Args:
                    x: current positions `` (pop, ndim)``.
                    best: best position found so far ``(ndim,)``.
                    w1: hunger self-weight per agent ``(pop,)``.
                    w2: hunger pull weight per agent ``(pop,)``.
                    e_fac: decaying variation weight per agent ``(pop,)``.
                    r: Gaussian variation margin ``(pop, ndim)``.
                    shrink: shrinking random amplitude ``(pop, ndim)``.

                Returns:
                    candidate positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                out[i, j] = (
                    w1[i] * x[i, j]
                    + e_fac[i] * w2[i] * (best[j] - x[i, j])
                    + shrink[i, j] * r[i, j]
                )
        return out

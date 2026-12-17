"""Grasshopper Optimization Algorithm (GOA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, ScalarFloat

__all__ = ["GrasshopperOptimisationAlgorithmOperatorMixin"]


@cm.module
class GrasshopperOptimisationAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every grasshopper variant.

        Inheriting this mixin gives a template class the social-force
        accumulation (`goa_social`), the force curve
        (`goa_sforce`) plus every global operator (``greedy``,``clip``,
    ``bounds``,``uniform``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

        Attributes:
            DISTANCE_MODULUS: modulus applied to pairwise distances in the
                social-force argument (Saremi et al. 2017, distance
                modulation).
            RANGE_DIVISOR: divisor of the decreasing comfort coefficient that
                scales the random jump (Saremi et al. 2017, random jump)."""

    #: Modulus applied to pairwise distances in the social-force argument
    #: (Saremi et al. 2017, distance modulation).
    DISTANCE_MODULUS: cm.Constant[float, 2.0]

    #: Divisor of the decreasing comfort coefficient that scales the random
    #: jump (Saremi et al. 2017, random jump).
    RANGE_DIVISOR: cm.Constant[float, 2.0]

    @cm.precompile(parallel=True)
    def goa_social(
        dmod: FloatMatrix,
        unit: FloatMatrix,
        strength: FloatMatrix,
    ) -> FloatMatrix:
        """Accumulate pairwise social-force contributions per grasshopper.

        ``S_i = sum_{k != i} strength[i, k] * unit[i n + k] * dmod[i, k]``
                (Saremi et al. 2017, social interaction). Each output row depends
                only on per-row weights and the read-only distance/unit matrices,
                so it is a ``@cm.precompile(parallel=True)``kernel.

                Args:
                    dmod: distance modulation `` (n, n)``.
                    unit: flattened unit direction vectors $(n * n, ndim)$.
                    strength: social-force matrix ``(n, n)``.

                Returns:
                    accumulated social forces ``(n, ndim)``."""
        out = np.zeros((strength.shape[0], unit.shape[1]))
        for i in cm.prange(strength.shape[0]):
            for j in range(unit.shape[1]):
                acc = 0.0
                for k in range(strength.shape[0]):
                    if k != i:
                        acc += (
                            strength[i, k]
                            * unit[i * strength.shape[0] + k, j]
                            * dmod[i, k]
                        )
                out[i, j] = acc
        return out

    @cm.vectorize
    def goa_sforce(dist: ScalarFloat) -> ScalarFloat:
        """Social-force function ``f - exp`` attraction/repulsion curve.

                $s = 0.5 e^{-d / 1.5} - e^{-d}$ (Saremi et al. 2017, the social
                force ``s(r)``). Pure elementwise math, so it is a
        ``@cm.vectorize`` kernel.

                Args:
                    dist: modulated distance.

                Returns:
                    signed social force (repulsion when negative)."""
        f, length = 0.5, 1.5
        return float(f * np.exp(-dist / length) - np.exp(-dist))

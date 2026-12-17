"""Weighted mean of vectors (INFO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["WeightedMeanOfVectorsOperatorMixin"]


@cm.module
class WeightedMeanOfVectorsOperatorMixin(OperatorMixin):
    """Vectorized operators for the weighted mean of vectors.

    Inheriting this mixin gives a template class the vector-combining
    operator (`combine`) and the cosine weights (`weights`),
    plus every global operator (``greedy``,``clip``, ...) from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        ALPHA_SCALE: scale of the step factor $alpha$
        ALPHA_DECAY: decay of the step factor $alpha$
        WEIGHT_MIN: lower bound of the weight draw
        WEIGHT_MAX: upper bound of the weight draw
        MUTATION_SCALE: scale of the mutation kick"""

    #: scale of the step factor $alpha$.
    ALPHA_SCALE: cm.Constant[float, 2.0]
    #: decay of the step factor $alpha$.
    ALPHA_DECAY: cm.Constant[float, 4.0]
    #: lower bound of the weight draw.
    WEIGHT_MIN: cm.Constant[float, 0.1]
    #: upper bound of the weight draw.
    WEIGHT_MAX: cm.Constant[float, 0.5]
    #: scale of the mutation kick.
    MUTATION_SCALE: cm.Constant[float, 0.05]

    @cm.vectorize
    def combine(
        z1: ScalarFloat,
        z2: ScalarFloat,
        mu: ScalarFloat,
        c1: ScalarFloat,
        c2: ScalarFloat,
        cur: ScalarFloat,
    ) -> ScalarFloat:
        """Combine two vectors ``z1``/``z2`` into one gene (Eq. 10).

                With $dz = z1 - z2$ the two update forms are
                $u1 = z1 + mu |dz|$ and $u2 = z2 + mu |dz|$; the first is
                chosen when $c1 < 0.05$ and the incumbent ``cur`` replaces it
                when $c2 < 0.05$. Pure elementwise math, so a
        ``@cm.vectorize``ufunc.

                Args:
                    z1: first candidate gene.
                    z2: second candidate gene.
                    mu: per-gene mixing factor.
                    c1: selector between `` u1``and `` u2``.
                    c2: selector between the update and the incumbent.
                    cur: incumbent gene value.

                Returns:
                    the combined gene value."""
        dz = z1 - z2
        u1 = z1 + mu * abs(dz)
        u2 = z2 + mu * abs(dz)
        x1 = u1 if c1 < 0.05 else u2
        return x1 if c2 < 0.05 else cur

    @staticmethod
    def weights(fa: float, fb: float, fc: float) -> NDArray[np.float64]:
        """Cosine weighted-mean coefficients (Eqs. 4.2-4.4).

        A plain helper (not a kernel): it works on three scalar fitness
        values and returns the three cosine-exponential weights.

        Args:
            fa: first fitness value.
            fb: second fitness value.
            fc: third fitness value.

        Returns:
            the three weights ``(3,)``."""
        omg = max(fa, fb, fc)
        mm = np.array([fa - fb, fa - fc, fb - fc])
        return np.cos(mm + np.pi) * np.exp(-np.abs(mm / omg))

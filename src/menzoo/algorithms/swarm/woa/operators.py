"""Whale optimization algorithm (WOA) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector

__all__ = ["WhaleOptimizationOperatorMixin"]


@cm.module
class WhaleOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every whale optimizer variant.

        Inheriting this mixin gives a template class the bubble-net update
        (`bubble_net`) plus every global operator (``greedy``,
    ``clip``,``oppose``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        CONTROL_A_MAX: control parameter ``a`` at the first epoch.
        ENCIRCLE_SCALE: uniform-draw scale of the ``A``/``C`` coefficients.
        SPIRAL_B: logarithmic-spiral shape constant ``b``.
    """

    #: Control parameter start of the linear decay ``a = 2 - 2t``
    #: (Mirjalili & Lewis 2016, Eq. 8).
    CONTROL_A_MAX: cm.Constant[float, 2.0]

    #: Uniform-draw scale of the encircling coefficients ``A = 2ar - a``
    #: and ``C = 2r`` (Mirjalili & Lewis 2016, Eq. 9).
    ENCIRCLE_SCALE: cm.Constant[float, 2.0]

    #: Shape constant ``b = 1`` of the logarithmic spiral
    #: (Mirjalili & Lewis 2016, Eq. 11).
    SPIRAL_B: cm.Constant[float, 1.0]

    @cm.precompile
    def bubble_net(
        x: FloatMatrix,
        alpha: Annotated[np.ndarray, cm.Array[float, 1]],
        rand_wolf: FloatMatrix,
        a_vec: FloatVector,
        c_vec: FloatVector,
        prob: FloatVector,
        spiral: FloatVector,
    ) -> FloatMatrix:
        """Bubble-net attack: shrinking encircling versus spiral updating.

        For each whale, with probability $prob < 0.5$ it encircles:
        around the best when $|A| < 1$
        ($X' = alpha - A * |C * alpha - X|$), otherwise around a random
        companion. Otherwise it follows the logarithmic spiral
        $X' = D * exp(l) * cos(2 pi l) + alpha$ with $D = |alpha - X|$.
        A ``@cm.precompile``kernel (per-row branches).

        Args:
            x: current positions `` (pop, ndim)``.
            alpha: best position ``(ndim,)``.
            rand_wolf: random companion per whale ``(pop, ndim)``.
            a_vec:``A`` values ``(pop,)`` in $[-a, a]$.
            c_vec:``C`` values ``(pop,)`` in ``[0, 2]``.
            prob: phase choice ``(pop,)`` in ``[0, 1]``.
            spiral: spiral shape ``(pop,)`` in $[-1, 1]$.

        Returns:
            candidate positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        n, d = x.shape[0], x.shape[1]
        for i in range(n):
            for j in range(d):
                if prob[i] < 0.5:
                    if abs(a_vec[i]) < 1.0:
                        dist = abs(c_vec[i] * alpha[j] - x[i, j])
                        out[i, j] = alpha[j] - a_vec[i] * dist
                    else:
                        dist = abs(c_vec[i] * rand_wolf[i, j] - x[i, j])
                        out[i, j] = rand_wolf[i, j] - a_vec[i] * dist
                else:
                    dist = abs(alpha[j] - x[i, j])
                    out[i, j] = (
                        dist * np.exp(spiral[i]) * np.cos(2.0 * np.pi * spiral[i])
                        + alpha[j]
                    )
        return out

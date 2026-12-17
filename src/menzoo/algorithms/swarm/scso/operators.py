"""Sand cat swarm optimization (SCSO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector

__all__ = ["SandCatSwarmOptimizationOperatorMixin"]


@cm.module
class SandCatSwarmOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the sand cat swarm optimization.

        Inheriting this mixin gives a template class the sand-cat pounce
        (`pounce`) plus every global operator (``uniform``,``bounds``,
    ``clip``,``greedy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        VISION_SCALE: scale of the sensitivity range $rg = 2(1 - t)$"""

    #: scale of the sensitivity range $rg = 2(1 - t)$.
    VISION_SCALE: cm.Constant[float, 2.0]

    @cm.precompile(parallel=True)
    def pounce(
        x: FloatMatrix,
        best: FloatVector,
        peer: FloatMatrix,
        r_small: FloatVector,
        r_big: FloatVector,
        u1: FloatMatrix,
        u2: FloatMatrix,
        theta: FloatVector,
    ) -> FloatMatrix:
        """Sand-cat step: cosine attack on the best, else a peer detour.

        For cat ``i`` with ``|R[i]| <= 1``the cat attacks the leader along
        a cosine path, $X' = best - r_small * |u1 * best - X| * cos(theta)$;
        otherwise it searches around a random peer,
        $X' = r_small * (peer - u2 * X)$. The choice is a per-row branch,
        so this is a ``@cm.precompile``kernel; each row is independent, so
        the outer stream is run with `` cm.prange``.

        Args:
            x: current positions ``(pop, ndim)``.
            best: leading cat position ``(ndim,)``.
            peer: random companion per cat ``(pop, ndim)``.
            r_small: scaled hearing draw ``(pop,)``.
            r_big: ranging coefficient ``R`` ``(pop,)``.
            u1: prey-weight matrix ``(pop, ndim)``.
            u2: peer-weight matrix ``(pop, ndim)``.
            theta: attack angle ``(pop,)`` in ``[0, 2 pi]``.

        Returns:
            candidate positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                if abs(r_big[i]) <= 1.0:
                    d = abs(u1[i, j] * best[j] - x[i, j])
                    out[i, j] = best[j] - r_small[i] * d * np.cos(theta[i])
                else:
                    out[i, j] = r_small[i] * (peer[i, j] - u2[i, j] * x[i, j])
        return out

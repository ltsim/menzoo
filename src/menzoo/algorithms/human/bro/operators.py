"""Battle Royale Optimization (BRO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector

__all__ = ["BattleRoyaleOptimizationOperatorMixin"]


@cm.module
class BattleRoyaleOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the battle royale family.

        Inheriting this mixin gives a template class the winner shove
        (`shove`), the loser evasion (`evade`) and the nearest-rival
        lookup (`nearest`), plus every global operator (``uniform``,
    ``bounds``,``clip``,``greedy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.precompile(parallel=True)
    def shove(
        x: FloatMatrix,
        gbest: FloatVector,
        gauss: FloatVector,
    ) -> FloatMatrix:
        """Winner shove toward the global best (developed BRO rule).

        Each winner moves by
        $x' = x + N_i (x + gbest) / 2$ where ``N_i`` is a standard normal
        per agent. A ``@cm.precompile(parallel=True)``kernel: each row is
        independent.

        Args:
            x: current positions `` (pop, ndim)``.
            gbest: global-best position ``(ndim,)``.
            gauss: standard normal draws per agent ``(pop,)``.

        Returns:
            shoved positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                out[i, j] = x[i, j] + gauss[i] * (x[i, j] + gbest[j]) / 2.0
        return out

    @cm.precompile(parallel=True)
    def evade(
        x: FloatMatrix,
        gbest: FloatMatrix,
        uni: FloatVector,
    ) -> FloatMatrix:
        """Loser evasion around ``max(x, gbest)`` (developed BRO rule).

                With $hi = max(x, gbest)$ and $lo = min(x, gbest)$ the evasion is
                $x' = u_i (hi - lo) + hi$ for a uniform ``u_i`` per agent. A
        ``@cm.precompile(parallel=True)``kernel: each row is independent.

                Args:
                    x: current positions `` (pop, ndim)``.
                    gbest: coarse best tiled per agent ``(pop, ndim)``.
                    uni: uniform draws per agent ``(pop,)``.

                Returns:
                    evaded positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                mx = max(gbest[i, j], x[i, j])
                mn = min(gbest[i, j], x[i, j])
                out[i, j] = uni[i] * (mx - mn) + mx
        return out

    @staticmethod
    def nearest(x: FloatMatrix, i: int) -> int:
        """Return the index of the rival nearest to agent ``i``.

        The partner is the closest other agent in squared Euclidean
        distance (paper pair-selection rule). A plain deterministic helper
        (not a kernel): it indexes the whole population.

        Args:
            x: current positions ``(pop, ndim)``.
            i: index of the agent whose rival is sought.

        Returns:
            index of the nearest other agent."""
        d = np.sum((x - x[i]) ** 2, axis=1)
        d[i] = np.inf
        m = float(np.min(d))
        return int(np.where(d == m)[0][0])

"""Chaos game optimization (CGO) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector

__all__ = ["ChaosGameOptimizationOperatorMixin"]


@cm.module
class ChaosGameOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators for chaos game optimization.

        Inheriting this mixin gives a template class the four-seed chaos-game
        generator (`chaos_seeds`) and the chunked evaluator
        (`evaluate`), plus every global operator (``greedy``,
    ``clip``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.precompile
    def chaos_seeds(
        xi: FloatVector,
        gbest: FloatVector,
        mg: FloatVector,
        alphas: Annotated[np.ndarray, cm.Array[float, 1]],
        beta: Annotated[np.ndarray, cm.Array[float, 1]],
        gama: Annotated[np.ndarray, cm.Array[float, 1]],
        mut: FloatVector,
    ) -> FloatMatrix:
        """Build the four chaos-game seeds of a single agent.

                Seed 0 moves towards the best solution,
                $xi + a0 (b0 * gbest - g0 * mg)$; seed 1 towards ``xi``,
                $gbest + a1 (b1 * xi - g1 * mg)$; seed 2 towards ``mg``,
                $mg + a2 (b2 * xi - g2 * gbest)$; seed 3 applies the mutation,
        ``xi + mut`` (Eqs. 3-5 plus mutation). A ``@cm.precompile``
                kernel kept per agent because the result carries an extra
                four-seed axis that a row-axis ``@cm.reduce``cannot express.

                Args:
                    xi: one agent position `` (ndim,)``.
                    gbest: current best solution ``(ndim,)``.
                    mg: mean of three random companions ``(ndim,)``.
                    alphas: three scale draws ``(3,)``.
                    beta: three binary selectors ``(3,)``.
                    gama: three binary selectors ``(3,)``.
                    mut: per-dimension mutation ``(ndim,)``.

                Returns:
                    the four seed positions ``(4, ndim)``."""
        d = xi.shape[0]
        out = np.empty((4, d))
        for j in range(d):
            out[0, j] = xi[j] + alphas[0] * (beta[0] * gbest[j] - gama[0] * mg[j])
            out[1, j] = gbest[j] + alphas[1] * (beta[1] * xi[j] - gama[1] * mg[j])
            out[2, j] = mg[j] + alphas[2] * (beta[2] * xi[j] - gama[2] * gbest[j])
            out[3, j] = xi[j] + mut[j]
        return out

    @staticmethod
    def evaluate(
        buff: cm.KernelBuffer, candidates: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Score an arbitrary row block in population-sized chunks.

        A plain helper (not a kernel): ``self.score`` runs batch by batch.

        Args:
            buff: the live kernel buffer (``ctx.buff``).
            candidates:``(m, ndim)`` block of positions.

        Returns:
            fitness array of shape ``(m,)``."""
        candidates = np.asarray(candidates, dtype=float)
        n = cm.PopulationSwarm(buff).size
        fits = np.empty(candidates.shape[0], dtype=float)
        for s in range(0, candidates.shape[0], n):
            chunk = candidates[s : s + n]
            m = chunk.shape[0]
            fits[s : s + m] = np.asarray(OperatorMixin.score(buff, chunk))
        return fits

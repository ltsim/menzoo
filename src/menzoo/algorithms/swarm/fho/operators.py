"""Fire Hawk Optimization (FHO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector

__all__ = ["FireHawkOptimizationOperatorMixin"]


@cm.module
class FireHawkOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every fire-hawk variant.

    Inheriting this mixin gives a template class the hawk hunt
    (`fho_hawk`) and prey escape (`fho_prey`) operators plus
    every global operator (``greedy``,``clip``,``bounds``,``uniform``,
    ...) from [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.precompile(parallel=True)
    def fho_hawk(
        fh: FloatMatrix,
        gbest: FloatVector,
        other: FloatMatrix,
        r1: FloatVector,
        r2: FloatVector,
    ) -> FloatMatrix:
        """Fire-hawk update toward the global best and away from a peer.

                $fh' = fh + r1 * gbest - r2 * other$ (Azizi et al. 2022,
                fire-hawk position update). Rows are independent, so it is a
        ``@cm.precompile(parallel=True)``kernel.

                Args:
                    fh: fire-hawk positions `` (n_hawks, ndim)``.
                    gbest: global best position ``(ndim,)``.
                    other: peer fire-hawk per hawk ``(n_hawks, ndim)``.
                    r1: uniform draws ``(n_hawks,)`` in ``[0, 1]``.
                    r2: uniform draws ``(n_hawks,)`` in ``[0, 1]``.

                Returns:
                    candidate hawk positions ``(n_hawks, ndim)``."""
        out = np.empty_like(fh)
        for i in cm.prange(fh.shape[0]):
            for j in range(fh.shape[1]):
                out[i, j] = fh[i, j] + r1[i] * gbest[j] - r2[i] * other[i, j]
        return out

    @cm.precompile(parallel=True)
    def fho_prey(
        pr: FloatMatrix,
        fh: FloatMatrix,
        spl: FloatMatrix,
        spg: FloatVector,
        r3: FloatVector,
        r4: FloatVector,
        r5: FloatVector,
        r6: FloatVector,
    ) -> FloatMatrix:
        """Prey update inside its territory plus escape toward safe places.

                $inside = pr + r3 fh - r4 spl$ and then
                $pr' = inside + r5 fh - r6 spg$ (Azizi et al. 2022, prey
                movement). Rows are independent, so it is a
        ``@cm.precompile(parallel=True)``kernel.

                Args:
                    pr: prey positions `` (n_prey, ndim)``.
                    fh: territory hawk per prey ``(n_prey, ndim)``.
                    spl: local safe place per prey ``(n_prey, ndim)``.
                    spg: global safe place ``(ndim,)``.
                    r3: uniform draws ``(n_prey,)``.
                    r4: uniform draws ``(n_prey,)``.
                    r5: uniform draws ``(n_prey,)``.
                    r6: uniform draws ``(n_prey,)``.

                Returns:
                    candidate prey positions ``(n_prey, ndim)``."""
        out = np.empty_like(pr)
        for i in cm.prange(pr.shape[0]):
            for j in range(pr.shape[1]):
                inside = pr[i, j] + r3[i] * fh[i, j] - r4[i] * spl[i, j]
                out[i, j] = inside + r5[i] * fh[i, j] - r6[i] * spg[j]
        return out

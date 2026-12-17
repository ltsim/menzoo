"""Honey badger algorithm (HBA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector, ScalarFloat

__all__ = ["HoneyBadgerAlgorithmOperatorMixin"]


@cm.module
class HoneyBadgerAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every honey badger optimizer.

        Inheriting this mixin gives a template class the badger update
        (`dig`) plus every global operator (``uniform``,``clip``,
    ``greedy``,``oppose``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        INTENSITY_SCALE: smell-intensity normalisation factor ``4`` in
            ``4 pi / (4 pi d^2)``.
    """

    #: Normalisation factor ``4`` of the smell-intensity formula
    #: ``I = r * 4 pi / (4 pi d^2 + eps)`` (Hashim et al. 2022, Eq. 4).
    INTENSITY_SCALE: cm.Constant[float, 4.0]

    @cm.precompile(parallel=True)
    def dig(
        x: FloatMatrix,
        best: FloatVector,
        intensity: FloatVector,
        alpha: ScalarFloat,
        beta: ScalarFloat,
        r1: FloatMatrix,
        r2: FloatMatrix,
        mode: FloatVector,
    ) -> FloatMatrix:
        """Digging-versus-honey badger position update.

        For badger ``i`` and dimension ``j`` the update is the paper's
        two-phase rule. When $mode[i] < 0.5$ it digs:

        $X' = best + beta * intensity_i * best + r1 * alpha * (best - X)$,

        otherwise it follows the honey guide:

        $X' = best + r2 * alpha * (best - X)$.

        A ``@cm.precompile(parallel=True)``kernel: every badger row is
        independent (`` cm.prange``over the population), but the phase
        branch and the per-badger intensity prevent a pure elementwise
        ufunc.

        Args:
            x: current positions `` (pop, ndim)``.
            best: best position found so far ``(ndim,)``.
            intensity: prey smell intensity per badger ``(pop,)``.
            alpha: density factor for this epoch (scalar).
            beta: digging-ability coefficient (scalar).
            r1: first random matrix ``(pop, ndim)`` in $[-1, 1]$.
            r2: second random matrix ``(pop, ndim)`` in $[-1, 1]$.
            mode: phase selector per badger ``(pop,)`` in ``[0, 1]``.

        Returns:
            candidate positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                if mode[i] < 0.5:
                    out[i, j] = (
                        best[j]
                        + beta * intensity[i] * best[j]
                        + r1[i, j] * alpha * (best[j] - x[i, j])
                    )
                else:
                    out[i, j] = best[j] + r2[i, j] * alpha * (best[j] - x[i, j])
        return out

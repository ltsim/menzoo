"""Moth search algorithm (MSA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector, ScalarFloat

__all__ = ["MothSearchAlgorithmOperatorMixin"]


@cm.module
class MothSearchAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every moth search optimizer.

        Inheriting this mixin gives a template class the phototaxis update
        (`phototaxis`) plus every global operator (``uniform``,
    ``clip``,``greedy``,``levy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.precompile(parallel=True)
    def phototaxis(
        x: FloatMatrix,
        best: FloatVector,
        levy: FloatMatrix,
        golden: ScalarFloat,
        mode: FloatVector,
    ) -> FloatMatrix:
        """Levy phototaxis versus straight flight toward the light.

        For moth ``i`` and dimension ``j``, when $mode[i] < 0.5$ it
        performs Levy phototaxis

        $X' = X + levy * (best - X) * golden$,

        otherwise it flies straight

        $X' = X + (best - X) * golden / 2$.

        A ``@cm.precompile(parallel=True)``kernel (`` cm.prange``over the
        population): rows are independent, but the per-moth mode branch
        cannot be expressed as a single elementwise ufunc.

        Args:
            x: current positions `` (pop, ndim)``.
            best: light source (best) position ``(ndim,)``.
            levy: Mantegna Levy steps ``(pop, ndim)``.
            golden: golden-ratio move factor (scalar).
            mode: phototaxis selector per moth ``(pop,)`` in ``[0, 1]``.

        Returns:
            candidate positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                if mode[i] < 0.5:
                    out[i, j] = x[i, j] + levy[i, j] * (best[j] - x[i, j]) * golden
                else:
                    out[i, j] = x[i, j] + (best[j] - x[i, j]) * 0.5 * golden
        return out

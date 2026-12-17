"""Firefly Algorithm (FFA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector, ScalarFloat

__all__ = ["FireflyAlgorithmOperatorMixin"]


@cm.module
class FireflyAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every firefly variant.

        Inheriting this mixin gives a template class the firefly step
        (`ffa_attract`) plus every global operator (``score``,
    ``beats``,``clip``,``bounds``,``uniform``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.precompile
    def ffa_attract(
        ax: FloatVector,
        xb: FloatVector,
        umat: FloatMatrix,
        mut: FloatVector,
        alpha: ScalarFloat,
        beta: ScalarFloat,
    ) -> FloatVector:
        """Lukasik firefly step: random-matrix attraction plus mutation.

        $a' = a + alpha * mut + beta * sum_k (xb[k] - a[k]) umat[k, j]$
        (Lukasik & Zak 2009). A ``@cm.precompile``kernel: the attraction
        term is a cross-element sum, so it is not elementwise.

        Args:
            ax: current firefly position `` (ndim,)``.
            xb: brighter companion position ``(ndim,)``.
            umat: uniform random matrix ``(ndim, ndim)``.
            mut: random mutation vector ``(ndim,)``.
            alpha: perturbation strength.
            beta: attractiveness.

        Returns:
            candidate position ``(ndim,)``."""
        out = np.empty_like(ax)
        for j in range(ax.shape[0]):
            pull = 0.0
            for k in range(ax.shape[0]):
                pull += (xb[k] - ax[k]) * umat[k, j]
            out[j] = ax[j] + alpha * mut[j] + beta * pull
        return out

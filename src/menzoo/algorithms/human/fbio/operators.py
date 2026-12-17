"""Forensic-Based Investigation Optimization (FBIO) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector, ScalarFloat

__all__ = ["ForensicBasedInvestigationOptimizationOperatorMixin"]


@cm.module
class ForensicBasedInvestigationOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the FBIO family.

    Inheriting this mixin gives a template class the pursuit blend
    (`suspect`) and the directed chase (`chase`), plus every
    global operator (``uniform``,``bounds``,``clip``,``greedy``, ...)
    from [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        PERTURBATION_CENTER: centre $1/2$ of the single-dimension probe
            draw (paper Equation 5).
        PERTURBATION_SPAN: span $2$ that maps the unit draw to
            $(-1, 1)$ (paper Equation 5).
        KEEP_PROBABILITY: coin $1/2$ that keeps a probed coordinate
            (developed A2 rule)."""

    #: Centre 1/2 of the paper's single-dimension probe draw.
    PERTURBATION_CENTER: cm.Constant[float, 0.5]
    #: Span 2 that maps the unit probe draw to (-1, 1).
    PERTURBATION_SPAN: cm.Constant[float, 2.0]
    #: Coin 1/2 that keeps a probed coordinate in the developed A2 rule.
    KEEP_PROBABILITY: cm.Constant[float, 0.5]

    @cm.vectorize
    def suspect(
        x: ScalarFloat, gbest: ScalarFloat, r1: ScalarFloat, r2: ScalarFloat
    ) -> ScalarFloat:
        """Pursuit-team blend $r1 * x + r2 * (gbest - x)$ (Equation 6).

                The pursuit team blends every suspect with the best lead. The rule
                is elementwise, so a ``@cm.vectorize``kernel suffices:`` r1``and
        `` r2``are full blocks and `` gbest``broadcasts over rows.

                Args:
                    x: suspect coordinate.
                    gbest: best-lead coordinate.
                    r1: uniform weight on the suspect.
                    r2: uniform weight on the best lead.

                Returns:
                    one blended coordinate."""
        return r1 * x + r2 * (gbest - x)

    @cm.precompile(parallel=True)
    def chase(
        x: FloatMatrix,
        other: FloatMatrix,
        gbest: FloatVector,
        r1: FloatMatrix,
        r2: FloatVector,
        better: Annotated[np.ndarray, cm.Array[np.int64, 1]],
    ) -> FloatMatrix:
        """Directed chase toward an inferior or away from a superior peer.

        When suspect `` i``is the fitter one (`` better[i] == 1``) it chases:
        $x' = x + r1 (other - x) + r2 (gbest - other)$ (Equation 7);
        otherwise it flees: $x' = x + r1 (x - other) + r2 (gbest - x)$
        (Equation 8). A ``@cm.precompile(parallel=True)``kernel: each row
        is independent and the branch is fixed per row.

        Args:
            x: current suspects `` (pop, ndim)``.
            other: paired peer suspect per row ``(pop, ndim)``.
            gbest: best lead ``(ndim,)``.
            r1: uniform weights toward/away from the peer ``(pop, ndim)``.
            r2: uniform weight toward the best lead per row ``(pop,)``.
            better:``1`` when the row beats its peer else ``0`` ``(pop,)``.

        Returns:
            candidate suspects ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                if better[i] == 1:
                    out[i, j] = (
                        x[i, j]
                        + r1[i, j] * (other[i, j] - x[i, j])
                        + r2[i] * (gbest[j] - other[i, j])
                    )
                else:
                    out[i, j] = (
                        x[i, j]
                        + r1[i, j] * (x[i, j] - other[i, j])
                        + r2[i] * (gbest[j] - x[i, j])
                    )
        return out

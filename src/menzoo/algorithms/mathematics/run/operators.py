"""Runge Kutta optimizer (RUN) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["RungeKuttaOptimizerOperatorMixin"]


@cm.module
class RungeKuttaOptimizerOperatorMixin(OperatorMixin):
    """Vectorized operators for the Runge Kutta optimizer.

        Inheriting this mixin gives a template class the RK4 slope blend
        (`slope_blend`) and the search-mechanism step
        (`search_step`), plus every global operator (``greedy``,
    ``clip``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        DECAY_RATE: decay rate of the step factor $alpha$
        GAIN: gain of the fast-decay factor
        FAST_DECAY: decay rate of the fast factor
        ENHANCED_DECAY: decay of the enhanced-solution probability"""

    #: decay rate of the step factor $alpha$.
    DECAY_RATE: cm.Constant[float, 4.0]
    #: gain of the fast-decay factor.
    GAIN: cm.Constant[float, 20.0]
    #: decay rate of the fast factor.
    FAST_DECAY: cm.Constant[float, 12.0]
    #: decay of the enhanced-solution probability.
    ENHANCED_DECAY: cm.Constant[float, 5.0]

    @cm.vectorize
    def slope_blend(
        k1: ScalarFloat, k2: ScalarFloat, k3: ScalarFloat, k4: ScalarFloat
    ) -> ScalarFloat:
        """Blend one RK4 slope quartet: $(k1 + 2 k2 + 2 k3 + k4) / 6$.

        Pure elementwise math, so a ``@cm.vectorize``ufunc.

        Args:
            k1: first Runge-Kutta slope.
            k2: second Runge-Kutta slope.
            k3: third Runge-Kutta slope.
            k4: fourth Runge-Kutta slope.

        Returns:
            the blended slope value."""
        return (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

    @cm.reduce
    def search_step(
        xc: Annotated[np.ndarray, cm.Array[float, "n"]],
        xm: Annotated[np.ndarray, cm.Array[float, "n"]],
        xa: Annotated[np.ndarray, cm.Array[float, "n"]],
        xb: Annotated[np.ndarray, cm.Array[float, "n"]],
        sm: Annotated[np.ndarray, cm.Array[float, "n"]],
        sf: Annotated[np.ndarray, cm.Array[float, "n"]],
        g: Annotated[np.ndarray, cm.Array[float, "n"]],
        r: Annotated[np.ndarray, cm.Array[float, "n"]],
        mu: Annotated[np.ndarray, cm.Array[float, "n"]],
        pick: Annotated[np.ndarray, cm.Array[float, "n"]],
        out: Annotated[np.ndarray, cm.Array[float, "n"]],
    ) -> None:
        """Apply the RUN search mechanism to one row (Eq. 18).

        When $pick < 0.5$ the row advances as
        $xc + r sf g xc + sf sm + mu (xm - xc)$; otherwise it uses
        $xm + r sf g xm + sf sm + mu (xa - xb)$. A ``@cm.reduce``
        generalized ufunc over the row axis with ``(n)`` core dimensions:
        the per-row scalars ``sf``/``g``/``pick`` are broadcast to full
        rows by the caller and numba allocates the output.

        Args:
            xc: first search position ``(pop, ndim)``.
            xm: best-oriented search position ``(pop, ndim)``.
            xa: first triplet position ``(pop, ndim)``.
            xb: second triplet position ``(pop, ndim)``.
            sm: blended Runge-Kutta slope ``(pop, ndim)``.
            sf: per-row step factor broadcast to ``(pop, ndim)``.
            g: per-row direction factor broadcast to ``(pop, ndim)``.
            r: per-gene random factor ``(pop, ndim)``.
            mu: per-gene interpolation factor ``(pop, ndim)``.
            pick: per-row branch selector broadcast to ``(pop, ndim)``.
            out: output row written by numba (omit to auto-allocate).

        Returns:
            the updated matrix (same shape as ``xc``)."""
        for j in range(xc.shape[0]):
            if pick[j] < 0.5:
                out[j] = (
                    xc[j]
                    + r[j] * sf[j] * g[j] * xc[j]
                    + sf[j] * sm[j]
                    + mu[j] * (xm[j] - xc[j])
                )
            else:
                out[j] = (
                    xm[j]
                    + r[j] * sf[j] * g[j] * xm[j]
                    + sf[j] * sm[j]
                    + mu[j] * (xa[j] - xb[j])
                )

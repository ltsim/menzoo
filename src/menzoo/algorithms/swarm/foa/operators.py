"""Fruit-fly Optimization Algorithm (FOA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector, ScalarFloat

__all__ = ["FruitFlyOptimizationAlgorithmOperatorMixin"]


@cm.module
class FruitFlyOptimizationAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every fruit-fly variant.

    Inheriting this mixin gives a template class the osphresis step
    (`foa_smell`), the whale-style update (`foa_whale`), the
    wrap-around mapping (`norm_adjacent`) plus every global operator
    (``greedy``,``clip``,``bounds``,``uniform``, ...) from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        CONTROL_SCALE: whale encircling control bound, the ``2`` in
            $a = 2 - 2t/T$ (Fan et al. 2020, whale-hunting control)."""

    #: Whale encircling control bound, the ``2`` in $a = 2 - 2t/T$
    #: (Fan et al. 2020, whale-hunting control).
    CONTROL_SCALE: cm.Constant[float, 2.0]

    @cm.vectorize
    def foa_smell(x: ScalarFloat, jitter: ScalarFloat) -> ScalarFloat:
        """Osphresis search: each fly smells around its current position.

        $x' = x + jitter$ (Pan 2012, smell step). Pure elementwise math,
        so it is a ``@cm.vectorize``kernel.

        Args:
            x: current coordinate.
            jitter: smell displacement.

        Returns:
            one smelled coordinate."""
        return x + jitter

    @cm.precompile(parallel=True)
    def foa_whale(
        x: FloatMatrix,
        gbest: FloatVector,
        xref: FloatMatrix,
        a: FloatVector,
        c: FloatVector,
        prob: FloatVector,
        spiral: FloatVector,
    ) -> FloatMatrix:
        """Whale-style fruit-fly update: encircle/search or spiral attack.

                With probability $prob < 0.5$ the fly encircles around the best
                when $|a| < 1$ else around `` xref``; otherwise it follows a
                logarithmic spiral around the best (the whale-hunting dynamics of
                Fan et al. 2020). Rows are independent, so it is a
        ``@cm.precompile(parallel=True)``kernel.

                Args:
                    x: current positions `` (pop, ndim)``.
                    gbest: best smell position ``(ndim,)``.
                    xref: random reference per fly ``(pop, ndim)``.
                    a:``A`` values ``(pop,)`` in $[-a_lin, a_lin]$.
                    c:``C`` values ``(pop,)`` in ``[0, 2]``.
                    prob: phase choice ``(pop,)`` in ``[0, 1]``.
                    spiral: spiral shape ``(pop,)`` in $[-1, 1]$.

                Returns:
                    candidate positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                if prob[i] < 0.5:
                    if abs(a[i]) < 1.0:
                        d = abs(c[i] * gbest[j] - x[i, j])
                        out[i, j] = gbest[j] - a[i] * d
                    else:
                        d = abs(c[i] * xref[i, j] - x[i, j])
                        out[i, j] = xref[i, j] - a[i] * d
                else:
                    d = abs(gbest[j] - x[i, j])
                    out[i, j] = (
                        d * np.exp(spiral[i]) * np.cos(2.0 * np.pi * spiral[i])
                        + gbest[j]
                    )
        return out

    @staticmethod
    def norm_adjacent(
        v: NDArray[np.float64], low: NDArray[np.float64], high: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Normalize consecutive-adjacent smell values into the box.

        $v' = low + |v - low| mod (high - low)$. A plain helper operating
        on whole arrays with numpy; not a kernel.

        Args:
            v: smell coordinates (any shape broadcastable to bounds).
            low: per-dimension lower bounds ``(ndim,)``.
            high: per-dimension upper bounds ``(ndim,)``.

        Returns:
            wrapped coordinates."""
        span = high - low
        return np.asarray(low + np.abs(v - low) % span)

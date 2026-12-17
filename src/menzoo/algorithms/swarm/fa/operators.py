"""Fireworks Algorithm (FA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector

__all__ = ["FireworksAlgorithmOperatorMixin"]


@cm.module
class FireworksAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every fireworks variant.

        Inheriting this mixin gives a template class the explosion step
        (`fa_explode`), the wrap-around mapping (`modulo_clip`)
        plus every global operator (``beats``,``greedy``,``score``,
    ``clip``,``bounds``,``uniform``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

        Attributes:
            GAUSSIAN_AMPLITUDE: spread of the Gaussian mutation sparks,
                relative to the box width (Tan & Zhu 2010, Gaussian sparks)."""

    #: Spread of the Gaussian mutation sparks, relative to the box width
    #: (Tan & Zhu 2010, Gaussian mutation sparks).
    GAUSSIAN_AMPLITUDE: cm.Constant[float, 0.1]

    @cm.precompile(parallel=True)
    def fa_explode(
        x: FloatMatrix,
        amp: FloatVector,
        picks: FloatMatrix,
        uni: FloatMatrix,
    ) -> FloatMatrix:
        """Explosion sparks: displace picked dimensions by ``amp * uniform``.

        $x' = x + amp * uni * picks$ (Tan & Zhu 2010, explosion-spark
        generation), where ``picks`` marks the ``z`` chosen dimensions.
        Rows are independent, so it is a ``@cm.precompile(parallel=True)``
        kernel.

        Args:
            x: firework positions ``(pop, ndim)``.
            amp: per-firework explosion amplitudes ``(pop,)``.
            picks: dimension masks ``(pop, ndim)`` in ``{0, 1}``.
            uni: uniform draws ``(pop, ndim)`` in $[-1, 1]$.

        Returns:
            spark positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                out[i, j] = x[i, j] + amp[i] * uni[i, j] * picks[i, j]
        return out

    @staticmethod
    def modulo_clip(
        v: NDArray[np.float64], low: NDArray[np.float64], high: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Wrap out-of-box sparks back into the box (mealpy mapping rule).

        $v' = low + |v - low| mod (high - low)$. A plain helper operating
        on whole arrays with numpy; not a kernel.

        Args:
            v: spark coordinates (any shape broadcastable to bounds).
            low: per-dimension lower bounds ``(ndim,)``.
            high: per-dimension upper bounds ``(ndim,)``.

        Returns:
            wrapped coordinates."""
        span = high - low
        return np.asarray(low + np.abs(v - low) % span)

"""Culture Algorithm (CA) operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin

__all__ = ["CultureAlgorithmOperatorMixin"]


@cm.module
class CultureAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators used by the culture algorithm.

        Inheriting this mixin gives a template class the belief-space sampler
        (`spawn`), plus every global operator (``uniform``,``score``,
    ``bounds``,``clip``,``greedy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.reduce
    def spawn(
        low: Annotated[np.ndarray, cm.Array[float, "n"]],
        high: Annotated[np.ndarray, cm.Array[float, "n"]],
        rand: Annotated[np.ndarray, cm.Array[float, "n"]],
        out: Annotated[np.ndarray, cm.Array[float, "n"]],
    ) -> None:
        """Sample offspring uniformly inside the belief-space box.

                Every gene is $x' = low + r (high - low)$ (paper belief-space
                influence). A ``@cm.reduce``generalized ufunc over the row axis:
                the per-dimension belief bounds `` (ndim,)``broadcast against the
        `` (pop, ndim)`` random block, exactly like
                [`clip`][menzoo.operators.clip].

                Args:
                    low: belief-space lower bounds ``(ndim,)``.
                    high: belief-space upper bounds ``(ndim,)``.
                    rand: uniform draws ``(pop, ndim)``.
                    out: output row written by numba (omit to auto-allocate).

                Returns:
                    offspring matrix (same shape as ``rand``)."""
        for i in range(rand.shape[0]):
            out[i] = low[i] + rand[i] * (high[i] - low[i])

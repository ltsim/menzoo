"""Cuckoo Search Algorithm (CSA) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector

__all__ = ["CuckooSearchAlgorithmOperatorMixin"]


@cm.module
class CuckooSearchAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every cuckoo search variant.

        Inheriting this mixin gives a template class the Levy cuckoo step
        (`csa_levy`) plus every global operator (``levy``,``greedy``,
    ``clip``,``bounds``,``uniform``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.precompile(parallel=True)
    def csa_levy(
        x: FloatMatrix,
        gbest: Annotated[np.ndarray, cm.Array[float, 1]],
        steps: FloatMatrix,
        sign: FloatVector,
        scale: Annotated[float, cm.Scalar[float]],
    ) -> FloatMatrix:
        """Levy-flight cuckoo step of ``x`` around the best nest ``gbest``.

        Each cuckoo moves as
        $x' = x + s * sign[i] * steps[i] * (x - gbest)$, where ``steps``
        is a Mantegna Levy sample and ``s`` the shrinking scale. Rows are
        independent, so it is a ``@cm.precompile(parallel=True)``kernel.

        Args:
            x: current nests `` (pop, ndim)``.
            gbest: best nest found so far ``(ndim,)``.
            steps: Levy step samples ``(pop, ndim)``.
            sign: step signs ``(pop,)`` in ${-1, +1}$.
            scale: shrinking step scale for this epoch.

        Returns:
            candidate nests ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                out[i, j] = x[i, j] + scale * sign[i] * steps[i, j] * (
                    x[i, j] - gbest[j]
                )
        return out

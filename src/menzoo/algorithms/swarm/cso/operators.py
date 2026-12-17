"""Cat Swarm Optimization (CSO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector

__all__ = ["CatSwarmOptimizationOperatorMixin"]


@cm.module
class CatSwarmOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every cat swarm variant.

        Inheriting this mixin gives a template class the tracing step
        (`cso_trace`) plus every global operator (``score``,``greedy``,
    ``clip``,``bounds``,``uniform``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.precompile(parallel=True)
    def cso_trace(
        x: FloatMatrix,
        vel: FloatMatrix,
        gbest: FloatVector,
        w: FloatVector,
        c1: FloatVector,
        r: FloatVector,
    ) -> FloatMatrix:
        """Tracing-mode step: inertia plus attraction toward ``gbest``.

                Each tracing cat moves as
                $x' = x + w[i] vel[i] + r[i] c1[i] (gbest - x)$, the velocity
                rule of Chu et al. (2006). Rows are independent, so it is a
        ``@cm.precompile(parallel=True)``kernel.

                Args:
                    x: current cat positions `` (pop, ndim)``.
                    vel: current velocities ``(pop, ndim)``.
                    gbest: best cat position ``(ndim,)``.
                    w: inertia weights ``(pop,)``.
                    c1: acceleration coefficients ``(pop,)``.
                    r: uniform draws ``(pop,)`` in ``[0, 1]``.

                Returns:
                    candidate positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                out[i, j] = (
                    x[i, j] + w[i] * vel[i, j] + r[i] * c1[i] * (gbest[j] - x[i, j])
                )
        return out

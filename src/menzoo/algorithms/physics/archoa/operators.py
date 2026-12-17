"""Archimedes optimization algorithm (ArchOA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector, ScalarFloat

__all__ = ["ArchimedesOptimizationOperatorMixin"]


@cm.module
class ArchimedesOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every Archimedes optimizer variant.

    Inheriting this mixin gives a template class the Archimedean
    position update (`displace`) plus every global operator
    (``uniform``,``clip``,``greedy``, ...) from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        INITIAL_ACCELERATION: starting acceleration of every object (paper Eq. 11)."""

    #: Starting acceleration assigned to every object (paper Eq. 11).
    INITIAL_ACCELERATION: cm.Constant[float, 0.9]

    @cm.precompile(parallel=True)
    def displace(
        x: FloatMatrix,
        gbest: FloatVector,
        acc: FloatVector,
        partner: FloatMatrix,
        rand_u: FloatMatrix,
        rand_s: FloatVector,
        tf: ScalarFloat,
        ddf: ScalarFloat,
        c1: ScalarFloat,
        c2: ScalarFloat,
        c3: ScalarFloat,
        c4: ScalarFloat,
    ) -> FloatMatrix:
        """Archimedean position update: collision versus escape phase.

                For object ``i`` and dimension ``j``, collision (paper Eq. 13)
                when ``TF <= 0.5`` is
                $X' = X + C1 r_u Acc DDF (P - X)$; otherwise the escape phase
                (paper Eq. 14) is
                $X' = X_best + F C2 r_s Acc DDF (C3 TF X_best - X)$ with
                $F = +1$ if ``2 r_s - C4 <= 0.5`` and $-1$ otherwise. A
        ``@cm.precompile(parallel=True)``kernel over the population
                (each row reads only its own `` acc``/``r_s``/``partner``).

                Args:
                    x: current positions ``(pop, ndim)``.
                    gbest: global best position ``(ndim,)``.
                    acc: per-object acceleration ``(pop,)``.
                    partner: random companion per object ``(pop, ndim)``.
                    rand_u: uniform draws ``(pop, ndim)`` in ``[0, 1]``.
                    rand_s: uniform draws ``(pop,)`` in ``[0, 1]``.
                    tf: global time factor ``TF`` for this epoch.
                    ddf: density-transfer factor ``DDF`` for this epoch.
                    c1: collision coefficient ``C1``.
                    c2: escape coefficient ``C2``.
                    c3: escape coefficient ``C3``.
                    c4: phase coefficient ``C4``.

                Returns:
                    candidate positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                if tf <= 0.5:
                    out[i, j] = x[i, j] + c1 * rand_u[i, j] * acc[i] * ddf * (
                        partner[i, j] - x[i, j]
                    )
                else:
                    p = 2.0 * rand_s[i] - c4
                    f = 1.0 if p <= 0.5 else -1.0
                    t = c3 * tf
                    out[i, j] = gbest[j] + f * c2 * rand_s[i] * acc[i] * ddf * (
                        t * gbest[j] - x[i, j]
                    )
        return out

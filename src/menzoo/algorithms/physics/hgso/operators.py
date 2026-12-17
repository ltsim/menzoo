"""Henry gas solubility optimization (HGSO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector, ScalarFloat

__all__ = ["HenryGasSolubilityOptimizationOperatorMixin"]


@cm.module
class HenryGasSolubilityOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every HGSO variant.

    Inheriting this mixin gives a template class the Henry-law update
    (`solubility`) plus every global operator (``uniform``,
    ``clip``,``greedy``, ...) from
    [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.precompile(parallel=True)
    def solubility(
        x: FloatMatrix,
        pbest: FloatMatrix,
        gbest: FloatVector,
        sign: FloatVector,
        rand_a: FloatVector,
        rand_b: FloatVector,
        gama: FloatVector,
        sol: ScalarFloat,
        alpha: ScalarFloat,
    ) -> FloatMatrix:
        """Henry-law position update toward cluster and global best.

        $X' = X + s r_a gama (Cbest - X) + s r_b alpha (sol G - X)$
        where ``s`` is a per-particle direction sign,``gama`` the
        solubility factor and ``G`` the global best (paper Eqs. 11-12).
        A ``@cm.precompile(parallel=True)``kernel (each row uses only
        its own `` pbest``/``sign``/``rand_a``/``rand_b``/``gama``).

        Args:
            x: current positions ``(pop, ndim)``.
            pbest: cluster-best position per row ``(pop, ndim)``.
            gbest: global best position ``(ndim,)``.
            sign: direction signs ``(pop,)`` in ${-1, +1}$.
            rand_a: uniform draws ``(pop,)`` in ``[0, 1]``.
            rand_b: uniform draws ``(pop,)`` in ``[0, 1]``.
            gama: solubility factors ``(pop,)``.
            sol: Henry solubility constant for this epoch.
            alpha: global-pull weighting ``ALPHA``.

        Returns:
            candidate positions ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in cm.prange(x.shape[0]):
            for j in range(x.shape[1]):
                out[i, j] = (
                    x[i, j]
                    + sign[i] * rand_a[i] * gama[i] * (pbest[i, j] - x[i, j])
                    + sign[i] * rand_b[i] * alpha * (sol * gbest[j] - x[i, j])
                )
        return out

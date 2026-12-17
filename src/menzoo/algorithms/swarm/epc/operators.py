"""Emperor Penguin Colony (EPC) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector, ScalarFloat

__all__ = ["EmperorPenguinsColonyOperatorMixin"]


@cm.module
class EmperorPenguinsColonyOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every emperor-penguin variant.

        Inheriting this mixin gives a template class the spiral movement
        (`epc_spiral`), the heat attractiveness (`epc_attract`)
        plus every global operator (``beats``,``clip``,``bounds``,
    ``uniform``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

        Attributes:
            INITIAL_HEAT: heat emitted by every penguin at the start of the
                run (Dhiman & Kumar 2018, heat-radiation model)."""

    #: Heat emitted by every penguin at the start of the run
    #: (Dhiman & Kumar 2018, heat-radiation model).
    INITIAL_HEAT: cm.Constant[float, 2.0]

    @cm.precompile(parallel=True)
    def epc_spiral(
        xi: FloatMatrix,
        xj: FloatMatrix,
        attract: FloatVector,
        a: FloatVector,
        b: FloatVector,
        r1: FloatVector,
        r2: FloatVector,
    ) -> FloatMatrix:
        """Logarithmic-spiral movement of ``xi`` toward ``xj``.

        $x' = xi + attract * a e^{b r1} cos(2 pi r1) * (xj - xi) * r2$
        (Dhiman & Kumar 2018, position update). Rows are independent, so
        it is a ``@cm.precompile(parallel=True)``kernel.

        Args:
            xi: current positions `` (pop, ndim)``.
            xj: target companion positions ``(pop, ndim)``.
            attract: heat attractiveness ``(pop,)``.
            a: spiral amplitude ``(pop,)``.
            b: spiral shape ``(pop,)``.
            r1: spiral draws ``(pop,)`` in ``[0, 1]``.
            r2: distance scaling ``(pop,)`` in ``[0, 1]``.

        Returns:
            candidate positions ``(pop, ndim)``."""
        out = np.empty_like(xi)
        for i in cm.prange(xi.shape[0]):
            spiral = a[i] * np.exp(b[i] * r1[i]) * np.cos(2.0 * np.pi * r1[i])
            for j in range(xi.shape[1]):
                out[i, j] = (
                    xi[i, j] + attract[i] * spiral * (xj[i, j] - xi[i, j]) * r2[i]
                )
        return out

    @cm.vectorize
    def epc_attract(heat: ScalarFloat, dist: ScalarFloat) -> ScalarFloat:
        """Heat-radiation attractiveness decaying with distance.

        $attract = heat e^{-dist / (1 + dist)}$ (Dhiman & Kumar 2018).
        Pure elementwise math, so it is a ``@cm.vectorize`` kernel.

        Args:
            heat: emitted heat.
            dist: normalized distance to the companion.

        Returns:
            attractiveness value."""
        return float(heat * np.exp(-dist / (1.0 + dist)))

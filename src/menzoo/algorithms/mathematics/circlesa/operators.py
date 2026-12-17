"""Circle search algorithm (CircleSA) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["CircleSearchAlgorithmOperatorMixin"]


@cm.module
class CircleSearchAlgorithmOperatorMixin(OperatorMixin):
    r"""Vectorized operators for the circle search algorithm.

        Inheriting this mixin gives a template class the circle-geometry
        step (`circle_step`) plus every global operator (``greedy``,
    ``clip``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        ANGULAR_DECAY: decay of the rotation angle $p = 1 - 0.9\sqrt{t}$"""

    #: decay of the rotation angle $p = 1 - 0.9\sqrt{t}$.
    ANGULAR_DECAY: cm.Constant[float, 0.9]

    @cm.reduce
    def circle_step(
        rows: Annotated[np.ndarray, cm.Array[float, "n"]],
        best: Annotated[np.ndarray, cm.Array[float, "n"]],
        w: Annotated[np.ndarray, cm.Array[float, "n"]],
        r: Annotated[np.ndarray, cm.Array[float, "n"]],
        p: ScalarFloat,
        late: ScalarFloat,
        out: Annotated[np.ndarray, cm.Array[float, "n"]],
    ) -> None:
        """Move one row along its circle around ``best``.

                In the late phase ($late > 0.5$) the step is
                $best + (best - rows) * tan(w * r)$ with a fresh random angle
        ``r``; otherwise $best - (best - rows) * tan(w * p)$ with the
                fixed decaying factor ``p`` (Eq. 8). A ``@cm.reduce``generalized
                ufunc over the row axis with `` (n)``core dimensions: rows are
                independent, so the per-row scalars `` w``/``r`` are broadcast to
                full rows by the caller and numba allocates the output.

                Args:
                    rows: candidate matrix ``(pop, ndim)``.
                    best: current best solution ``(ndim,)``.
                    w: per-row angular step broadcast to ``(pop, ndim)``.
                    r: per-row random angle broadcast to ``(pop, ndim)``.
                    p: decaying fixed tangent factor.
                    late:``1.0`` once the late phase is active, else ``0.0``.
                    out: output row written by numba (omit to auto-allocate).

                Returns:
                    the updated matrix (same shape as ``rows``)."""
        for j in range(rows.shape[0]):
            if late > 0.5:
                out[j] = best[j] + (best[j] - rows[j]) * np.tan(w[j] * r[j])
            else:
                out[j] = best[j] - (best[j] - rows[j]) * np.tan(w[j] * p)

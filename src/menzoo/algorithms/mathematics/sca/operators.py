"""Sine cosine algorithm (SCA) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin

__all__ = ["SineCosineAlgorithmOperatorMixin"]


@cm.module
class SineCosineAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators for the sine cosine algorithm family.

        Inheriting this mixin gives a template class the sine/cosine step
        (`sca_move`) plus every global operator (``greedy``,
    ``clip``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        AMPLITUDE: amplitude of the coefficient $r_1 = 2(1 - t)$"""

    #: amplitude of the coefficient $r_1 = 2(1 - t)$.
    AMPLITUDE: cm.Constant[float, 2.0]

    @cm.reduce
    def sca_move(
        rows: Annotated[np.ndarray, cm.Array[float, "n"]],
        best: Annotated[np.ndarray, cm.Array[float, "n"]],
        r1: Annotated[np.ndarray, cm.Array[float, "n"]],
        r2: Annotated[np.ndarray, cm.Array[float, "n"]],
        r3: Annotated[np.ndarray, cm.Array[float, "n"]],
        pick: Annotated[np.ndarray, cm.Array[float, "n"]],
        out: Annotated[np.ndarray, cm.Array[float, "n"]],
    ) -> None:
        """Move one row along a sine or cosine wave towards ``best``.

        The distance is $dist = |r3 * best - rows|$; when $pick < 0.5$
        the row steps by $rows + r1 sin(r2) dist$, otherwise by
        $rows + r1 cos(r2) dist$ (Eqs. 3.1-3.3). A ``@cm.reduce``
        generalized ufunc over the row axis with ``(n)`` core dimensions:
        the per-row amplitude ``r1`` is broadcast to a full row by the
        caller and numba allocates the output.

        Args:
            rows: candidate matrix ``(pop, ndim)``.
            best: current best solution ``(ndim,)``.
            r1: per-row amplitude broadcast to ``(pop, ndim)``.
            r2: per-gene random frequency ``(pop, ndim)``.
            r3: per-gene random weight ``(pop, ndim)``.
            pick: per-gene sine/cosine selector ``(pop, ndim)``.
            out: output row written by numba (omit to auto-allocate).

        Returns:
            the updated matrix (same shape as ``rows``)."""
        for j in range(rows.shape[0]):
            dist = abs(r3[j] * best[j] - rows[j])
            if pick[j] < 0.5:
                out[j] = rows[j] + r1[j] * np.sin(r2[j]) * dist
            else:
                out[j] = rows[j] + r1[j] * np.cos(r2[j]) * dist

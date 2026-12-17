"""Arithmetic optimization algorithm (AOA) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["ArithmeticOptimizationAlgorithmOperatorMixin"]


@cm.module
class ArithmeticOptimizationAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators for the arithmetic optimization algorithm.

    Inheriting this mixin gives a template class the four-rule
    arithmetic update (`arithmetic_move`) plus every global
    operator (``greedy``,``clip``, ...) from
    [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.reduce
    def arithmetic_move(
        rows: Annotated[np.ndarray, cm.Array[float, "n"]],
        best: Annotated[np.ndarray, cm.Array[float, "n"]],
        span: Annotated[np.ndarray, cm.Array[float, "n"]],
        low: Annotated[np.ndarray, cm.Array[float, "n"]],
        r1: Annotated[np.ndarray, cm.Array[float, "n"]],
        r23: Annotated[np.ndarray, cm.Array[float, "n"]],
        mop: ScalarFloat,
        moa: ScalarFloat,
        miu: ScalarFloat,
        out: Annotated[np.ndarray, cm.Array[float, "n"]],
    ) -> None:
        """Rebuild one row with the four AOA arithmetic rules.

        The control term is $term = span_j * miu + low_j$. When
        $r1 > MOA$ the row explores: $best / (MOP + eps) * term$ for
        $r23 < 0.5$ or ``best * MOP * term`` otherwise. When ``r1 <=
        MOA`` it exploits:``best - MOP * term`` or ``best + MOP * term``
        (Eqs. 5-8). A ``@cm.reduce``generalized ufunc over the row axis
        with `` (n)``core dimensions: every row is independent, so
        numba broadcasts the shared vectors and allocates the output.

        Args:
            rows: candidate matrix `` (pop, ndim)``.
            best: current best solution ``(ndim,)``.
            span: per-dimension search span ``(ndim,)``.
            low: per-dimension lower bounds ``(ndim,)``.
            r1: rule selector draws ``(pop, ndim)`` in ``[0, 1]``.
            r23: operator selector draws ``(pop, ndim)`` in ``[0, 1]``.
            mop: math-optimizer probability for this epoch.
            moa: math-optimizer accelerated value for this epoch.
            miu: exploration sensitivity control.
            out: output row written by numba (omit to auto-allocate).

        Returns:
            the updated matrix (same shape as ``rows``)."""
        for j in range(rows.shape[0]):
            term = span[j] * miu + low[j]
            if r1[j] > moa:
                if r23[j] < 0.5:
                    out[j] = best[j] / (mop + 1e-12) * term
                else:
                    out[j] = best[j] * mop * term
            elif r23[j] < 0.5:
                out[j] = best[j] - mop * term
            else:
                out[j] = best[j] + mop * term

"""Improved multi-operator differential evolution (IMODE) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import FloatMatrix, FloatVector

__all__ = ["ImprovedMultiOperatorDifferentialEvolutionOperatorMixin"]


@cm.module
class ImprovedMultiOperatorDifferentialEvolutionOperatorMixin(OperatorMixin):
    """Vectorized operators for the IMODE family.

    Inheriting this mixin gives a template class the three competing
    mutation operators (`mutate`) and the bound-repair strategies
    (`repair`), plus inherited binomial recombination and weighted
    Lehmer mean (`binomial_xover`,`lehmer_mean`) and every global
    operator (``uniform``,``clip``,``bounds``, ...) from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        MEMORY_INIT: initial value of the SHADE-style memories
        MEMORY_SIGMA: spread of the CR normal / F Cauchy memory draws
        PBEST_NARROW: anchor fraction of the narrow p-best
        PBEST_WIDE: anchor fraction of the wide p-best
        XOVER_SWITCH: probability of switching to exponential crossover
        PROB_FLOOR: floor of the operator probabilities
        PROB_CAP: cap of the operator probabilities"""

    #: initial value of the SHADE-style memories.
    MEMORY_INIT: cm.Constant[float, 0.5]
    #: spread of the CR normal / F Cauchy memory draws.
    MEMORY_SIGMA: cm.Constant[float, 0.1]
    #: anchor fraction of the narrow p-best.
    PBEST_NARROW: cm.Constant[float, 0.25]
    #: anchor fraction of the wide p-best.
    PBEST_WIDE: cm.Constant[float, 0.5]
    #: probability of switching to exponential crossover.
    XOVER_SWITCH: cm.Constant[float, 0.4]
    #: floor of the operator probabilities.
    PROB_FLOOR: cm.Constant[float, 0.1]
    #: cap of the operator probabilities.
    PROB_CAP: cm.Constant[float, 0.9]

    @cm.precompile
    def mutate(
        x: FloatMatrix,
        pbest1: FloatMatrix,
        pbest2: FloatMatrix,
        r1x: FloatMatrix,
        r3x: FloatMatrix,
        r2x: FloatMatrix,
        f_vec: FloatVector,
        op: Annotated[np.ndarray, cm.Array[int, 1]],
    ) -> FloatMatrix:
        """Build one mutant row per candidate with its assigned operator.

                Operator ``0`` is the archive-anchored
                $x + F (pbest1 - x) + F (r1 - combined)$, operator ``1`` the
                population-only $x + F (pbest1 - x) + F (r1 - r3)$, and
                operator ``2`` the recombining $F (r1 + pbest2 - r3)$. A
        ``@cm.precompile``kernel: it gathers other rows (`` r1x``,
        ``r2x``,``r3x``) and branches on a per-row selector, which a
        ``@cm.vectorize``elementwise kernel cannot express.

                Args:
                    x: current positions `` (pop, ndim)``.
                    pbest1:``p``-best anchor per row ``(pop, ndim)``.
                    pbest2: wide ``p``-best anchor per row ``(pop, ndim)``.
                    r1x: rows gathered at the first random index ``(pop, ndim)``.
                    r3x: rows gathered at the third random index ``(pop, ndim)``.
                    r2x: archive-augmented rows at the second index ``(pop, ndim)``.
                    f_vec: per-row scale factor ``(pop,)``.
                    op: per-row operator index in ``{0, 1, 2}`` ``(pop,)``.

                Returns:
                    mutant matrix ``(pop, ndim)``."""
        out = np.empty_like(x)
        for i in range(x.shape[0]):
            k = int(op[i])
            for j in range(x.shape[1]):
                if k == 0:
                    out[i, j] = x[i, j] + f_vec[i] * (
                        pbest1[i, j] - x[i, j] + r1x[i, j] - r2x[i, j]
                    )
                elif k == 1:
                    out[i, j] = x[i, j] + f_vec[i] * (
                        pbest1[i, j] - x[i, j] + r1x[i, j] - r3x[i, j]
                    )
                else:
                    out[i, j] = f_vec[i] * (r1x[i, j] + pbest2[i, j] - r3x[i, j])
        return out

    @cm.reduce
    def repair(
        rows: Annotated[np.ndarray, cm.Array[float, "n"]],
        low: Annotated[np.ndarray, cm.Array[float, "n"]],
        high: Annotated[np.ndarray, cm.Array[float, "n"]],
        rand: Annotated[np.ndarray, cm.Array[float, "n"]],
        strategy: Annotated[int, cm.Scalar[int]],
        out: Annotated[np.ndarray, cm.Array[float, "n"]],
    ) -> None:
        """Repair one mutant row outside the box with the chosen strategy.

        Strategy ``1`` reflects toward the opposite bound
        ($(v + high) / 2$ or $(v + low) / 2$), strategy ``2`` mirrors
        and re-clips (``clip(2 clip(v) - v)``), and strategy ``3``
        replaces the gene with a fresh uniform draw. Only genes already
        outside the box are touched. A ``@cm.reduce``generalized ufunc
        over the row axis with `` (n)``core dimensions: every row is
        independent and numba allocates the output.

        Args:
            rows: mutant matrix `` (pop, ndim)``.
            low: per-dimension lower bounds ``(ndim,)``.
            high: per-dimension upper bounds ``(ndim,)``.
            rand: fresh uniform draws used by strategy ``3`` ``(pop, ndim)``.
            strategy: repair selector in ``{1, 2, 3}``.
            out: output row written by numba (omit to auto-allocate).

        Returns:
            the repaired matrix (same shape as ``rows``)."""
        for j in range(rows.shape[0]):
            v = rows[j]
            if v < low[j] or v > high[j]:
                if strategy == 1:
                    if v < low[j]:
                        v = (v + high[j]) / 2.0
                    if v > high[j]:
                        v = (v + low[j]) / 2.0
                elif strategy == 2:
                    c = v
                    c = max(c, low[j])
                    c = min(c, high[j])
                    v = 2.0 * c - v
                    v = max(v, low[j])
                    v = min(v, high[j])
                else:
                    v = rand[j]
            out[j] = v

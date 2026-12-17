"""Artificial rabbits optimization (ARO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["ArtificialRabbitsOptimizationOperatorMixin"]


@cm.module
class ArtificialRabbitsOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the artificial rabbits optimizer.

        Inheriting this mixin gives a template class the detour-foraging
        (`aro_detour`) and random-hiding (`aro_hide`) updates, plus
        every global operator (``greedy``,``clip``,``levy``,``uniform``,
    ``bounds``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

        Attributes:
            ENERGY_SCALE: coefficient of the energy factor
                $A = 4 (1 - t) ln(1/r)$ (paper Eq. 3)."""

    #: Coefficient of the detour/hiding energy factor $A = 4 (1 - t) ln(1/r)$
    #: (paper Eq. 3).
    ENERGY_SCALE: cm.Constant[float, 4.0]

    @cm.vectorize
    def aro_detour(
        x: ScalarFloat,
        mate: ScalarFloat,
        energy: ScalarFloat,
        levy: ScalarFloat,
    ) -> ScalarFloat:
        """Detour foraging $mate + energy (x - mate) L$.

                Paper Eq. 5: rabbit ``i`` moves toward a randomly chosen companion
        ``mate`` with a Levy-scaled, energy-weighted step. Pure per-element
                arithmetic with the row-constant ``energy`` broadcast as a column, so
                a ``@cm.vectorize``ufunc.

                Args:
                    x: current coordinate `` X_i``.
                    mate: companion coordinate ``X_j`` (same shape).
                    energy: energy factor ``A`` for this rabbit (row-constant).
                    levy: Levy step ``L`` for this rabbit and dimension.

                Returns:
                    one candidate coordinate; call with arrays for a block."""
        return mate + energy * (x - mate) * levy

    @cm.vectorize
    def aro_hide(x: ScalarFloat, burrow: ScalarFloat, hide: ScalarFloat) -> ScalarFloat:
        """Random hiding $x + hide (burrow - x)$.

        Paper Eq. 8: rabbit ``i`` dashes toward the ``d``-th randomly chosen
        burrow. Pure per-element arithmetic with the row-constant ``hide``
        weight broadcast as a column, so a ``@cm.vectorize``ufunc.

        Args:
            x: current coordinate `` X_i``.
            burrow: chosen burrow coordinate ``b_{i,d}`` (same shape).
            hide: hiding weight ``H`` for this rabbit (row-constant).

        Returns:
            one candidate coordinate; call with arrays for a block."""
        return x + hide * (burrow - x)

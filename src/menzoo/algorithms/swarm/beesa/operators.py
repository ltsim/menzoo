"""Bees algorithm (BeesA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["BeesAlgorithmOperatorMixin"]


@cm.module
class BeesAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the bees algorithm variants.

        Inheriting this mixin gives a template class the neighbourhood search
        (`beesa_search`) plus every global operator (``greedy``,``clip``,
    ``uniform``,``bounds``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        RADIUS_SHRINK: linear shrink rate of the scouting radius"""

    #: linear shrink rate of the scouting radius.
    RADIUS_SHRINK: cm.Constant[float, 0.5]

    @cm.vectorize
    def beesa_search(
        site: ScalarFloat, spread: ScalarFloat, noise: ScalarFloat
    ) -> ScalarFloat:
        """Neighbourhood search ``site + spread * noise``, one gene.

        A forager samples uniformly in a box of half-width ``spread`` around
        its site, $x' = x + spread * U(-1, 1)$. Pure per-element
        arithmetic, so a ``@cm.vectorize``ufunc with the per-site `` spread``
        broadcast as a column.

        Args:
            site: recruited-site coordinate (per forager and dimension).
            spread: search radius for this forager (row-constant).
            noise: uniform draw in $[-1, 1]$ (same shape as ``site``).

        Returns:
            one candidate coordinate; call with arrays for a block."""
        return site + spread * noise

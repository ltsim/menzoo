"""Ant lion optimizer (ALO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["AntLionOptimizerOperatorMixin"]


@cm.module
class AntLionOptimizerOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the ant lion optimizer variants.

        Inheriting this mixin gives a template class the shrinking random walk
        (`alo_walk`) plus every global operator (``greedy``,``clip``,
    ``uniform``,``bounds``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

        Attributes:
            PULL_FRACTION: fraction of the elite distance a losing ant is
                pulled per epoch in the developed variant (Mirjalili 2015,
                elitist pull)."""

    #: Fraction of the elite distance a losing ant is pulled per epoch in
    #: the developed variant (Mirjalili 2015, elitist pull).
    PULL_FRACTION: cm.Constant[float, 0.5]

    @cm.vectorize
    def alo_walk(
        elite: ScalarFloat,
        guide: ScalarFloat,
        shrink: ScalarFloat,
        steps: ScalarFloat,
    ) -> ScalarFloat:
        """Average of the elite and selected-antlion walks, one gene.

                Paper Eqs. 2.7-2.11: ant ``i`` walks randomly around the elite
                ($walk_e = Elite + step * shrink$) and around its selected antlion
                ($walk_g = Antlion_i + step * shrink$); the candidate is their mean
                $(walk_e + walk_g) / 2$. Pure per-element arithmetic -- the two
                partial walks are kept as separate expressions to preserve the exact
                summation order -- so a ``@cm.vectorize``ufunc with the row-constant
        `` shrink``and the shared `` elite``broadcast as columns/rows.

                Args:
                    elite: elite-antlion coordinate (broadcast over rows).
                    guide: selected-antlion coordinate for this ant.
                    shrink: walk radius `` shrink_i`` for this ant (row-constant).
                    steps: accumulated random-walk step for this ant and dimension.

                Returns:
                    one candidate coordinate; call with arrays for a block."""
        walk_e = elite + steps * shrink
        walk_g = guide + steps * shrink
        return (walk_e + walk_g) / 2.0

"""Student psychology based optimization (SPBO) operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["StudentPsychologyBasedOptimizationOperatorMixin"]


@cm.module
class StudentPsychologyBasedOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every SPBO variant.

    Inheriting this mixin gives a template class the profile-based
    student update (`spbo_update`) plus every global operator
    (``greedy``,``clip``,``bounds``,``uniform``, ...) from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        FRESH_COIN: coin letting a poor student jump to a fresh draw"""

    #: coin letting a poor student jump to a fresh draw.
    FRESH_COIN: cm.Constant[float, 0.5]

    @cm.vectorize
    def spbo_update(
        x: ScalarFloat,
        gbest: ScalarFloat,
        mean: ScalarFloat,
        peer: ScalarFloat,
        r1: ScalarFloat,
        r2: ScalarFloat,
        mode: ScalarFloat,
    ) -> ScalarFloat:
        """Update one student gene by its psychological profile.

                $mode < 0.5$ (best) exploits the best: $g + r2 (g - peer)$.
                $mode < 1.5$ (good) picks, per gene, $g + r1 (g - x)$ when
                $r1 > 0.5$ and $x + r1 (g - x) + r2 (x - mean)$ otherwise.
        ``mode >= 1.5`` (average) follows the mean when $r1 > 0.5$ and
                stays put otherwise. A ``@cm.vectorize`` kernel because it is
                pure elementwise arithmetic selected by scalar branches.

                Args:
                    x: current student gene value.
                    gbest: class-best gene value.
                    mean: class-mean gene value.
                    peer: random classmate gene value.
                    r1: uniform draw for this gene.
                    r2: uniform draw for this student.
                    mode: psychological profile (0 best, 1 good, 2 average).

                Returns:
                    the updated gene value."""
        if mode < 0.5:
            return gbest + r2 * (gbest - peer)
        if mode < 1.5:
            if r1 > 0.5:
                return gbest + r1 * (gbest - x)
            return x + r1 * (gbest - x) + r2 * (x - mean)
        if r1 > 0.5:
            return x + r1 * (mean - x)
        return x

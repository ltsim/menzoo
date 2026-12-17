"""Social ski-driver optimization (SSDO) operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["SocialSkiDriverOptimizationOperatorMixin"]


@cm.module
class SocialSkiDriverOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the social ski-driver optimizer.

        Inheriting this mixin gives a template class the velocity blend
        (`ssdo_velocity`) plus every global operator (``greedy``,
    ``clip``,``bounds``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        CONTROL_MAX: start of the linear control decay $c = 2 - 2t$ (Eq. 1).
        TRIGGER_COIN: fair coin selecting sine over cosine in the trigger.
        ELITE_COUNT: number of best agents averaged into the guide mean."""

    #: start of the linear control decay $c$ (Eq. 1).
    CONTROL_MAX: cm.Constant[float, 2.0]
    #: fair coin selecting the sine rather than the cosine trigger.
    TRIGGER_COIN: cm.Constant[float, 0.5]
    #: best agents averaged into the guide mean (Eq. 3).
    ELITE_COUNT: cm.Constant[int, 3]

    @cm.vectorize
    def ssdo_velocity(
        x: ScalarFloat,
        local: ScalarFloat,
        mean: ScalarFloat,
        c: ScalarFloat,
        trig: ScalarFloat,
    ) -> ScalarFloat:
        """Blend the personal-best and best-mean pulls into one velocity.

        Implements $v = c * t * (pb - x) + (2 - c) * t * (mean - x)$
        where ``t`` is ``sin(r)`` or ``cos(r)`` for a random angle ``r``.
        A ``@cm.vectorize`` kernel because each gene is independent pure
        elementwise arithmetic.

        Args:
            x: current gene value.
            local: personal-best gene value.
            mean: mean of the three best agents' gene value.
            c: control coefficient decaying from 2 toward 0.
            trig: trigonometric factor for this row.

        Returns:
            one velocity component."""
        return c * trig * (local - x) + (2.0 - c) * trig * (mean - x)

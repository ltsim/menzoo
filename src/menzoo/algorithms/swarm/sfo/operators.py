"""Sailfish optimizer (SFO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["SailfishOptimizerOperatorMixin"]


@cm.module
class SailfishOptimizerOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the sailfish optimizer variants.

    Inheriting this mixin gives a template class the sailfish attack
    (`attack`) and the sardine escape (`evade`) plus every
    global operator (``uniform``,``bounds``,``clip``,``greedy``, ...)
    from [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        ATTACK_SLOPE: slope of the attack-power decay $atk = AP(1 - 2tepsilon)$
        POWER_GAIN: gain of the improved attack-power schedule
        POWER_TAIL: linear tail of the improved attack-power schedule"""

    #: slope of the attack-power decay $atk = AP(1 - 2tepsilon)$.
    ATTACK_SLOPE: cm.Constant[float, 2.0]
    #: gain of the improved attack-power schedule.
    POWER_GAIN: cm.Constant[float, 4.0]
    #: linear tail of the improved attack-power schedule.
    POWER_TAIL: cm.Constant[float, 0.5]

    @cm.vectorize
    def attack(
        x: ScalarFloat,
        best: ScalarFloat,
        elite: ScalarFloat,
        injure: ScalarFloat,
        atk: ScalarFloat,
    ) -> ScalarFloat:
        """Sailfish strike scaled by prey injury and attack power.

                The elite sailfish attacks along
                $X' = elite - atk * (injure * (elite + best) / 2 - X)$ where
        ``injure`` is the normalised fitness gap of the prey. Pure
                elementwise arithmetic, so a ``@cm.vectorize``kernel.

                Args:
                    x: one sardine coordinate.
                    best: best-solution coordinate.
                    elite: elite (ranked) sailfish coordinate.
                    injure: prey-injury weight for this row.
                    atk: attack power `` AP``for this epoch.

                Returns:
                    one candidate coordinate."""
        return elite - atk * (injure * (elite + best) / 2.0 - x)

    @cm.vectorize
    def evade(
        x: ScalarFloat,
        best: ScalarFloat,
        r1: ScalarFloat,
        atk: ScalarFloat,
    ) -> ScalarFloat:
        """Sardine escape toward the best solution.

        $X' = r1 * (best - X + atk)$: a random-length dart toward the
        best solution, amplified by the attack power. Pure elementwise
        arithmetic, so a ``@cm.vectorize``kernel.

        Args:
            x: one sardine coordinate.
            best: best-solution coordinate.
            r1: uniform random draw for this element.
            atk: attack power `` AP`` for this epoch.

        Returns:
            one candidate coordinate."""
        return r1 * (best - x + atk)

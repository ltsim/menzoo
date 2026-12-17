"""Swarm robotics search and rescue (SRSR) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["SwarmRoboticsSearchAndRescueOperatorMixin"]


@cm.module
class SwarmRoboticsSearchAndRescueOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the swarm robotics search and rescue.

        Inheriting this mixin gives a template class the seek-and-repel step
        (`seek_repel`) plus every global operator (``uniform``,
    ``bounds``,``clip``,``greedy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        ALPHA_DECAY: decay of the seek-repel strength $alpha = 1 - 0.5t$"""

    #: decay of the seek-repel strength $alpha = 1 - 0.5t$.
    ALPHA_DECAY: cm.Constant[float, 0.5]

    @cm.vectorize
    def seek_repel(
        x: ScalarFloat,
        best: ScalarFloat,
        worst: ScalarFloat,
        r1: ScalarFloat,
        r2: ScalarFloat,
        alpha: ScalarFloat,
    ) -> ScalarFloat:
        """Seek-and-repel step: attracted to the best, repelled from worst.

        $X' = X + alpha r1 (best - X) - alpha r2 (worst - X)$. Pure
        elementwise arithmetic, so a ``@cm.vectorize`` kernel.

        Args:
            x: one agent coordinate.
            best: best-known coordinate.
            worst: worst-known coordinate.
            r1: uniform draw for the attraction term.
            r2: uniform draw for the repulsion term.
            alpha: search strength for this epoch.

        Returns:
            one candidate coordinate."""
        return x + alpha * r1 * (best - x) - alpha * r2 * (worst - x)

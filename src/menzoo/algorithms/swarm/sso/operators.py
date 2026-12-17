"""Salp swarm optimization (SSO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["SalpSwarmOptimizationOperatorMixin"]


@cm.module
class SalpSwarmOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the salp swarm optimization.

        Inheriting this mixin gives a template class the damped swim
        (`swim`) plus every global operator (``uniform``,``bounds``,
    ``clip``,``greedy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        SWIM_DAMPING: damping of the swim velocity
        SWIM_DECAY: decay of the swim damping"""

    #: damping of the swim velocity.
    SWIM_DAMPING: cm.Constant[float, 0.9]
    #: decay of the swim damping.
    SWIM_DECAY: cm.Constant[float, 0.5]

    @cm.vectorize
    def swim(
        x: ScalarFloat,
        best: ScalarFloat,
        vel: ScalarFloat,
        r1: ScalarFloat,
        damp: ScalarFloat,
    ) -> ScalarFloat:
        """Velocity-damped swim toward the leading salp.

        $v = damp * vel + r1 * (best - X)$ and $X' = X + v$. Pure
        elementwise arithmetic, so a ``@cm.vectorize`` kernel.

        Args:
            x: one salp coordinate.
            best: leading-salp coordinate.
            vel: velocity carried from the previous epoch.
            r1: uniform step draw.
            damp: velocity damping factor.

        Returns:
            one candidate coordinate."""
        v = damp * vel + r1 * (best - x)
        return x + v

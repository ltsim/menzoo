"""Pigeon-inspired optimization (PIO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["PigeonInspiredOptimizationOperatorMixin"]


@cm.module
class PigeonInspiredOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the pigeon-inspired optimizer.

    Inheriting this mixin gives a template class the map-and-compass update
    (`compass`) and the landmark steering (`landmark`) plus
    every global operator (``uniform``,``bounds``,``clip``,``greedy``,
    ...) from [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        COMPASS_PHASE_END: normalized time at which the landmark phase starts.
    """

    #: End ``0.5`` of the map-and-compass phase (Duan & Qiao 2014, phase
    #: schedule).
    COMPASS_PHASE_END: cm.Constant[float, 0.5]

    @cm.vectorize
    def compass(
        x: ScalarFloat,
        vel: ScalarFloat,
        centre: ScalarFloat,
        r_val: ScalarFloat,
    ) -> ScalarFloat:
        """Map-and-compass velocity update toward the weighted centre.

        $v' = vel * exp(-R) + R * (centre - X)$. Pure elementwise
        arithmetic, so a ``@cm.vectorize``kernel.

        Args:
            x: one pigeon coordinate.
            vel: velocity carried from the previous epoch.
            centre: fitness-weighted flock-centre coordinate.
            r_val: compass factor `` R``.

        Returns:
            one candidate velocity coordinate."""
        return float(vel * np.exp(-r_val) + r_val * (centre - x))

    @cm.vectorize
    def landmark(
        x: ScalarFloat,
        centre: ScalarFloat,
        r1: ScalarFloat,
    ) -> ScalarFloat:
        """Landmark steering of a survivor toward the weighted centre.

                $X' = X + r1 (centre - X)$. Pure elementwise arithmetic, so a
        ``@cm.vectorize`` kernel.

                Args:
                    x: one surviving pigeon coordinate.
                    centre: survivor fitness-weighted centre coordinate.
                    r1: uniform step draw.

                Returns:
                    one candidate coordinate."""
        return x + r1 * (centre - x)

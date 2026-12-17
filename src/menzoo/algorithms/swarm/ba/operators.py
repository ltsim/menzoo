"""Bat algorithm (BA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["BatAlgorithmOperatorMixin"]


@cm.module
class BatAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the bat algorithm variants.

        Inheriting this mixin gives a template class the velocity update
        (`ba_velocity`) plus every global operator (``greedy``,``clip``,
    ``uniform``,``bounds``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

        Attributes:
            LOUDNESS_DECAY: loudness factor applied to improving bats
                (paper Eq. 5).
            PULSE_GROWTH: pulse-rate growth factor applied to improving bats
                (paper Eq. 5)."""

    #: Loudness factor $A_{t+1} = 0.9 A_t$ for improving bats (paper Eq. 5).
    LOUDNESS_DECAY: cm.Constant[float, 0.9]

    #: Pulse-rate growth factor $r_{t+1} = r_0 (1 - e^{-0.9 t})$ (paper Eq. 5).
    PULSE_GROWTH: cm.Constant[float, 0.9]

    @cm.vectorize
    def ba_velocity(
        vel: ScalarFloat,
        x: ScalarFloat,
        best: ScalarFloat,
        freq: ScalarFloat,
    ) -> ScalarFloat:
        """Velocity update $vel + (x - best) freq$.

        Paper Eq. 3: bat ``i`` accelerates toward the best bat with a
        frequency-tuned term, then moves ``x + vel``. Pure per-element
        arithmetic with the shared ``best`` broadcast over rows and the
        per-bat ``freq`` broadcast over columns, so a ``@cm.vectorize``ufunc.

        Args:
            vel: current velocity component `` v_i``.
            x: current coordinate ``x_i``.
            best: best-bat coordinate (broadcast over rows).
            freq: frequency ``f_i`` for this bat (row-constant).

        Returns:
            one velocity coordinate; call with arrays for a block."""
        return vel + (x - best) * freq

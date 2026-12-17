"""Seagull optimization algorithm (SOA) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["SeagullOptimizationAlgorithmOperatorMixin"]


@cm.module
class SeagullOptimizationAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every SOA variant.

    Inheriting this mixin gives a template class the spiral attack step
    plus the global ``clip``,``bounds`` and ``greedy`` operators from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        MIGRATION_GAIN: drift factor 2 in the collision-avoidance term,
            Equation (4) of Dhiman & Kumar (2019).
        SPIRAL_TURNS: the full $2 pi$ spiral turn sampled for the attack,
            Equation (8)."""

    #: Drift factor 2 in the collision-avoidance term, Eq. (4).
    MIGRATION_GAIN: cm.Constant[float, 2.0]
    #: The full 2*pi spiral turn sampled for the attack, Eq. (8).
    SPIRAL_TURNS: cm.Constant[float, 2.0]

    @cm.vectorize
    def attack(
        disp: ScalarFloat, spiral: ScalarFloat, kick: ScalarFloat
    ) -> ScalarFloat:
        """Attack one seagull gene: scaled drift plus the kick.

                $x' = spiral * disp + kick$ where ``disp`` is the
                collision-avoidance drift and ``kick`` the best-seagull offset.
                Pure elementwise arithmetic, hence ``@cm.vectorize``(the per-row
        `` spiral``factor broadcasts as `` spiral[:, None]``).

                Args:
                    disp: collision-avoidance drift gene.
                    spiral: spiral scale for this seagull.
                    kick: best-seagull kick gene.

                Returns:
                    the attacked gene."""
        return spiral * disp + kick

"""Electrical storm optimization (ESO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["ElectricalStormOptimizationOperatorMixin"]


@cm.module
class ElectricalStormOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every electrical storm variant.

    Inheriting this mixin gives a template class the storm-scaled seed
    step (`ionize`) plus every global operator (``uniform``,
    ``clip``,``greedy``, ...) from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        IONIZATION_THRESHOLD: radius below which a seed counts as ionized."""

    #: Radius below which a seed is considered to lie in an ionized zone.
    IONIZATION_THRESHOLD: cm.Constant[float, 0.1]

    @cm.vectorize
    def ionize(
        base: ScalarFloat, noise: ScalarFloat, storm: ScalarFloat
    ) -> ScalarFloat:
        """Seed lightning near an ionized zone (elementwise).

        $X' = P + N storm$: the seed sits at base point ``P`` and is
        displaced by a Gaussian draw scaled by the storm intensity.

        Args:
            base: base coordinate (an ionized agent or a random point).
            noise: standard-normal draw.
            storm: storm intensity for this epoch.

        Returns:
            seed coordinate."""
        return base + noise * storm

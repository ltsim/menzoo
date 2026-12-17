"""Wildebeest herd optimization (WHO) operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["WildebeestHerdOptimizationOperatorMixin"]


@cm.module
class WildebeestHerdOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the wildebeest herd optimizer.

    Inheriting this mixin gives a template class the milling and
    herd-instinct blends plus the global ``clip``,``bounds``,``score``
    and ``greedy`` operators from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        CROWDING_MIN: lower social-learning radius $d_{best}$
        MEMORY_STEP: scale of the memory perturbation
        MEMORY_COIN: coin deciding whether memory is used"""

    #: lower social-learning radius $d_{best}$.
    CROWDING_MIN: cm.Constant[float, 1.0]
    #: scale of the memory perturbation.
    MEMORY_STEP: cm.Constant[float, 0.1]
    #: coin deciding whether memory is used.
    MEMORY_COIN: cm.Constant[float, 0.5]

    @cm.vectorize
    def mill(
        x: ScalarFloat,
        probe: ScalarFloat,
        local_alpha: ScalarFloat,
        local_beta: ScalarFloat,
    ) -> ScalarFloat:
        """Milling blend of the best local probe with the herd position.

        $x' = local_alpha * probe + local_beta * (x - probe)$. Pure
        elementwise arithmetic, hence ``@cm.vectorize``; the two scalar
        coefficients broadcast over a ``(pop, ndim)`` block.

        Args:
            x: incumbent wildebeest gene.
            probe: best local probe gene.
            local_alpha: weight of the probe.
            local_beta: weight of the displacement from the probe.

        Returns:
            the milled gene."""
        return local_alpha * probe + local_beta * (x - probe)

    @cm.vectorize
    def blend(
        x: ScalarFloat,
        partner: ScalarFloat,
        global_alpha: ScalarFloat,
        global_beta: ScalarFloat,
    ) -> ScalarFloat:
        """Herd-instinct blend of two wildebeest positions.

        $x' = global_alpha * x + global_beta * partner$. Pure
        elementwise arithmetic, hence ``@cm.vectorize``(the scalar
        coefficients broadcast over a `` (pop, ndim)`` block).

        Args:
            x: incumbent wildebeest gene.
            partner: fitter partner gene.
            global_alpha: weight of the incumbent.
            global_beta: weight of the partner.

        Returns:
            the blended gene."""
        return global_alpha * x + global_beta * partner

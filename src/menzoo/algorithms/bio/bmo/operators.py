"""Barnacles mating optimizer (BMO) operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["BarnaclesMatingOptimizerOperatorMixin"]


@cm.module
class BarnaclesMatingOptimizerOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the barnacles mating optimizer.

    Inheriting this mixin gives a template class the mating step plus the
    global ``clip`` and ``bounds`` operators from
    [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def mate(
        first: ScalarFloat,
        second: ScalarFloat,
        ratio: ScalarFloat,
        within: Annotated[bool, cm.Scalar[bool]],
    ) -> ScalarFloat:
        """Produce one offspring gene by mating or sperm-cast.

                Within penis length the gene is the Hardy-Weinberg blend
                $r * first + (1 - r) * second$; otherwise it is the sperm-cast
        ``r * second``. Pure elementwise selection and arithmetic, hence
        ``@cm.vectorize``(a `` (pop, ndim)``block broadcasts to a matrix).

                Args:
                    first: first parent gene.
                    second: second parent gene.
                    ratio: Hardy-Weinberg ratio `` r``in ``[0, 1]``.
                    within: whether the mates are within penis length.

                Returns:
                    the offspring gene."""
        if within:
            return ratio * first + (1.0 - ratio) * second
        return ratio * second

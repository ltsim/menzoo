"""Hybrid whale-grey wolf optimization (WOG) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.algorithms.swarm.gwo.operators import (
    GreyWolfOptimizerOperatorMixin,
)
from menzoo.algorithms.swarm.woa.operators import (
    WhaleOptimizationOperatorMixin,
)

__all__ = ["HybridWhaleGreyWolfOptimizationOperatorMixin"]


@cm.module
class HybridWhaleGreyWolfOptimizationOperatorMixin(
    GreyWolfOptimizerOperatorMixin, WhaleOptimizationOperatorMixin
):
    """Operator set for the whale-grey wolf hybrid.

    The hybrid introduces no new kernel, so this mixin simply combines the
    grey-wolf operators (``hunt``,``scale``,``sweep``) from
    `GreyWolfOptimizerOperatorMixin` with the whale operator
    (``bubble_net``) from
    `WhaleOptimizationOperatorMixin`, plus the global
    operators inherited from
    [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        HYBRID_COIN: fair coin selecting the wolf or whale update"""

    #: fair coin selecting the wolf or whale update.
    HYBRID_COIN: cm.Constant[float, 0.5]

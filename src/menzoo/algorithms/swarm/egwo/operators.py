"""Enhanced grey wolf optimizer (EGWO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.algorithms.swarm.gwo.operators import (
    GreyWolfOptimizerOperatorMixin,
)

__all__ = ["EnhancedGreyWolfOptimizerOperatorMixin"]


@cm.module
class EnhancedGreyWolfOptimizerOperatorMixin(GreyWolfOptimizerOperatorMixin):
    """Operator set for the enhanced grey wolf optimizer.

    EGWO introduces no new kernel, so this mixin simply re-exposes the
    grey-wolf operators from
    `GreyWolfOptimizerOperatorMixin` (``hunt``,``scale``,``sweep`` and the
    global operators inherited from
    [`OperatorMixin`][menzoo.operators.OperatorMixin]) under a family
    name.

    Attributes:
        MUTATION_SCALE: scale of the Cauchy perturbation of alpha"""

    #: scale of the Cauchy perturbation of alpha.
    MUTATION_SCALE: cm.Constant[float, 0.1]

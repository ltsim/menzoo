"""Continuous ant colony optimization (ACO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["AntColonyOptimizationOperatorMixin"]


@cm.module
class AntColonyOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the continuous ant colony optimizer.

        Inheriting this mixin gives a template class the archive sampling step
        (`sample`) plus every global operator (``uniform``,``bounds``,
    ``clip``,``greedy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def sample(
        means: ScalarFloat,
        sigmas: ScalarFloat,
        std: ScalarFloat,
    ) -> ScalarFloat:
        """Gaussian-kernel sample around an archive mean.

                $X' = mean + sigma * z$ where ``z`` is a standard normal draw and
        ``sigma`` the archive spread. Pure elementwise arithmetic, so a
        ``@cm.vectorize`` kernel.

                Args:
                    means: archive-mean coordinate.
                    sigmas: spread coordinate.
                    std: standard normal draw.

                Returns:
                    one candidate coordinate."""
        return means + sigmas * std

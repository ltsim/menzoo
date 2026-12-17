"""Imperialist competitive algorithm (ICA) operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["ImperialistCompetitiveAlgorithmOperatorMixin"]


@cm.module
class ImperialistCompetitiveAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the imperialist competitive algorithm.

        Inheriting this mixin gives a template class colonial assimilation
        (`assimilate`) plus every global operator (``greedy``,
    ``clip``,``bounds``,``uniform``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def assimilate(
        x: ScalarFloat, guide: ScalarFloat, beta: ScalarFloat
    ) -> ScalarFloat:
        """Move one colony gene toward its imperialist.

        Implements $x' = x + beta * (guide - x)$ with a per-gene
        assimilation coefficient. A ``@cm.vectorize`` kernel because it
        is pure elementwise arithmetic over the colony matrix.

        Args:
            x: current colony gene value.
            guide: imperialist gene value.
            beta: assimilation coefficient for this gene.

        Returns:
            the assimilated gene value."""
        return x + beta * (guide - x)

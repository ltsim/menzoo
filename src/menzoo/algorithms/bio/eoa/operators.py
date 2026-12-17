"""Earthworm optimisation algorithm (EOA) operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["EarthwormOptimisationAlgorithmOperatorMixin"]


@cm.module
class EarthwormOptimisationAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the earthworm optimiser.

        Inheriting this mixin gives a template class the two reproduction
        blends plus the global ``clip``,``bounds``,``roulette`` and
    ``greedy`` operators from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

    Attributes:
        CROSSOVER_THRESHOLD: coin $1/2$ separating the two crossover branches"""

    #: coin $1/2$ separating the two crossover branches.
    CROSSOVER_THRESHOLD: cm.Constant[float, 0.5]

    @cm.vectorize
    def combine(x0: ScalarFloat, x1: ScalarFloat, dyn_beta: ScalarFloat) -> ScalarFloat:
        """Blend the opposition move ``x0`` with the crossover ``x1``.

        The reproduction-1 / reproduction-2 blend
        $x' = dyn_beta * x0 + (1 - dyn_beta) * x1$. Pure elementwise
        arithmetic, hence ``@cm.vectorize``(the `` dyn_beta``scalar
        broadcasts over a `` (pop, ndim)``block).

        Args:
            x0: opposition-like reproduction-1 gene.
            x1: crossover reproduction-2 gene.
            dyn_beta: blend weight `` gamma * beta``.

        Returns:
            the recombined gene."""
        return dyn_beta * x0 + (1.0 - dyn_beta) * x1

    @cm.vectorize
    def cauchy(
        best: ScalarFloat,
        mean: ScalarFloat,
        pick: Annotated[bool, cm.Scalar[bool]],
    ) -> ScalarFloat:
        """Blend the best worm with the mean under Cauchy mutation.

        Chooses ``mean`` when the mutation mask is set, else ``best``, and
        averages it with ``best``: $x' = (w + best) / 2$. Pure
        elementwise selection and arithmetic, hence ``@cm.vectorize``.

        Args:
            best: best worm gene.
            mean: population-mean gene.
            pick: whether this gene mutates toward the mean.

        Returns:
            the mutated gene."""
        w = mean if pick else best
        return (w + best) / 2.0

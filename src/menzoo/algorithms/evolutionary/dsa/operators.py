"""Differential search algorithm (DSA) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["DifferentialSearchAlgorithmOperatorMixin"]


@cm.module
class DifferentialSearchAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every differential search variant.

        Inheriting this mixin gives a template class the stopover-site map
        (`stopover`) plus every global operator (``clip``,``bounds``,
    ``greedy``,``oppose``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def stopover(
        x: ScalarFloat,
        donor: ScalarFloat,
        scale: ScalarFloat,
        gate: Annotated[bool, cm.Scalar[bool]],
    ) -> ScalarFloat:
        """Stopover-site gene: $x + Scale (donor - x)$ where ``gate`` opens.

        The paper's stopover-site construction is
        $stopover = x + Scale * (donor_site - x)$ for the randomly chosen
        subset of genes and organisms. The subset is precomputed into the
        boolean ``gate`` by the caller; gated-off genes copy ``x``
        unchanged. Each gene depends only on its own coordinate, so this
        is a ``@cm.vectorize``kernel (scalar in, scalar out).

        Args:
            x: current gene value.
            donor: matching gene of the shuffled superorganism.
            scale: epoch step length `` Scale``(may be negative).
            gate:`` True`` when this gene migrates this epoch.

        Returns:
            the resulting stopover-site gene."""
        return x + scale * (donor - x) if gate else x

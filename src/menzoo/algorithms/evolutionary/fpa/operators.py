"""Flower pollination algorithm (FPA) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["FlowerPollinationAlgorithmOperatorMixin"]


@cm.module
class FlowerPollinationAlgorithmOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every flower-pollination variant.

        Inheriting this mixin gives a template class the pollination update
        (`pollination`) plus every global operator (``levy``,``clip``,
    ``bounds``,``greedy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def pollination(
        x: ScalarFloat,
        best: ScalarFloat,
        levy_scaled: ScalarFloat,
        diff: ScalarFloat,
        go_global: Annotated[bool, cm.Scalar[bool]],
    ) -> ScalarFloat:
        """Pollination gene: global Levy step or local difference step.

        Global pollination (probability ``p_s``) moves the gene along a
        scaled Levy flight toward the best flower,
        $x + L (best - x)$ with ``L`` carrying the multiplier and the
        cooling factor; otherwise local pollination adds a random fraction
        of two flowers' difference,``x + diff``. The per-row mode flag is
        precomputed into ``go_global``; every gene is independent, so this
        is a ``@cm.vectorize``kernel.

        Args:
            x: current gene value.
            best: best flower's gene (broadcast along columns).
            levy_scaled: scaled Levy step for this gene.
            diff: local-pollination difference for this gene.
            go_global:`` True`` for global pollination this row.

        Returns:
            the resulting flower gene."""
        return x + levy_scaled * (best - x) if go_global else x + diff

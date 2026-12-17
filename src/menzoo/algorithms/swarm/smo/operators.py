"""Starling murmuration / spider monkey optimization (SMO) family operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["SpiderMonkeyOptimizationOperatorMixin"]


@cm.module
class SpiderMonkeyOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by the spider monkey optimization.

        Inheriting this mixin gives a template class the murmuration step
        (`murmurate`) plus every global operator (``uniform``,
    ``bounds``,``clip``,``greedy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def murmurate(
        x: ScalarFloat,
        best: ScalarFloat,
        centre: ScalarFloat,
        r1: ScalarFloat,
        pr: ScalarFloat,
        pick: ScalarFloat,
    ) -> ScalarFloat:
        """Dive toward the best bird or whirl around the flock centre.

        With $pick < pr$ the coordinate moves to the leader,
        $X' = X + r1 (best - X)$; otherwise it follows the centre,
        $X' = X + r1 (centre - X)$. Pure elementwise arithmetic with a
        per-coordinate branch, so a ``@cm.vectorize``kernel.

        Args:
            x: one bird coordinate.
            best: best-bird coordinate.
            centre: flock-centre coordinate.
            r1: uniform step draw.
            pr: perturbation rate selecting dive vs. whirl.
            pick: per-coordinate selector in ``[0, 1]``.

        Returns:
            one candidate coordinate."""
        if pick < pr:
            return x + r1 * (best - x)
        return x + r1 * (centre - x)

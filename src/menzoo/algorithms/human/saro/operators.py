"""Search and rescue optimization (SARO) operators.

Vectorized operators shared by every variant in this family."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["SearchAndRescueOptimizationOperatorMixin"]


@cm.module
class SearchAndRescueOptimizationOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every SARO variant.

        Inheriting this mixin gives a template class the social clue-search
        update (`social_step`), the clue-memory sampler
        (`init_memory`), plus every global operator (``greedy``,
    ``clip``,``bounds``,``uniform``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

    @cm.vectorize
    def social_step(
        x: ScalarFloat,
        xk: ScalarFloat,
        better: ScalarFloat,
        se_mask: ScalarFloat,
        r1: ScalarFloat,
    ) -> ScalarFloat:
        """Rescuer social-phase step toward a clue position.

                With $se_mask > 0.5$ and the clue better than the rescuer the
                step starts from the clue ($xk + r1 (x - xk)$); otherwise it
                starts from the rescuer ($x + r1 (x - xk)$). A
        ``@cm.vectorize``kernel because it is pure elementwise
                arithmetic selected by scalar flags.

                Args:
                    x: current rescuer gene value.
                    xk: clue partner gene value.
                    better: whether the clue partner is better (0 or 1).
                    se_mask: social-phase mask for this gene (0 or 1).
                    r1: random step weight for this rescuer.

                Returns:
                    the social-phase gene value."""
        sd = x - xk
        if se_mask > 0.5 and better > 0.5:
            return xk + r1 * sd
        return x + r1 * sd

    @staticmethod
    def init_memory(ctx: Context, pop: cm.PopulationSwarm) -> NDArray[np.float64]:
        """Sample the clue memory uniformly inside the bounds.

        A plain helper (not a kernel): sampling needs `` ctx.rng``.

        Args:
            ctx: run context (bounds and RNG come from here).
            pop: swarm handle (population size comes from here).

        Returns:
            clue memory ``(pop, ndim)``."""
        return np.asarray(ctx.bounds.sample(ctx.rng, pop.size))

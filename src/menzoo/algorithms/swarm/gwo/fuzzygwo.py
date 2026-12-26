"""FuzzyGreyWolfOptimizer"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.gwo.operators import (
    FUZZY_DEFAULT,
    GreyWolfOptimizerOperatorMixin,
)

__all__ = ["FuzzyGreyWolfOptimizer"]


@cm.template
class FuzzyGreyWolfOptimizer(GreyWolfOptimizerOperatorMixin):
    """Fuzzy-hierarchical grey wolf optimizer.

        Rodriguez, L., et al. (2017). A fuzzy hierarchical operator in the
        grey wolf optimizer algorithm. *Applied Soft Computing*, 57,
        315-328.

        The alpha/beta/delta pulls are blended with time-varying weights
        through `weighted`
          :
        ``"increase"`` shifts emphasis toward alpha over the run,
    ``"decrease"`` mirrors the profile. Note: uses linear interpolation
    of the leader weights as a simplified approximation of the fuzzy
    inference system in Rodriguez et al. (2017).

        Attributes:
            BASE_WEIGHTS: leader weights at the first epoch.
            INCREASE_WEIGHTS: target weights of the ``increase`` profile.
            DECREASE_WEIGHTS: target weights of the ``decrease`` profile.
            fuzzy_name: weight profile (``increase`` default)."""

    #: Base leader weights ``(alpha, beta, delta)`` before the fuzzy blend
    #: (Rodriguez et al. 2017, Eq. 3).
    BASE_WEIGHTS: cm.Constant[tuple[float, ...], (0.5, 0.3, 0.2)]

    #: Target leader weights of the ``increase`` profile
    #: (Rodriguez et al. 2017, Eq. 4).
    INCREASE_WEIGHTS: cm.Constant[tuple[float, ...], (0.7, 0.2, 0.1)]

    #: Target leader weights of the ``decrease`` profile
    #: (Rodriguez et al. 2017, Eq. 4).
    DECREASE_WEIGHTS: cm.Constant[tuple[float, ...], (0.2, 0.3, 0.5)]

    fuzzy_name: cm.Argument[str, FUZZY_DEFAULT]

    def initialize(self, ctx: Context) -> None:
        """Seed the pack uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one fuzzy grey-wolf generation.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        t = e / max(ctx.epochs - 1, 1)
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        idx = order[: min(3, n)]
        if idx.size < 3:
            idx = np.resize(idx, 3)
        leaders = x[idx]

        base = np.array(self.BASE_WEIGHTS)
        if str(self.fuzzy_name) == "decrease":
            target = np.array(self.DECREASE_WEIGHTS)
        else:
            target = np.array(self.INCREASE_WEIGHTS)
        weights = (1.0 - t) * base + t * target

        a = self.CONTROL_A_START - self.CONTROL_A_START * t
        a_mat, c_mat = self.coefficients(rng, n, 3, bounds.ndim, a)

        low, high = self.bounds(bounds)
        new_x = self.weighted(x, leaders, a_mat, c_mat, weights)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

"""CauchyGaussianGreyWolfOptimizer"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.gwo.operators import (
    GreyWolfOptimizerOperatorMixin,
)

__all__ = ["CauchyGaussianGreyWolfOptimizer"]


@cm.template
class CauchyGaussianGreyWolfOptimizer(GreyWolfOptimizerOperatorMixin):
    """Cauchy-Gaussian grey wolf optimizer.

    Li, K., et al. (2022). Grey Wolf Optimization algorithm based on
    Cauchy-Gaussian mutation and improved search strategy. *Scientific
    Reports*, 12, 18961.

    Alpha is mutated with Cauchy steps early and Gaussian steps late,
    then guides the pack through the classic hunt.

    Attributes:
        CAUCHY_SCALE: span fraction of the early Cauchy mutation.
        GAUSSIAN_SCALE: span fraction of the late Gaussian mutation.
        MUTATION_PHASE: run fraction at which the mutation switches."""

    #: Span fraction of the early Cauchy mutation before alpha guides the
    #: pack (Li et al. 2022, Eq. 12).
    CAUCHY_SCALE: cm.Constant[float, 0.1]

    #: Span fraction of the late Gaussian mutation (Li et al. 2022, Eq. 13).
    GAUSSIAN_SCALE: cm.Constant[float, 0.05]

    #: Run fraction at which Cauchy mutation gives way to Gaussian
    #: mutation (Li et al. 2022, Eq. 14).
    MUTATION_PHASE: cm.Constant[float, 0.5]

    def initialize(self, ctx: Context) -> None:
        """Seed the pack uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one Cauchy-Gaussian grey-wolf generation.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        t = e / ctx.epochs
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])

        low, high = self.bounds(bounds)
        span = high - low
        if t < self.MUTATION_PHASE:
            alpha = x[order[0]] + rng.standard_cauchy(
                bounds.ndim
            ) * self.CAUCHY_SCALE * span * (1.0 - t)
        else:
            alpha = x[order[0]] + rng.standard_normal(
                bounds.ndim
            ) * self.GAUSSIAN_SCALE * span * (1.0 - t)
        alpha = np.clip(alpha, low, high)
        leaders = np.vstack([alpha, x[order[1:3]]])

        a = self.CONTROL_A_START - self.CONTROL_A_START * t
        a_mat, c_mat = self.coefficients(rng, n, 3, bounds.ndim, a)

        new_x = self.hunt(x, leaders, a_mat, c_mat)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

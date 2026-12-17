"""DiversityEnhancedGreyWolfOptimizer"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.gwo.operators import (
    GreyWolfOptimizerOperatorMixin,
)

__all__ = ["DiversityEnhancedGreyWolfOptimizer"]


@cm.template
class DiversityEnhancedGreyWolfOptimizer(GreyWolfOptimizerOperatorMixin):
    """Diversity-enhanced grey wolf optimizer.

    Jiang, J., et al. (2022). DSGWO: An improved grey wolf optimizer
    with diversity enhanced strategy. *Knowledge-Based Systems*, 250,
    109100.

    The pack competes in ``n_groups`` groups through
    `grouped`
      : each wolf is guided
    by alpha, its own group best and beta, while ``explore_ratio`` of
    the worst wolves migrate to random positions.

    Attributes:
        explore_ratio: fraction of worst wolves relocated per epoch.
        n_groups: number of competing groups."""

    explore_ratio: cm.Argument[float, (0.0, 1.0), 0.4]
    n_groups: cm.Argument[int, (2, 10), 5]

    def initialize(self, ctx: Context) -> None:
        """Seed the pack uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one diversity-enhanced grey-wolf generation.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        alpha, beta = x[order[0]], x[order[1]]

        # REVIEW(cmenlab): pop_size < n_groups leaves empty groups and best_index
        # REVIEW(cmenlab): raises ValueError (tested) -> use min(n_groups, n).
        groups = np.array_split(rng.permutation(n), self.n_groups)
        guides = np.empty_like(x)
        for group in groups:
            best = group[int(cm.best_index(f[group], ctx.sense))]
            guides[group] = x[best]

        a = self.CONTROL_A_START - self.CONTROL_A_START * e / ctx.epochs
        a_mat, c_mat = self.coefficients(rng, n, 3, ndim, a)
        new_x = self.grouped(x, alpha, beta, guides, a_mat, c_mat)

        n_migrate = int(self.explore_ratio * n)
        low, high = self.bounds(bounds)
        if n_migrate > 0:
            worst = order[-n_migrate:]
            new_x[worst] = rng.uniform(low, high, (n_migrate, ndim))

        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

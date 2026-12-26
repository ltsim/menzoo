"""ImprovedSailfishOptimizer"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.sfo.operators import (
    SailfishOptimizerOperatorMixin,
)

__all__ = ["ImprovedSailfishOptimizer"]


@cm.template
class ImprovedSailfishOptimizer(SailfishOptimizerOperatorMixin):
    """Improved sailfish optimizer.

    Shadravan, S., Naji, H. R., & Bardsiri, V. K. (2019). The Sailfish
    Optimizer. *Engineering Applications of Artificial Intelligence*, 80,
    20-34.

    Differs from
    `SailfishOptimizer` by replacing the linear
    attack-power decay with the adaptive schedule
    $atk = 4 (1 - t) + 0.5 t$ and dropping the ``AP``/``epsilon``
    arguments, so exploitation grows as the run progresses.

    Attributes:
        pp: sardine fraction of the population."""

    pp: cm.Argument[float, (0.0, 1.0), 0.1]

    def initialize(self, ctx: Context) -> None:
        """Seed the school uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one improved sailfish generation.

        As`evolve` but with the adaptive attack
        power $atk = 4 (1 - t) + 0.5 t$.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        t = e / ctx.epochs
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        f = cm.cast(pop.F[:n], float)
        best = x[order[0]]
        atk = self.POWER_GAIN * (1.0 - t) + self.POWER_TAIL * t
        injure = np.abs(f - f[order[0]]) / (np.abs(f).max() + 1e-12)
        elite = best  # one elite sailfish guides every sailfish
        low, high = self.bounds(bounds)
        n_sf = max(1, int(n * (1.0 - self.pp)))
        # sailfish are the fittest rows and sardines the rest; each keeps its row
        ranked, hurt = x[order], injure[order]
        sf_x = self.attack(ranked[:n_sf], best, elite, hurt[:n_sf, None], atk)
        sd_x = self.evade(ranked[n_sf:], best, rng.random((n - n_sf, ndim)), atk)
        new_x = np.empty_like(x)
        new_x[order] = np.vstack([sf_x, sd_x])
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

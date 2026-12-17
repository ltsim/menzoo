"""WhaleFruitFlyOptimizationAlgorithm"""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.swarm.foa.operators import (
    FruitFlyOptimizationAlgorithmOperatorMixin,
)

__all__ = ["WhaleFruitFlyOptimizationAlgorithm"]


@cm.template
class WhaleFruitFlyOptimizationAlgorithm(FruitFlyOptimizationAlgorithmOperatorMixin):
    """Whale Fruit-fly Optimization Algorithm.

    Fan, Y., et al. (2020). Boosted hunting-based fruit fly optimization
    and advances in real-world problems. *Expert Systems with
    Applications*, 159, 113502.

    Fruit-fly smell search driven by whale-hunting dynamics
    (`foa_whale`): encircle/search versus spiral attack around the
    best smell."""

    def initialize(self, ctx: Context) -> None:
        """Seed the swarm uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one whale fruit-fly generation.

        Args:
            e: current epoch index (drives the control parameter).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        gbest = x[int(cm.best_index(f, ctx.sense))]
        low, high = self.bounds(bounds)

        a_lin = self.CONTROL_SCALE - self.CONTROL_SCALE * e / ctx.epochs
        r = rng.random(n)
        avec = self.CONTROL_SCALE * a_lin * r - a_lin
        cvec = self.CONTROL_SCALE * r
        xref = x[rng.integers(0, n, n)]
        cand = self.foa_whale(
            x, gbest, xref, avec, cvec, rng.random(n), rng.uniform(-1.0, 1.0, n)
        )
        cand = self.norm_adjacent(cand, low, high)
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

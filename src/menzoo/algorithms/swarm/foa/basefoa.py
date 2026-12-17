"""DevelopedFruitFlyOptimizationAlgorithm"""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.swarm.foa.operators import (
    FruitFlyOptimizationAlgorithmOperatorMixin,
)

__all__ = ["DevelopedFruitFlyOptimizationAlgorithm"]


@cm.template
class DevelopedFruitFlyOptimizationAlgorithm(
    FruitFlyOptimizationAlgorithmOperatorMixin
):
    """Developed Fruit-fly Optimization Algorithm.

    Pan, W.-T. (2012). A new fruit fly optimization algorithm: taking the
    financial distress model as an example. *Knowledge-Based Systems*, 26,
    69-74.

    Same osphresis/vision cycle as
    `FruitFlyOptimizationAlgorithm` with a shrinking search radius
    ``c`` that focuses the swarm as the run progresses.

    Attributes:
        shrink: per-run shrink factor for the smell radius."""

    shrink: cm.Argument[float, (0.0, 1.0), 0.9]

    def initialize(self, ctx: Context) -> None:
        """Seed the swarm uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one developed fruit-fly generation.

        Args:
            e: current epoch index (shrinks the smell radius).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        low, high = self.bounds(bounds)
        c = float(self.shrink) ** (e / max(ctx.epochs, 1))
        jitter = c * rng.random() * rng.standard_normal((n, ndim)) * (high - low)
        cand = self.norm_adjacent(self.foa_smell(x, jitter), low, high)
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

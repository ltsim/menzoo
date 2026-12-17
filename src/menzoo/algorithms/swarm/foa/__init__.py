"""Fruit-fly Optimization Algorithm (FOA) family.

Implements the fruit-fly optimization algorithm of Pan (2012), a developed
variant with a shrinking osphresis radius, and a whale-hunting variant. The
fruit-fly metaphor: each fly first searches by *osphresis* (smell) around
its position, then the swarm gathers by *vision* toward the best smell.
The developed variant shrinks the smell radius over the run; the whale
variant replaces the smell step with whale-hunting dynamics (encircle or
spiral attack around the best smell).

Operator inventory (all vectorized):

* `foa_smell`
  — the
  osphresis jitter step (``@cm.vectorize``).
* `foa_whale`
  — the
  whale-style update (``@cm.precompile``, parallel).
* `norm_adjacent`
  — the
  wrap-around mapping rule (plain helper).
*``greedy``/``clip``/``bounds``/``uniform``— inherited elitist
  selection, bound repair, box expansion and seeding from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Pan, W.-T. (2012). A new fruit fly optimization algorithm.
*Knowledge-Based Systems*, 26, 69-74."""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.swarm.foa.basefoa import (
    DevelopedFruitFlyOptimizationAlgorithm,
)
from menzoo.algorithms.swarm.foa.operators import (
    FruitFlyOptimizationAlgorithmOperatorMixin,
)
from menzoo.algorithms.swarm.foa.whalefoa import (
    WhaleFruitFlyOptimizationAlgorithm,
)

__all__ = [
    "DevelopedFruitFlyOptimizationAlgorithm",
    "FruitFlyOptimizationAlgorithm",
    "FruitFlyOptimizationAlgorithmOperatorMixin",
    "WhaleFruitFlyOptimizationAlgorithm",
]


@cm.template
class FruitFlyOptimizationAlgorithm(FruitFlyOptimizationAlgorithmOperatorMixin):
    """Fruit-fly Optimization Algorithm.

    Pan, W.-T. (2012). A new fruit fly optimization algorithm: taking the
    financial distress model as an example. *Knowledge-Based Systems*, 26,
    69-74.

    The reference variant: each fly searches by osphresis around its
    position with Gaussian smell jitter (`foa_smell`), then the swarm
    gathers by vision around the best smell."""

    def initialize(self, ctx: Context) -> None:
        """Seed the swarm uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one fruit-fly generation: osphresis then vision.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        low, high = self.bounds(bounds)
        jitter = rng.random((n, ndim)) * rng.standard_normal((n, ndim)) * (high - low)
        cand = self.norm_adjacent(self.foa_smell(x, jitter), low, high)
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

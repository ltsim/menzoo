"""Tuna swarm optimization (TSO) family.

Implements the tuna swarm optimization of Xie et al. (2021). Tunas forage
in two coordinated patterns chosen per individual: parabolic schooling
around the leading tuna, or a spiral forage around it. The search weight
``alpha`` decays over the run, shifting the swarm from wide spiral
exploration to tight parabolic exploitation.

Operator inventory:

* `forage`
  — parabolic school
  versus spiral forage around the best (``@cm.precompile``, parallel over
  tunas).
*``uniform``/``bounds``/``clip``/``greedy``— inherited seeding,
  bound expansion, bound repair and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Xie, L., et al. (2021). Tuna swarm optimization: A novel swarm
intelligence-based metaheuristic algorithm for global optimization.
*Computational Intelligence and Neuroscience*, 2021."""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.swarm.tso.operators import (
    TunaSwarmOptimizationOperatorMixin,
)

__all__ = [
    "TunaSwarmOptimization",
    "TunaSwarmOptimizationOperatorMixin",
]


@cm.template
class TunaSwarmOptimization(TunaSwarmOptimizationOperatorMixin):
    """Tuna swarm optimization.

    Xie, L., et al. (2021). Tuna swarm optimization: A novel swarm
    intelligence-based metaheuristic algorithm for global optimization.
    *Computational Intelligence and Neuroscience*, 2021.

    The reference variant: parabolic and spiral foraging around the leading
    tuna through`forage`with the search weight
    $alpha = 1 - 0.5 t$."""

    def initialize(self, ctx: Context) -> None:
        """Seed the school uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one tuna generation.

                Samples the school step draws, spiral parameters and pattern
                selectors, then forages through`forage`with weight
                $alpha = 1 - 0.5 t$; candidates are clipped and selected with
        ``greedy``.

                Args:
                    e: current epoch index (drives the weight decay).
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        t = e / ctx.epochs
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = x[order[0]]
        low, high = self.bounds(bounds)
        new_x = self.forage(
            x,
            best,
            rng.random((n, ndim)),
            1.0 - self.ALPHA_DECAY * t,
            rng.uniform(-1.0, 1.0, n),
            rng.random(n),
        )
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

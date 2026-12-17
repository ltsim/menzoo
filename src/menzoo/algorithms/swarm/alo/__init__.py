"""Ant lion optimizer (ALO) family.

Models the hunting pit of antlions: ants perform a shrinking random walk
around a roulette-selected antlion, while the elite antlion biases every
walk. The metaphor is the pit-building trap of the antlion larva; the
balance is the linearly shrinking walk radius (exploitation) against the
uniformly re-selected traps and the ants' random walks (exploration). The
developed variant strengthens elitism by pulling losing ants halfway toward
the elite.

Operator inventory (all vectorized):

* `alo_walk`
  -- the random walk around
  the elite and the selected antlion (``@cm.vectorize``).
*``greedy``/``clip``/``uniform``/``bounds``-- inherited elitist
  selection, bound repair, seeding and bound expansion from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Mirjalili, S. (2015). The ant lion optimizer. *Advances in
Engineering Software*, 83, 80-98."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.alo.basealo import DevelopedAntLionOptimizer
from menzoo.algorithms.swarm.alo.operators import (
    AntLionOptimizerOperatorMixin,
)

__all__ = [
    "AntLionOptimizer",
    "AntLionOptimizerOperatorMixin",
    "DevelopedAntLionOptimizer",
]


@cm.template
class AntLionOptimizer(AntLionOptimizerOperatorMixin):
    """Ant lion optimizer (ALO).

    Mirjalili, S. (2015). The ant lion optimizer. *Advances in Engineering
    Software*, 83, 80-98. Ants random-walk around roulette-selected
    antlions; the elite antlion influences every walk."""

    def initialize(self, ctx: Context) -> None:
        """Seed the ants uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one ALO epoch: select traps, walk, greedy select.

        Pipeline: roulette-select an antlion per ant by inverse fitness,
        shrink the walk radius linearly, accumulate the random walk, average
        the elite and selected walks, then greedily keep the winners.

        Args:
            e: current epoch index (sets the shrink radius).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        elite = cm.cast(x[order[0]], float)
        f = cm.cast(pop.F[:n], float)
        span = float(np.max(f) - np.min(f)) + 1e-12
        if str(ctx.sense).lower().startswith("max"):
            prob = (f - np.min(f) + 1e-12) / span
        else:
            prob = (np.max(f) - f + 1e-12) / span
        prob = prob / (np.sum(prob) + 1e-12)
        guide = x[rng.choice(n, n, p=prob)]
        shrink = (1.0 - e / ctx.epochs) * np.ones(n)
        steps = np.cumsum(rng.choice([-1.0, 1.0], (n, ndim)), axis=1)
        cand = self.alo_walk(
            elite[None, :], guide, shrink[:, None], steps / max(ndim, 1)
        )
        low, high = self.bounds(bounds)
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

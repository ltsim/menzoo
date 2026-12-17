"""Swarm robotics search and rescue (SRSR) family.

Implements the seek-and-repel soldier routing heuristic (mealpy). A swarm
of rescue agents balances attraction toward the best-known location with
repulsion from the worst-known location, with a search strength ``alpha``
that decays over the run. This is the collection's swarm-robotics search
and rescue entry.

Operator inventory:

* `seek_repel`
  —
  attraction to the best minus repulsion from the worst
  (``@cm.vectorize``).
*``uniform``/``bounds``/``clip``/``greedy``— inherited seeding,
  bound expansion, bound repair and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: mealpy (Thieu & Mirjalili). Seek and Repel Soldier Routing."""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.swarm.srsr.operators import (
    SwarmRoboticsSearchAndRescueOperatorMixin,
)

__all__ = [
    "SwarmRoboticsSearchAndRescue",
    "SwarmRoboticsSearchAndRescueOperatorMixin",
]


@cm.template
class SwarmRoboticsSearchAndRescue(SwarmRoboticsSearchAndRescueOperatorMixin):
    """Swarm robotics search and rescue (seek and repel soldier routing).

    mealpy (Thieu & Mirjalili). Seek and Repel Soldier Routing.

    The reference variant: agents seek the best solution and repel the
    worst through`seek_repel`with the strength
    $alpha = 1 - 0.5 t$."""

    def initialize(self, ctx: Context) -> None:
        """Seed the swarm uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one seek-and-repel generation.

                Samples the attraction/repulsion draws, moves the swarm through
        `seek_repel`with strength $alpha = 1 - 0.5 t$, then clips
                and selects with ``greedy``.

                Args:
                    e: current epoch index (drives the strength decay).
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        t = e / ctx.epochs
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best, worst = x[order[0]], x[order[-1]]
        low, high = self.bounds(bounds)
        new_x = self.seek_repel(
            x,
            best,
            worst,
            rng.random((n, ndim)),
            rng.random((n, ndim)),
            1.0 - self.ALPHA_DECAY * t,
        )
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

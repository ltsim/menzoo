"""Pathfinder algorithm (PFA) family.

Implements the pathfinder algorithm of Yapici & Cetinkaya (2019). The
population is a herd of followers led by a single pathfinder (the best
solution). Followers move toward the pathfinder with a cognitive step and
a vibration term that decays over the run; the pathfinder itself takes an
amplified vibration step. The movement strength is set by ``alpha`` and
``beta``.

Model: population-based herd with the pathfinder as shared memory.

Metaphor: in a herd the leader finds the path while the followers keep
formation, sensing each other through vibrations.

Balance: early large vibrations explore; as $1 - t$ shrinks, the pull
toward the pathfinder and the followers' convergence exploit.

Operator inventory:

* `follow`
  — follower update toward
  the pathfinder with a vibration term (``@cm.vectorize``; every gene is
  an elementwise function of the follower, the pathfinder, the vibration
  and the two scalar strengths).
*``uniform``/``clip``/``greedy``— inherited seeding, bound repair
  and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Yapici, H., & Cetinkaya, N. (2019). A new meta-heuristic
optimizer: Pathfinder algorithm. *Applied Soft Computing*, 78, 545-568."""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.swarm.pfa.operators import (
    PathfinderAlgorithmOperatorMixin,
)

__all__ = [
    "PathfinderAlgorithm",
    "PathfinderAlgorithmOperatorMixin",
]


@cm.template
class PathfinderAlgorithm(PathfinderAlgorithmOperatorMixin):
    """Pathfinder algorithm.

    Yapici, H., & Cetinkaya, N. (2019). A new meta-heuristic optimizer:
    Pathfinder algorithm. *Applied Soft Computing*, 78, 545-568.

    The reference variant: the best row is the pathfinder, followers move
    through `follow`
      , and the
    pathfinder takes an amplified vibration step $pf + 2 * vib$.

    Attributes:
        alpha: cognitive-step strength.
        beta: vibration-step strength."""

    alpha: cm.Argument[float, (0.5, 3.0), 1.0]
    beta: cm.Argument[float, (0.5, 3.0), 1.0]

    def initialize(self, ctx: Context) -> None:
        """Seed the herd uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one pathfinder generation.

        Pipeline: draw the decaying vibrations and the two random
        matrices, apply
        `follow`
          , update the
        pathfinder with an amplified vibration step, clip and keep the
        elitist winners.

        Args:
            e: current epoch index (drives the vibration decay).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        pf = cm.cast(x[order[0]], float)
        t = e / ctx.epochs
        vib = (1.0 - t) * rng.standard_normal((n, bounds.ndim))
        low, high = self.bounds(bounds)
        new_x = self.follow(
            x,
            pf,
            float(self.alpha),
            float(self.beta),
            rng.random((n, bounds.ndim)),
            rng.random((n, bounds.ndim)),
            vib,
        )
        new_x[order[0]] = pf + vib[order[0]] * self.PATHFINDER_SCALE
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

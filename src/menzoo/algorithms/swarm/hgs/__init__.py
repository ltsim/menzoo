"""Hunger games search (HGS) family.

Implements the hunger games search of Yang et al. (2021). Every agent is
an animal whose behaviour is driven by a *hunger* signal: hungrier agents
explore, satisfied agents follow the best solution. The hunger weight
``w1`` shrinks the agent's own position and ``w2`` scales the pull toward
the global best, while an exponentially decayed ``e_fac`` term and a
shrinking Gaussian/random variation term supply the jitter. A single
threshold $l_factor / 20$ decides, per agent, whether the "hungry"
($2 * hungry + 1$) or "satisfied" ($1 - hungry$) profile is used.

Model: population-based forager with only implicit positional memory.

Metaphor: animals compete for food; the hungriest search widely, the fed
converge on the best feeding site.

Balance: exploration is the random variation term plus the 1 - hungry
profile; exploitation is the $w2 * (best - X)$ pull, whose effect grows
as hunger normalizes over the run.

Operator inventory:

* `hunger`
  — hunger-weighted move
  toward the best (``@cm.precompile(parallel=True)``; independent rows,
  but per-agent hunger weights rule out a plain elementwise ufunc).
*``uniform``/``clip``/``greedy``— inherited seeding, bound repair
  and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Yang, Y., Chen, H., Heidari, A. A., & Gandomi, A. H. (2021).
Hunger games search: Visions, conception, implementation, deep analysis,
perspectives, and towards real-world applications. *Computers &
Structures*, 252, 106571."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.hgs.operators import (
    HungerGamesSearchOperatorMixin,
)

__all__ = [
    "HungerGamesSearch",
    "HungerGamesSearchOperatorMixin",
]


@cm.template
class HungerGamesSearch(HungerGamesSearchOperatorMixin):
    """Hunger games search.

    Yang, Y., Chen, H., Heidari, A. A., & Gandomi, A. H. (2021). Hunger
    games search: Visions, conception, implementation, deep analysis,
    perspectives, and towards real-world applications. *Computers &
    Structures*, 252, 106571.

    The reference variant: normalized hunger weights ``w1``/``w2`` and the
    decayed ``e_fac`` drive every agent through
    `hunger`
      , with a Gaussian
    variation term scaled by the ``pup`` amplitude.

    Attributes:
        pup: amplitude of the shrinking random variation term.
        l_factor: hunger threshold factor
            ($l_factor / 20$ hungry probability)."""

    pup: cm.Argument[float, (0.0, 0.5), 0.03]
    l_factor: cm.Argument[float, (1.0, 20.0), 10.0]

    def initialize(self, ctx: Context) -> None:
        """Seed the agents uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one hunger games generation.

        Pipeline: normalize hunger from the fitness spread, draw the
        weight profiles and variation terms, apply
        `hunger`
          , clip and keep the
        elitist winners.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        best = np.asarray(x[order[0]], dtype=float)
        t = e / ctx.epochs
        hungry = np.abs(f - f[order[0]]) + 1e-12
        hungry = hungry / (np.max(hungry) + 1e-12)
        w1 = np.where(
            rng.random(n) < float(self.l_factor) / self.THRESHOLD_DIVISOR,
            hungry * self.HUNGER_SCALE + 1.0,
            1.0 - hungry,
        )
        w2 = self.HUNGER_SCALE * (1.0 - np.exp(-hungry)) * rng.random(n)
        e_fac = (1.0 - t) * (2.0 * rng.random(n) - 1.0)
        r = rng.standard_normal((n, bounds.ndim)) * self.VARIATION_SCALE
        shrink = rng.random((n, bounds.ndim)) * float(self.pup) * self.SHRINK_SCALE
        low, high = self.bounds(bounds)
        new_x = self.hunger(x, best, w1, w2, e_fac, r, shrink)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

"""Artificial rabbits optimization (ARO) family.

Models the survival strategies of rabbits: detour foraging (moving toward a
random mate's position while dodging predators) and random hiding (dashing
into one of the burrows dug around their own position). The metaphor is
rabbit feeding-and-evasion behaviour; the balance is the energy factor
$A = 4 (1 - t) ln(1/r)$, which starts large (detour foraging, exploration)
and decays to drive the switch to random hiding (exploitation).

Operator inventory (all vectorized):

* `aro_detour`
  -- the
  Levy-scaled detour-foraging update (``@cm.vectorize``).
* `aro_hide`
  -- the
  random-hiding update (``@cm.vectorize``).
*``greedy``/``clip``/``levy``/``uniform``/``bounds``-- inherited
  elitist selection, bound repair, Levy steps, seeding and bound expansion
  from [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Wang, L., et al. (2022). Artificial rabbits optimization: a new
bio-inspired metaheuristic algorithm for solving engineering problems.
*Engineering Applications of Artificial Intelligence*, 114, 105082."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.aro.operators import (
    ArtificialRabbitsOptimizationOperatorMixin,
)

__all__ = [
    "ArtificialRabbitsOptimization",
    "ArtificialRabbitsOptimizationOperatorMixin",
]


@cm.template
class ArtificialRabbitsOptimization(ArtificialRabbitsOptimizationOperatorMixin):
    """Artificial rabbits optimization (ARO).

    Wang, L., et al. (2022). Artificial rabbits optimization: a new
    bio-inspired metaheuristic algorithm for solving engineering problems.
    *Engineering Applications of Artificial Intelligence*, 114, 105082.
    A single energy factor switches between detour foraging and random
    hiding as the run progresses."""

    def initialize(self, ctx: Context) -> None:
        """Seed the rabbits uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one ARO epoch: energy-gated detour or hiding.

                Pipeline: compute the energy factor ``A``, then detour-forage with a
                Levy step when $A > 1$ or dig a random burrow and hide when
        ``A <= 1``; greedily keep the winners.

                Args:
                    e: current epoch index (decays the energy factor).
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        t = e / ctx.epochs
        x = cm.cast(pop.X[:n], float)
        low, high = self.bounds(bounds)
        energy = self.ENERGY_SCALE * (1.0 - t) * np.log(1.0 / max(rng.random(), 1e-12))
        energy_vec = np.full(n, energy)
        mates = x[rng.integers(0, n, n)]
        levy = self.levy(rng, (n, ndim))
        if energy > 1.0:
            cand = self.aro_detour(x, mates, energy_vec[:, None], levy)
        else:
            burrows = rng.uniform(low, high, (n, ndim))
            hide = rng.random(n)
            cand = self.aro_hide(x, burrows, hide[:, None])
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

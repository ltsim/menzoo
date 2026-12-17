"""Tug of war optimization (TWO) family.

**Model.** Each candidate is a team whose weight is derived from its
fitness; every epoch a team is dragged by the heavier teams it is losing
to, then boundary-repaired toward the best team.

**Metaphor.** A tug of war: a lighter team is pulled toward heavier
teams; the pull strength scales with the weight difference and a small
random wobble perturbs the rope.

**Balance.** The pull factor $alpha ** (e + 1)$ decays geometrically
(exploration to exploitation) while the friction ``muy_k`` and the noise
amplitude ``beta`` set how far a team is dragged; heavier weight means
worse fitness under mealpy's ``exp(-(F - max) / (max - min))``
convention.

**Operators.** `pull`
  (the
population-coupled tug step,``@cm.precompile(parallel=True)``),
`friction_weights`
  (the mealpy
weight map,``@staticmethod``) and
`tug`
  (the pull plus
boundary-repair orchestration,``@staticmethod``) plus the inherited
globals ``self.uniform``,``self.clip``,``self.greedy``,``self.bounds``,
``self.oppose`` and ``self.levy``.

**Reference.** Kaveh, A., & Zolghadr, A. (2017). Tug of war
optimization: a new physics-based metaheuristic. *Iran University of
Science and Technology*."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.physics.two.improvedtwo import (
    EnhancedTugOfWarOptimization,
)
from menzoo.algorithms.physics.two.levytwo import (
    LevyFlightTugOfWarOptimization,
)
from menzoo.algorithms.physics.two.operators import (
    TugOfWarOptimizationOperatorMixin,
)
from menzoo.algorithms.physics.two.oppotwo import (
    OppositionBasedTugOfWarOptimization,
)

__all__ = [
    "EnhancedTugOfWarOptimization",
    "LevyFlightTugOfWarOptimization",
    "OppositionBasedTugOfWarOptimization",
    "TugOfWarOptimization",
    "TugOfWarOptimizationOperatorMixin",
]


@cm.template
class TugOfWarOptimization(TugOfWarOptimizationOperatorMixin):
    """Tug of war optimization.

        Kaveh, A., & Zolghadr, A. (2017). Tug of war optimization: a new
        physics-based metaheuristic. *Iran University of Science and
        Technology*.

        The reference variant: team weights follow mealpy's
    ``exp(-(F - max) / (max - min))`` convention, the tug is applied once
        per epoch, and the weights are refreshed at epoch end.

    Attributes:
        weight: Friction weight of each team derived from fitness."""

    weight: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the teams and reset the friction weights.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.weight = np.full(
            pop.size, 1.0 / pop.size + self.FRICTION_FLOOR, dtype=float
        )

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one tug of war generation.

        In order: compute the friction weights, apply the tug
        (`tug`), clip and greedily select, then refresh the stored
        weights.

        Args:
            e: current epoch index (drives the pull factor).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        low, high = self.bounds(bounds)
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        w = self.friction_weights(rng, self.cost(f, ctx.sense), n)
        new_x = self.tug(rng, x, w, e, low, high, x[int(order[0])])
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
        self.weight = self.friction_weights(
            rng, self.cost(cm.cast(pop.F[:n], float), ctx.sense), n
        )

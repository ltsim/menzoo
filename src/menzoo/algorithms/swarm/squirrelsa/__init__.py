"""Squirrel search algorithm (SSA) family.

Implements the squirrel search algorithm of Jain, Singh & Rani (2019).
Flying squirrels glide between trees ranked by food quality: each squirrel
glides toward an assigned food source with gliding constant ``gc``, which
is the balance between the pull of good trees and aerodynamic drift. With
predator probability ``predator_prob`` a startled squirrel relocates to a
random position in the box.

Operator inventory:

* `glide`
  — gliding step toward
  the assigned food source (``@cm.vectorize``).
*``uniform``/``bounds``/``clip``/``greedy``— inherited seeding,
  bound expansion, bound repair and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Jain, M., Singh, V., & Rani, A. (2019). A novel nature-inspired
algorithm for optimization: Squirrel search algorithm. *Swarm and
Evolutionary Computation*, 44, 148-175."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.squirrelsa.operators import (
    SquirrelSearchAlgorithmOperatorMixin,
)

__all__ = [
    "SquirrelSearchAlgorithm",
    "SquirrelSearchAlgorithmOperatorMixin",
]


@cm.template
class SquirrelSearchAlgorithm(SquirrelSearchAlgorithmOperatorMixin):
    """Squirrel search algorithm.

    Jain, M., Singh, V., & Rani, A. (2019). A novel nature-inspired
    algorithm for optimization: Squirrel search algorithm. *Swarm and
    Evolutionary Computation*, 44, 148-175.

    The reference variant: squirrels glide toward ranked food sources
    through`glide`; with ``predator_prob`` a squirrel relocates to a
    uniformly random position.

    Attributes:
        n_food_sources: number of ranked food sources.
        predator_prob: relocation probability per squirrel.
        gliding_constant: glide gain ``gc``."""

    n_food_sources: cm.Argument[int, (1, 10), 4]
    predator_prob: cm.Argument[float, (0.0, 1.0), 0.1]
    gliding_constant: cm.Argument[float, (0.0, 5.0), 1.9]

    def initialize(self, ctx: Context) -> None:
        """Seed the squirrels uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one squirrel-search generation.

                Assigns each squirrel a ranked food source, glides through
        `glide`, relocates startled squirrels to random positions,
                then clips and selects with ``greedy``.

                Args:
                    e: current epoch index.
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        nf = min(int(self.n_food_sources), n)
        targets = np.empty_like(x)
        for i in range(n):
            targets[i] = x[order[i % nf]]
        low, high = self.bounds(bounds)
        new_x = self.glide(
            x, targets, float(self.gliding_constant), rng.random((n, ndim))
        )
        scare = rng.random(n) < float(self.predator_prob)
        fresh = rng.uniform(low, high, (n, ndim))
        new_x = np.where(scare[:, None], fresh, new_x)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

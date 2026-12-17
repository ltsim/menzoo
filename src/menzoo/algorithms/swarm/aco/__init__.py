"""Continuous ant colony optimization (ACO) family.

Implements a continuous adaptation of the ant system of Dorigo, Maniezzo
& Colorni (1996). A solution archive carries pheromone weights that
evaporate by ``evaporation`` and are reinforced by fitness rank; new ants
are Gaussian samples around archive members, chosen proportionally to the
pheromone and spread by ``q`` times the population standard deviation.
This is the balance between pheromone-guided exploitation and
distribution-wide exploration.

Operator inventory:

* `sample`
  — Gaussian-kernel
  sample around archive means (``@cm.vectorize``).
*``uniform``/``bounds``/``clip``/``greedy``— inherited seeding,
  bound expansion, bound repair and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Dorigo, M., Maniezzo, V., & Colorni, A. (1996). Ant System:
Optimization by a colony of cooperating agents. *IEEE Transactions on
Systems, Man, and Cybernetics - Part B*, 26(1), 29-41."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.aco.operators import (
    AntColonyOptimizationOperatorMixin,
)

__all__ = [
    "AntColonyOptimization",
    "AntColonyOptimizationOperatorMixin",
]


@cm.template
class AntColonyOptimization(AntColonyOptimizationOperatorMixin):
    """Continuous ant colony optimization.

    Dorigo, M., Maniezzo, V., & Colorni, A. (1996). Ant System:
    Optimization by a colony of cooperating agents. *IEEE Transactions on
    Systems, Man, and Cybernetics - Part B*, 26(1), 29-41.

    Continuous adaptation (distinct from ACOR): the solution archive
    pheromone decays by ``evaporation`` and is reinforced by fitness rank,
    and new ants are Gaussian samples around pheromone-weighted archive
    members with spread ``q`` through`sample`.

    Attributes:
        evaporation: pheromone evaporation rate.
        q: spread multiplier for the archive variance.
        pheromone: archive weight per ant; evaporated and rank-reinforced."""

    evaporation: cm.Argument[float, (0.0, 1.0), 0.1]
    q: cm.Argument[float, (0.0, 5.0), 1.0]

    pheromone: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the colony uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one continuous ant generation.

        Updates the rank-reinforced pheromone, samples archive members with
        probability proportional to the pheromone, builds the Gaussian
        spread and draws new ants through`sample`; candidates are
        clipped and selected with ``greedy``.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        ph = cm.cast(self.pheromone)
        if ph.shape != (n,):
            ph = np.ones(n)
        ranks = np.empty(n)
        for k, idx in enumerate(order):
            ranks[idx] = n - k
        ph = (1.0 - float(self.evaporation)) * ph + ranks / n
        self.pheromone = ph
        w = ph / ph.sum()
        pick = rng.choice(n, size=n, p=w)
        means = x[pick]
        sig = float(self.q) * np.std(x, axis=0, keepdims=True).repeat(n, axis=0) + 1e-12
        low, high = self.bounds(bounds)
        new_x = self.sample(means, sig, rng.standard_normal((n, ndim)))
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

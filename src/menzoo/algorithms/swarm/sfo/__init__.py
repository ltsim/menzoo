"""Sailfish optimizer (SFO) family.

Implements the sailfish optimizer of Shadravan, Naji & Bardsiri (2019). A
group of sailfish hunts a school of sardines: the fastest sailfish forms an
elite that attacks the school with power ``AP`` while injured sardines
(those farthest in fitness from the current best) are the most likely
prey. A fraction ``pp`` of the population acts as the sardine school whose
members flee toward the best solution. The balance shifts from exploration
to exploitation as the attack power and sardine fraction decay over the
run.

Operator inventory:

* `attack`
  — sailfish strike scaled
  by prey injury and attack power (``@cm.vectorize``).
* `evade`
  — sardine escape toward the
  best solution (``@cm.vectorize``).
*``uniform``/``bounds``/``clip``/``greedy``— inherited seeding,
  bound expansion, bound repair and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Shadravan, S., Naji, H. R., & Bardsiri, V. K. (2019). The
Sailfish Optimizer: A novel nature-inspired metaheuristic for solving
constrained engineering optimization problems. *Engineering Applications
of Artificial Intelligence*, 80, 20-34."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.sfo.improvedsfo import ImprovedSailfishOptimizer
from menzoo.algorithms.swarm.sfo.operators import (
    SailfishOptimizerOperatorMixin,
)

__all__ = [
    "ImprovedSailfishOptimizer",
    "SailfishOptimizer",
    "SailfishOptimizerOperatorMixin",
]


@cm.template
class SailfishOptimizer(SailfishOptimizerOperatorMixin):
    """Sailfish optimizer.

    Shadravan, S., Naji, H. R., & Bardsiri, V. K. (2019). The Sailfish
    Optimizer: A novel nature-inspired metaheuristic for solving
    constrained engineering optimization problems. *Engineering
    Applications of Artificial Intelligence*, 80, 20-34.

    The reference variant: an elite of sailfish attacks the school through
    `attack`while the sardine fraction $1 - pp$ escapes through
    `evade`; the attack power $atk = AP * (1 - 2 t epsilon)$ decays
    over the run.

    Attributes:
        pp: sardine fraction of the population.
        AP: initial attack power.
        epsilon: attack-power decay coefficient."""

    pp: cm.Argument[float, (0.0, 1.0), 0.1]
    AP: cm.Argument[float, (0.0, 10.0), 4.0]
    epsilon: cm.Argument[float, (0.0, 1.0), 0.0001]

    def initialize(self, ctx: Context) -> None:
        """Seed the school uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one sailfish generation.

        Computes the attack power, prey-injury weights and elite ranking,
        then attacks with the sailfish head through`attack`and lets
        the sardine tail escape through`evade`; the combined school
        is clipped and selected with ``greedy``.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        t = e / ctx.epochs
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        f = cm.cast(pop.F[:n], float)
        best = x[order[0]]
        atk = self.AP * (1.0 - self.ATTACK_SLOPE * t * self.epsilon)
        injure = np.abs(f - f[order[0]]) / (np.abs(f).max() + 1e-12)
        elite = best  # one elite sailfish guides every sailfish
        low, high = self.bounds(bounds)
        n_sf = max(1, int(n * (1.0 - self.pp)))
        # sailfish are the fittest rows and sardines the rest; each keeps its row
        ranked, hurt = x[order], injure[order]
        sf_x = self.attack(ranked[:n_sf], best, elite, hurt[:n_sf, None], atk)
        sd_x = self.evade(ranked[n_sf:], best, rng.random((n - n_sf, ndim)), atk)
        new_x = np.empty_like(x)
        new_x[order] = np.vstack([sf_x, sd_x])
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

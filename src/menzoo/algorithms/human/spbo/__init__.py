"""Student psychology based optimization (SPBO).

Implements the student psychology based optimizer of Das et al. (2020).
Each student improves according to a psychological profile: the best
students exploit around the class best, good students balance the class
best against the class mean, and average students follow the mean (or
stay put). The original profile is drawn per epoch; the developed
variant sorts the class into fixed thirds and adds Gaussian steps and
random restarts. The blend of best-guided exploitation with mean-guided
exploration is the algorithm's balance.

Operator inventory:

* `spbo_update`
  —
  the profile-based student update (``@cm.vectorize``, pure elementwise
  math).
*``greedy``/``clip``/``bounds``/``uniform``— inherited elitist
  selection, bound repair, bound expansion, and uniform seeding from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
---------
Das, B., Mukherjee, V., & Das, D. (2020). Student psychology based
optimization algorithm: a new population based optimization algorithm
for solving optimization problems. *Advances in Engineering Software*,
146, 102804."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.human.spbo.devspbo import (
    DevelopedStudentPsychologyBasedOptimization,
)
from menzoo.algorithms.human.spbo.operators import (
    StudentPsychologyBasedOptimizationOperatorMixin,
)

__all__ = [
    "DevelopedStudentPsychologyBasedOptimization",
    "StudentPsychologyBasedOptimization",
    "StudentPsychologyBasedOptimizationOperatorMixin",
]


@cm.template
class StudentPsychologyBasedOptimization(
    StudentPsychologyBasedOptimizationOperatorMixin
):
    """Student psychology based optimization.

    Das, B., Mukherjee, V., & Das, D. (2020). Student psychology based
    optimization algorithm. *Advances in Engineering Software*, 146,
    102804.

    Best students exploit around the global best, good students balance
    best/mean guidance, average students follow the mean."""

    def initialize(self, ctx: Context) -> None:
        """Seed the class uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one student-psychology generation.

        Pipeline: read positions and order, set the best student to
        profile 0 and the earlier half (excluding the best) to profile 1,
        draw a random peer and randoms, compute the update, then restart
        the average students that stayed put.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = x[order[0]]
        mean = np.mean(x, axis=0)
        mid = int(rng.integers(1, n - 1)) if n > 2 else 1
        best_idx = int(order[0])
        mode = np.full(n, 2.0)
        mode[best_idx] = 0.0
        for i in range(n):
            if i != best_idx and i < mid:
                mode[i] = 1.0
        peer = x[rng.integers(0, n, n)]
        r1 = rng.random((n, ndim))
        r2 = rng.random(n)
        new_x = self.spbo_update(x, gbest, mean, peer, r1, r2[:, None], mode[:, None])

        fresh = ctx.bounds.sample(rng, n)
        new_x = np.where((mode == 2.0)[:, None] & (r1 <= self.FRESH_COIN), fresh, new_x)
        low, high = self.bounds(bounds)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

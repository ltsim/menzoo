"""Social ski-driver optimization (SSDO).

Implements the social ski-driver optimizer of Tharwat & Gabel (2020).
Each agent is a downhill skier whose velocity blends two pulls: the sine
or cosine of a random angle toward its own personal best, and the same
trigonometric factor toward the mean of the three best agents. New
positions take a Gaussian-scaled step from the current point plus the
velocity, so the search balances a persistent personal-best memory
(exploitation) with the best-agents mean (exploration).

Operator inventory:

* `ssdo_velocity`
  — the
  velocity blend (``@cm.vectorize``, pure elementwise math).
*``greedy``/``clip``/``bounds``— inherited elitist selection,
  bound repair, and bound expansion from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
---------
Tharwat, A., & Gabel, T. (2020). Parameters optimization of support
vector machines for imbalanced data using social ski driver algorithm.
*Neural Computing and Applications*, 32(11), 6925-6938."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.human.ssdo.operators import (
    SocialSkiDriverOptimizationOperatorMixin,
)

__all__ = [
    "SocialSkiDriverOptimization",
    "SocialSkiDriverOptimizationOperatorMixin",
]


@cm.template
class SocialSkiDriverOptimization(SocialSkiDriverOptimizationOperatorMixin):
    """Social ski-driver optimization.

    Tharwat, A., & Gabel, T. (2020). Parameters optimization of support
    vector machines for imbalanced data using social ski driver
    algorithm. *Neural Computing and Applications*, 32(11), 6925-6938.

    Velocities blend sine/cosine pulls toward personal bests and the
    mean of the three best agents, added to a Gaussian step from the
    current position.

    Attributes:
        local: Personal-best position remembered by each skier."""

    local: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the skiers uniformly and remember their first positions.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.local = cm.cast(pop.X[: pop.size], float).copy()

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one social ski-driver generation.

        Pipeline: read positions and memory, decay ``c``, draw the
        trigonometric factor, compute velocities, take a Gaussian step,
        clip, update personal bests for improvers, and greedy-select.

        Args:
            e: current epoch index (drives the ``c`` schedule).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        local = cm.cast(self.local)
        if local.shape != (n, ndim):
            local = x.copy()
        c = self.CONTROL_MAX - e * (self.CONTROL_MAX / ctx.epochs)
        pos_mean = np.mean(x[order[: self.ELITE_COUNT]], axis=0)
        r1, r2 = float(rng.uniform()), float(rng.uniform())
        trig = (np.sin(r1) if r2 <= self.TRIGGER_COIN else np.cos(r1)) * np.ones(n)
        vel = self.ssdo_velocity(x, local, pos_mean, c, trig[:, None])
        new_x = rng.standard_normal((n, ndim)) * x + rng.uniform(0.0, 1.0, (n, 1)) * vel
        low, high = self.bounds(bounds)
        new_x = self.clip(new_x, low, high)
        n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
        n_pop.compute << new_x
        win = cm.is_best((n_pop.F, pop.F), ctx.sense).ravel().astype(int)
        local[win] = x[win]
        self.local = local
        self.greedy(ctx.buff, pop, new_x, ctx.sense)

"""Pigeon-inspired optimization (PIO) family.

Implements the pigeon-inspired optimization of Duan & Qiao (2014). Pigeons
navigate with a map-and-compass operator during the first half of the run
and switch to a landmark operator afterwards. The compass phase steers the
flock toward the fitness-weighted centre with a compass factor ``R``; the
landmark phase halves the flock by rank each epoch and steers the
survivors toward their weighted centre. This is the balance between broad
exploration and refined exploitation.

Operator inventory:

* `compass`
  — map-and-compass
  velocity update (``@cm.vectorize``).
* `landmark`
  — landmark
  steering of survivors (``@cm.vectorize``).
*``uniform``/``bounds``/``clip``/``greedy``— inherited seeding,
  bound expansion, bound repair and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Duan, H., & Qiao, P. (2014). Pigeon-inspired optimization: a
new swarm intelligence optimizer for air robot path planning.
*International Journal of Intelligent Computing and Cybernetics*, 7(1),
24-37."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.pio.operators import (
    PigeonInspiredOptimizationOperatorMixin,
)

__all__ = [
    "PigeonInspiredOptimization",
    "PigeonInspiredOptimizationOperatorMixin",
]


@cm.template
class PigeonInspiredOptimization(PigeonInspiredOptimizationOperatorMixin):
    """Pigeon-inspired optimization.

    Duan, H., & Qiao, P. (2014). Pigeon-inspired optimization: a new swarm
    intelligence optimizer for air robot path planning. *International
    Journal of Intelligent Computing and Cybernetics*, 7(1), 24-37.

    The reference variant: map-and-compass flight for the first half of the
    run through`compass`, then the landmark phase halves the flock
    by rank each epoch and steers survivors through`landmark`.

    Attributes:
        R: compass factor.
        vel: per-pigeon velocity used by the map-and-compass phase."""

    R: cm.Argument[float, (0.0, 1.0), 0.2]

    vel: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the flock uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one pigeon generation.

                Builds the fitness-weighted centre; in the compass phase updates
                velocities through`compass`and steps the flock, otherwise
                halves the flock by rank and steers survivors through
        `landmark`; candidates are clipped and selected with
        ``greedy``.

                Args:
                    e: current epoch index (selects the navigation phase).
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        t = e / ctx.epochs
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        w = (f.max() - f + 1e-12) if ctx.sense == "min" else (f - f.min() + 1e-12)
        w = w / w.sum()
        centre = np.sum(x * w[:, None], axis=0)
        low, high = self.bounds(bounds)
        v0 = cm.cast(self.vel)
        vel = v0 if v0.shape == (n, ndim) else np.zeros((n, ndim))
        if t < self.COMPASS_PHASE_END:
            new_v = self.compass(x, vel, centre, float(self.R))
            self.vel = new_v
            new_x = x + new_v
        else:
            keep = max(2, n // 2)
            surv = order[:keep]
            sc = np.sum(x[surv] * (w[surv] / w[surv].sum())[:, None], axis=0)
            moved = self.landmark(x[surv], sc, rng.random((keep, ndim)))
            new_x = x.copy()
            new_x[surv] = moved
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

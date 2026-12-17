"""Wind driven optimization (WDO) family.

**Model.** Each candidate is an air parcel with a stored velocity; every
epoch the parcel accelerates along the pressure gradient toward the
best-pressure parcel, deflected by the Coriolis term, and its velocity is
clamped.

**Metaphor.** Atmospheric motion: air moves from high to low pressure
(``gbest - x``), friction ($(1 - alpha) V$) and gravity
(``-g x``) slow it, and the Coriolis force (``c V_other``) deflects it.

**Balance.** The pressure-gradient coefficient $coef_a = (1 - 1/rank) rt$
is near zero for the best parcels and larger for the worst, and the
inertia $1 - alpha$ keeps momentum, so early epochs explore broadly and
the clamped velocity ``+/- max_v`` tightens the search late.

**Operators.** `push`
  (the
pressure-gradient velocity update,``@cm.precompile``) plus the inherited
globals ``self.uniform``,``self.clip``,``self.greedy`` and
``self.bounds``.

**Reference.** Bayraktar, Z., Komurcu, M., & Werner, D. H. (2010). Wind
driven optimization (WDO) for electromagnetic applications. *Proceedings
of the 2010 IEEE Antennas and Propagation Society International
Symposium*."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.physics.wdo.operators import (
    WindDrivenOptimizationOperatorMixin,
)

__all__ = [
    "WindDrivenOptimization",
    "WindDrivenOptimizationOperatorMixin",
]


@cm.template
class WindDrivenOptimization(WindDrivenOptimizationOperatorMixin):
    """Wind driven optimization.

    Bayraktar, Z., Komurcu, M., & Werner, D. H. (2010). Wind driven
    optimization (WDO) for electromagnetic applications. *Proceedings of
    the 2010 IEEE Antennas and Propagation Society International
    Symposium*.

    Air parcels accelerate along the pressure gradient toward the
    best-pressure parcel with Coriolis deflection and a clamped velocity.

    Attributes:
        rt: pressure-gradient coefficient scaling.
        g_c: gravitational constant.
        alp: inertia-loss coefficient ``alpha``.
        c_e: Coriolis coefficient ``c``.
        max_v: velocity clamp.
        vel: Stored velocity of each air parcel."""

    rt: cm.Argument[int, (1, 4), 3]
    g_c: cm.Argument[float, (0.0, 1.0), 0.2]
    alp: cm.Argument[float, (0.0, 1.0), 0.4]
    c_e: cm.Argument[float, (0.0, 1.0), 0.4]
    max_v: cm.Argument[float, (0.0, 1.0), 0.3]

    vel: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the air parcels and their initial velocities.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        n, ndim = pop.size, ctx.bounds.ndim
        self.uniform(pop, ctx)
        low, high = self.bounds(ctx.bounds)
        self.vel = np.asarray(float(self.max_v) * ctx.rng.uniform(low, high, (n, ndim)))

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one wind driven generation.

                In order: build the rank-based pressure-gradient and friction
                coefficients, sample one Coriolis dimension per row, apply the
        `push` velocity update (storing the new velocity), then
                clip and greedily select.

                Args:
                    e: current epoch index (WDO is epoch-independent).
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        _ = e
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = np.asarray(x[int(order[0])], dtype=float)
        vel = cm.cast(self.vel, float)
        if vel.shape != (n, ndim):
            low0, high0 = self.bounds(bounds)
            vel = np.asarray(float(self.max_v) * rng.uniform(low0, high0, (n, ndim)))
        rand_dim = rng.integers(0, ndim, n)
        ranks = np.empty(n, dtype=float)
        for pos, idx in enumerate(order):
            ranks[int(idx)] = float(pos + 1)
        coef_a = (1.0 - 1.0 / ranks) * float(self.rt)
        new_vel = np.empty_like(vel)
        new_x = self.push(
            x,
            vel,
            gbest,
            np.asarray(vel[np.arange(n), rand_dim], dtype=float),
            np.asarray(coef_a, dtype=float),
            np.asarray(ranks, dtype=float),
            float(self.alp),
            float(self.g_c),
            float(self.c_e),
            float(self.max_v),
            new_vel,
        )
        self.vel = np.asarray(new_vel, dtype=float)
        low, high = self.bounds(bounds)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

"""Salp swarm optimization (SSO) family.

Implements the salp swarm optimization of Shehadeh et al. (2021), the
sperm-swarm / salp-chain swimmer behind this collection's salp entry. Each
salp carries a velocity that decays by a damping factor and is pulled
toward the leading salp by a random step, giving momentum-based
exploitation with decaying exploration. The velocity persists across
epochs as a model variable.

Operator inventory:

* `swim`
  — velocity-damped swim
  toward the leader (``@cm.vectorize``).
*``uniform``/``bounds``/``clip``/``greedy``— inherited seeding,
  bound expansion, bound repair and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Shehadeh, H. A., et al. (2021). Sperm swarm optimization
algorithm for optimizing wireless sensor network deployment. *Journal of
Ambient Intelligence and Humanized Computing*."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.sso.operators import (
    SalpSwarmOptimizationOperatorMixin,
)

__all__ = [
    "SalpSwarmOptimization",
    "SalpSwarmOptimizationOperatorMixin",
]


@cm.template
class SalpSwarmOptimization(SalpSwarmOptimizationOperatorMixin):
    """Salp swarm optimization (sperm-swarm / salp-chain swimmer).

    Shehadeh, H. A., et al. (2021). Sperm swarm optimization algorithm for
    optimizing wireless sensor network deployment. *Journal of Ambient
    Intelligence and Humanized Computing*.

    The reference variant: the swimmer velocity decays by
    $damp = 0.9 (1 - 0.5 t)$ and is refreshed toward the leader through
    `swim`; the resulting step is stored as the next velocity.

    Attributes:
        vel: per-salp velocity stored from the last swim displacement."""

    vel: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the swarm and zero the velocity field.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.vel = np.zeros((pop.size, ctx.bounds.ndim))

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one salp generation.

                Reads the persistent velocity, swims toward the leader through
        `swim`with damping $0.9 (1 - 0.5 t)$, stores the raw
                displacement as the next velocity, then clips and selects with
        ``greedy``.

                Args:
                    e: current epoch index (drives the damping).
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        t = e / ctx.epochs
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = x[order[0]]
        v0 = cm.cast(self.vel)
        vel = v0 if v0.shape == (n, ndim) else np.zeros((n, ndim))
        low, high = self.bounds(bounds)
        new_x = self.swim(
            x,
            best,
            vel,
            rng.random((n, ndim)),
            self.SWIM_DAMPING * (1.0 - self.SWIM_DECAY * t),
        )
        self.vel = new_x - x
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

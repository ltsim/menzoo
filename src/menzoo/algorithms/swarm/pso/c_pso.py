"""ChaosParticleSwarmOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.pso.operators import (
    ParticleSwarmOptimizationOperatorMixin,
)

__all__ = ["ChaosParticleSwarmOptimization"]


@cm.template
class ChaosParticleSwarmOptimization(ParticleSwarmOptimizationOperatorMixin):
    """Chaotic particle swarm optimization.

    Kennedy & Eberhart (1995), with the inertia weight modulated by a
    logistic chaotic sequence (see
    `ParticleSwarmOptimization`).

    Differs from
    `ParticleSwarmOptimization` in that a scalar
    chaotic state advances each epoch and the inertia is
    $w_base * (0.5 + c)$, adding ergodic exploration to the flight.

    Attributes:
        w_base: base inertia weight.
        c1: cognitive acceleration coefficient.
        c2: social acceleration coefficient.
        vel: per-particle velocity, zeroed on seeding and clamped each epoch.
        pbest: personal-best position of each particle.
        pbest_f: personal-best fitness of each particle.
        gbest: historical global-best position, refreshed when improved.
        gbest_f: fitness of the historical global best.
        ch: logistic-map chaotic state driving the inertia weight."""

    w_base: cm.Argument[float, (0.0, 1.5), 0.729]
    c1: cm.Argument[float, (0.0, 4.0), 1.49445]
    c2: cm.Argument[float, (0.0, 4.0), 1.49445]
    vel: cm.Variable[np.ndarray]
    pbest: cm.Variable[np.ndarray]
    pbest_f: cm.Variable[np.ndarray]
    gbest: cm.Variable[np.ndarray]
    gbest_f: cm.Variable[float]
    ch: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the swarm, the memory and the chaotic state.

        Pipeline: seed uniformly, zero the velocities, copy the initial
        personal bests, set the historical global best and seed the
        chaotic state at ``0.7``.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << ctx.bounds.sample(ctx.rng, pop.size)
        self.vel = np.zeros((pop.size, ctx.bounds.ndim), dtype=float)
        self.pbest = cm.cast(pop.X[: pop.size], float).copy()
        self.pbest_f = cm.cast(pop.F[: pop.size], float).copy()
        best_idx = int(cm.best_index(cm.cast(self.pbest_f), ctx.sense))
        self.gbest = cm.cast(self.pbest)[best_idx].copy()
        self.gbest_f = float(cm.cast(self.pbest_f)[best_idx])
        self.ch = np.full((1,), self.CHAOS_SEED, dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one chaotic PSO generation.

        Pipeline: advance the logistic chaotic state, derive the inertia
        weight, read the global best, update the velocities through
        `velocity`
          , clamp
        them, move and score the swarm while tracking personal bests, then
        refresh the historical global best.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        c = float(cm.cast(self.ch)[0])
        c = 4.0 * c * (1.0 - c)
        c = min(max(c, 1e-12), 1.0 - 1e-12)
        self.ch = np.full((1,), c, dtype=float)
        w = float(self.w_base) * (0.5 + c)
        x = cm.cast(pop.X[:n], float)
        gb = np.asarray(
            np.asarray(self.pbest)[
                int(cm.best_index(np.asarray(self.pbest_f), ctx.sense))
            ],
            dtype=float,
        )
        if cm.cast(self.vel).shape != (n, bounds.ndim):
            self.vel = np.zeros((n, bounds.ndim), dtype=float)
            self.pbest = x.copy()
            self.pbest_f = cm.cast(pop.F[:n], float).copy()
            best_idx = int(cm.best_index(cm.cast(self.pbest_f), ctx.sense))
            self.gbest = cm.cast(self.pbest)[best_idx].copy()
            self.gbest_f = float(cm.cast(self.pbest_f)[best_idx])
        low, high = self.bounds(bounds)
        vmax = (high - low) * self.VELOCITY_CLAMP + 1e-12
        v = self.velocity(
            x,
            cm.cast(self.vel),
            cm.cast(self.pbest),
            gb,
            w,
            float(self.c1),
            float(self.c2),
            rng.random((n, bounds.ndim)),
            rng.random((n, bounds.ndim)),
        )
        self.vel = np.clip(v, -vmax, vmax)
        new_x = self.clip(x + cm.cast(self.vel), low, high)
        self.pbest, self.pbest_f = self._track_bests(
            pop,
            new_x,
            cm.cast(self.pbest),
            cm.cast(self.pbest_f),
            ctx.sense,
        )
        pbest_fitness = cm.cast(self.pbest_f)
        best_idx = int(cm.best_index(pbest_fitness, ctx.sense))
        best_fitness = float(pbest_fitness[best_idx])
        if self.beats(best_fitness, float(cm.cast(self.gbest_f)), ctx.sense):
            self.gbest = cm.cast(self.pbest)[best_idx].copy()
            self.gbest_f = best_fitness

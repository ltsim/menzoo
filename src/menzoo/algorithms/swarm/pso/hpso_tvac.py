"""HierarchicalParticleSwarmOptimizationTimeVaryingAccelerationCoefficients"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.pso.operators import (
    ParticleSwarmOptimizationOperatorMixin,
)

__all__ = ["HierarchicalParticleSwarmOptimizationTimeVaryingAccelerationCoefficients"]


@cm.template
class HierarchicalParticleSwarmOptimizationTimeVaryingAccelerationCoefficients(
    ParticleSwarmOptimizationOperatorMixin
):
    """Hierarchical PSO with time-varying acceleration coefficients.

    Ratnaweera, A., Halgamuge, S. K., & Watson, H. C. (2004).
    Self-organizing hierarchical particle swarm optimizer with
    time-varying acceleration coefficients. *IEEE Transactions on
    Evolutionary Computation*, 8(3), 240-255.

    Differs from
    `ParticleSwarmOptimization` in that the cognitive
    coefficient decays (``c1_max -> c1_min``) and the social coefficient
    grows (``c2_min -> c2_max``) linearly over the run, shifting the swarm
    from personal exploration to social convergence.

    Attributes:
        w: inertia weight.
        c1_max: initial cognitive acceleration coefficient.
        c1_min: final cognitive acceleration coefficient.
        c2_max: final social acceleration coefficient.
        c2_min: initial social acceleration coefficient.
        vel: per-particle velocity, zeroed on seeding and clamped each epoch.
        pbest: personal-best position of each particle.
        pbest_f: personal-best fitness of each particle.
        gbest: historical global-best position, refreshed when improved.
        gbest_f: fitness of the historical global best."""

    w: cm.Argument[float, (0.0, 1.5), 0.729]
    c1_max: cm.Argument[float, (0.0, 4.0), 2.5]
    c1_min: cm.Argument[float, (0.0, 4.0), 0.5]
    c2_max: cm.Argument[float, (0.0, 4.0), 2.5]
    c2_min: cm.Argument[float, (0.0, 4.0), 0.5]
    vel: cm.Variable[np.ndarray]
    pbest: cm.Variable[np.ndarray]
    pbest_f: cm.Variable[np.ndarray]
    gbest: cm.Variable[np.ndarray]
    gbest_f: cm.Variable[float]

    def initialize(self, ctx: Context) -> None:
        """Seed the swarm and initialize the memory.

        Pipeline: seed uniformly, zero the velocities, copy the initial
        personal bests and set the historical global best.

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

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one time-varying-coefficient PSO generation.

        Pipeline: evaluate the time-varying coefficients, read the global
        best, update the velocities through
        `velocity`
          , clamp
        them, move and score the swarm while tracking personal bests, then
        refresh the historical global best.

        Args:
            e: current epoch index (drives the coefficient schedule).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        t = e / ctx.epochs
        c1 = float(self.c1_max) - (float(self.c1_max) - float(self.c1_min)) * t
        c2 = float(self.c2_min) + (float(self.c2_max) - float(self.c2_min)) * t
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
        # REVIEW(cmenlab): from memory of Ratnaweera et al. (2004), check the paper:
        # REVIEW(cmenlab): HPSO-TVAC has no inertia term and re-initialises stalled
        # REVIEW(cmenlab): velocities; neither is done here.
        v = self.velocity(
            x,
            cm.cast(self.vel),
            cm.cast(self.pbest),
            gb,
            float(self.w),
            c1,
            c2,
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

"""ComprehensiveLearningParticleSwarmOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.pso.operators import (
    ParticleSwarmOptimizationOperatorMixin,
)

__all__ = ["ComprehensiveLearningParticleSwarmOptimization"]


@cm.template
class ComprehensiveLearningParticleSwarmOptimization(
    ParticleSwarmOptimizationOperatorMixin
):
    """Comprehensive-learning particle swarm optimization.

    Liang, J. J., Qin, A. K., Suganthan, P. N., & Baskar, S. (2006).
    Comprehensive learning particle swarm optimizer for global
    optimization of multimodal functions. *IEEE Transactions on
    Evolutionary Computation*, 10(3), 281-295.

    Differs from
    `ParticleSwarmOptimization` in that the cognitive
    exemplar is built dimension-by-dimension from other particles'
    personal bests with probability ``pc``; the social term is then applied
    to that exemplar with coefficient ``c_coef``.

    Attributes:
        w: inertia weight.
        c_coef: acceleration coefficient applied to the exemplar.
        pc: per-dimension exemplar-learning probability.
        vel: per-particle velocity, zeroed on seeding and clamped each epoch.
        pbest: personal-best position of each particle.
        pbest_f: personal-best fitness of each particle.
        gbest: historical global-best position, refreshed when improved.
        gbest_f: fitness of the historical global best."""

    w: cm.Argument[float, (0.0, 1.5), 0.729]
    c_coef: cm.Argument[float, (0.0, 4.0), 1.49445]
    pc: cm.Argument[float, (0.0, 1.0), 0.3]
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
        """Run one comprehensive-learning PSO generation.

        Pipeline: build the per-dimension exemplar by sampling other
        particles' personal bests, read the global best, update the
        velocities through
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
        x = cm.cast(pop.X[:n], float)
        pb = cm.cast(self.pbest)
        exempl = pb.copy()
        # REVIEW(cmenlab): from memory of Liang et al. (2006), check the paper: CLPSO
        # REVIEW(cmenlab): has no gbest term and keeps exemplars for a refresh gap;
        # REVIEW(cmenlab): here gbest is used and exemplars are redrawn each epoch.
        # REVIEW(cmenlab): This is also a per-gene Python loop -> vectorise before
        # REVIEW(cmenlab): porting.
        for i in range(n):
            for j in range(bounds.ndim):
                if rng.random() < float(self.pc):
                    exempl[i, j] = pb[rng.integers(0, n), j]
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
            exempl,
            gb,
            float(self.w),
            float(self.c_coef),
            float(self.c_coef),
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

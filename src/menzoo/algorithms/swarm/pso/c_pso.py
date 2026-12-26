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

    Feng, Y., Teng, G. F., Wang, A. X., & Yao, Y. M. (2007). Chaotic
    inertia weight in particle swarm optimization. *Second International
    Conference on Innovative Computing, Information and Control (ICICIC
    2007)*, 475-475.

    Liu, B., Wang, L., Jin, Y. H., Tang, F., & Huang, D. X. (2005).
    Improved particle swarm optimization combined with chaos. *Chaos,
    Solitons & Fractals*, 25(5), 1261-1271.

    Differs from
    `ParticleSwarmOptimization` in that a scalar
    chaotic state from the logistic map advances each epoch and drives a
    chaotic inertia weight $w = (0.9 - 0.4) * (1 - t) + 0.4 * c$, bounded
    in $[0.4, 0.9]$.

    Attributes:
        c1: cognitive acceleration coefficient.
        c2: social acceleration coefficient.
        vel: per-particle velocity, zeroed on seeding and clamped each epoch.
        pbest: personal-best position of each particle.
        pbest_f: personal-best fitness of each particle.
        gbest: historical global-best position, refreshed when improved.
        gbest_f: fitness of the historical global best.
        ch: logistic-map chaotic state driving the inertia weight."""

    c1: cm.Argument[float, (0.0, 4.0), 1.49445]
    c2: cm.Argument[float, (0.0, 4.0), 1.49445]
    vel: cm.Variable[np.ndarray]
    pbest: cm.Variable[np.ndarray]
    pbest_f: cm.Variable[np.ndarray]
    gbest: cm.Variable[np.ndarray]
    gbest_f: cm.Variable[float]
    ch: cm.Variable[np.ndarray]

    @staticmethod
    def _sample_chaos_seed(rng: np.random.Generator) -> float:
        """Draw a logistic-map seed avoiding fixed points ``{0.25, 0.5, 0.75}``."""
        while True:
            c = float(rng.uniform(1e-6, 1.0 - 1e-6))
            if all(abs(c - fp) > 1e-6 for fp in (0.25, 0.5, 0.75)):
                return c

    def initialize(self, ctx: Context) -> None:
        """Seed the swarm, the memory and the chaotic state.

        Pipeline: seed uniformly, zero the velocities, copy the initial
        personal bests, set the historical global best and sample a
        chaotic seed from ``ctx.rng`` avoiding ``{0.25, 0.5, 0.75}``.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << ctx.bounds.sample(ctx.rng, pop.size)
        self.vel = np.zeros((pop.size, ctx.bounds.ndim), dtype=float)
        self.pbest = cm.cast(pop.X[: pop.size], float).copy()
        self.pbest_f = cm.cast(pop.F[: pop.size], float).copy()
        best_idx = self.safe_best_index(cm.cast(self.pbest_f), ctx.sense)
        self.gbest = cm.cast(self.pbest)[best_idx].copy()
        self.gbest_f = float(cm.cast(self.pbest_f)[best_idx])
        self.ch = np.full((1,), self._sample_chaos_seed(ctx.rng), dtype=float)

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
        t = e / max(ctx.epochs - 1, 1)
        w = (0.9 - 0.4) * (1.0 - t) + 0.4 * c
        x = cm.cast(pop.X[:n], float)
        if cm.cast(self.vel).shape != (n, bounds.ndim):
            self.vel = np.zeros((n, bounds.ndim), dtype=float)
            self.pbest = x.copy()
            self.pbest_f = cm.cast(pop.F[:n], float).copy()
            best_idx = self.safe_best_index(cm.cast(self.pbest_f), ctx.sense)
            self.gbest = cm.cast(self.pbest)[best_idx].copy()
            self.gbest_f = float(cm.cast(self.pbest_f)[best_idx])
        gb = np.asarray(
            np.asarray(self.pbest)[
                self.safe_best_index(np.asarray(self.pbest_f), ctx.sense)
            ],
            dtype=float,
        )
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
        best_idx = self.safe_best_index(pbest_fitness, ctx.sense)
        best_fitness = float(pbest_fitness[best_idx])
        if self.beats(best_fitness, float(cm.cast(self.gbest_f)), ctx.sense):
            self.gbest = cm.cast(self.pbest)[best_idx].copy()
            self.gbest_f = best_fitness

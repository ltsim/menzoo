"""PhasorParticleSwarmOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.pso.operators import (
    ParticleSwarmOptimizationOperatorMixin,
)

__all__ = ["PhasorParticleSwarmOptimization"]


@cm.template
class PhasorParticleSwarmOptimization(ParticleSwarmOptimizationOperatorMixin):
    """Phasor particle swarm optimization.

        Ghasemi, M., et al. (2019). Phasor particle swarm optimization: a
        simple and efficient variant of PSO. *Soft Computing*, 23(19),
        9701-9718.

        Differs from
        `ParticleSwarmOptimization` in that the random
        coefficients are replaced by phasor angles: with per-particle angle
    ``d``, $ee = |cos d|^aa$ and $tt = |sin d|^bb$ where $aa = 2 sin d$
        and $bb = 2 cos d$; the angles advance by
        $|cos d + sin d| * 2 pi$ mod $2 pi$ and the velocity limit
        oscillates as $|cos d|^2 * span$. Particles move under free flight
        so the cognitive term ``pbest - x`` remains active.

    Attributes:
        vel: per-particle velocity drawn uniformly on seeding.
        pbest: personal-best position of each particle.
        pbest_f: personal-best fitness of each particle.
        gbest: historical global-best position, refreshed when improved.
        gbest_f: fitness of the historical global best.
        delta: per-particle phasor angle, advanced each epoch."""

    vel: cm.Variable[np.ndarray]
    pbest: cm.Variable[np.ndarray]
    pbest_f: cm.Variable[np.ndarray]
    gbest: cm.Variable[np.ndarray]
    gbest_f: cm.Variable[float]
    delta: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the swarm, the velocities and the phasor angles.

        Pipeline: seed uniformly, draw the initial velocities and phasor
        angles uniformly, copy the personal bests and set the global best.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << ctx.bounds.sample(ctx.rng, pop.size)
        low, high = self.bounds(ctx.bounds)
        self.vel = ctx.rng.uniform(
            -0.5 * (high - low), 0.5 * (high - low), (pop.size, ctx.bounds.ndim)
        )
        self.pbest = cm.cast(pop.X[: pop.size], float).copy()
        self.pbest_f = cm.cast(pop.F[: pop.size], float).copy()
        self.delta = ctx.rng.uniform(0.0, 2.0 * np.pi, pop.size)
        best_idx = self.safe_best_index(cm.cast(self.pbest_f), ctx.sense)
        self.gbest = cm.cast(self.pbest)[best_idx].copy()
        self.gbest_f = float(cm.cast(self.pbest_f)[best_idx])

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one phasor PSO generation.

        Pipeline: read the current phasor angles and the global best,
        compute the phasor coefficients and the oscillating velocity
        limits, update the velocities through
        `phasor`
          , advance the
        angles, move and greedily accept the new positions, refresh the
        personal/global bests and preserve the global best on the final
        epoch.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        if cm.cast(self.vel).shape != (n, bounds.ndim):
            low0, high0 = self.bounds(bounds)
            self.vel = rng.uniform(
                -0.5 * (high0 - low0), 0.5 * (high0 - low0), (n, bounds.ndim)
            )
            self.pbest = x.copy()
            self.pbest_f = cm.cast(pop.F[:n], float).copy()
            self.delta = rng.uniform(0.0, 2.0 * np.pi, n)
            best_idx = self.safe_best_index(cm.cast(self.pbest_f), ctx.sense)
            self.gbest = cm.cast(self.pbest)[best_idx].copy()
            self.gbest_f = float(cm.cast(self.pbest_f)[best_idx])
        low, high = self.bounds(bounds)
        span = high - low
        delta = cm.cast(self.delta, float)
        aa = 2.0 * np.sin(delta)
        bb = 2.0 * np.cos(delta)
        ee = np.maximum(np.abs(np.cos(delta)), 1e-12) ** aa
        tt = np.maximum(np.abs(np.sin(delta)), 1e-12) ** bb
        gb = np.asarray(
            np.asarray(self.pbest)[
                self.safe_best_index(np.asarray(self.pbest_f), ctx.sense)
            ],
            dtype=float,
        )
        vmax = (np.abs(np.cos(delta)) ** 2)[:, None] * span + 1e-12
        v = self.phasor(x, cm.cast(self.pbest), gb, ee, tt, np.asarray(vmax))
        self.vel = v
        self.delta = (delta + np.abs(np.cos(delta) + np.sin(delta)) * 2.0 * np.pi) % (
            2.0 * np.pi
        )
        new_x = self.clip(x + v, low, high)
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

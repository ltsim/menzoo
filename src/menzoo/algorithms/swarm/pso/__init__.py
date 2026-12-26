"""Particle swarm optimization (PSO) family.

Implements the particle swarm optimizer of Kennedy & Eberhart (1995) and
four variants. Every particle flies with an inertia-weighted velocity plus
a cognitive pull toward its own best position and a social pull toward the
best position found by the swarm. The variants reshape the coefficients
(``PPSO`` replaces them with phasor angles,``HPSO_TVAC`` varies them over
time,``C_PSO`` modulates the inertia chaotically,``CL_PSO`` mixes
exemplars per dimension) while keeping the free-flight, memory-based
structure.

Model: population-based free-flight optimizer with personal bests
(``pbest``) and a historical global best (``gbest``) as explicit memory.

Metaphor: a flock of birds adjusts its velocity from its own experience
(cognitive) and its neighbours' success (social).

Balance: inertia and the random coefficients provide exploration; the
growing alignment of the personal and global bests drives convergence.

Operator inventory:

* `velocity`
  — standard
  inertia-weighted velocity update (``@cm.vectorize``; every gene is an
  elementwise function of the position, the velocity, the personal/global
  bests and the two random matrices).
* `velocity_cognitive`
  — exemplar-only velocity update without a global-best term
  (``@cm.vectorize``; used by ``CL_PSO``).
* `phasor`
  — phasor
  velocity update (``@cm.precompile(parallel=True)``; rows are
  independent, but the per-particle phasor coefficients ``ee``/``tt`` and
  the per-gene velocity limit rule out an elementwise ufunc).
* `safe_best_index` — find the best finite fitness index, ignoring
  ``NaN``/``inf`` (``@staticmethod``).
* `_track_bests` — score a
  moved block and update the personal bests with non-finite sanitization
  (``@staticmethod``; uses the kernel buffer, so it is orchestration
  rather than math).
*``uniform``/``clip``/``greedy``/``beats``—
  inherited seeding, bound repair, snapshot selection and the scalar
  improvement test from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

The standard variants keep a historical ``gbest`` separately from the
population best. ``solve`` returns the best solution scored during the
run, whether or not it is still in the final population.

Reference: Kennedy, J., & Eberhart, R. (1995). Particle swarm
optimization. *Proceedings of ICNN'95 - International Conference on
Neural Networks*, 4, 1942-1948."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.pso.c_pso import ChaosParticleSwarmOptimization
from menzoo.algorithms.swarm.pso.cl_pso import (
    ComprehensiveLearningParticleSwarmOptimization,
)
from menzoo.algorithms.swarm.pso.hpso_tvac import (
    HierarchicalParticleSwarmOptimizationTimeVaryingAccelerationCoefficients,
)
from menzoo.algorithms.swarm.pso.operators import (
    ParticleSwarmOptimizationOperatorMixin,
)
from menzoo.algorithms.swarm.pso.ppso import PhasorParticleSwarmOptimization

__all__ = [
    "ChaosParticleSwarmOptimization",
    "ComprehensiveLearningParticleSwarmOptimization",
    "HierarchicalParticleSwarmOptimizationTimeVaryingAccelerationCoefficients",
    "ParticleSwarmOptimization",
    "ParticleSwarmOptimizationOperatorMixin",
    "PhasorParticleSwarmOptimization",
]


@cm.template
class ParticleSwarmOptimization(ParticleSwarmOptimizationOperatorMixin):
    """Particle swarm optimization.

    Kennedy, J., & Eberhart, R. (1995). Particle swarm optimization.
    *Proceedings of ICNN'95 - International Conference on Neural
    Networks*, 4, 1942-1948.

    Shi, Y., & Eberhart, R. (1998). A modified particle swarm optimizer.
    *Proceedings of the 1998 IEEE International Conference on Evolutionary
    Computation*, 69-73.

    Eberhart, R., & Shi, Y. (2000). Comparing inertia weights and
    constriction factors in particle swarm optimization. *Proceedings of
    the 2000 Congress on Evolutionary Computation*, 1, 84-88.

    The reference variant: the inertia ``w`` and the cognitive/social
    coefficients ``c1``/``c2`` stay constant, velocities are clamped to
    $0.2 * span$.

    Attributes:
        w: inertia weight.
        c1: cognitive acceleration coefficient.
        c2: social acceleration coefficient.
        vel: per-particle velocity, zeroed on seeding and clamped each epoch.
        pbest: personal-best position of each particle.
        pbest_f: personal-best fitness of each particle.
        gbest: historical global-best position, refreshed when improved.
        gbest_f: fitness of the historical global best."""

    w: cm.Argument[float, (0.0, 1.5), 0.729]
    c1: cm.Argument[float, (0.0, 4.0), 1.49445]
    c2: cm.Argument[float, (0.0, 4.0), 1.49445]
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
        # Map non-finite fitnesses to worst value so NaN never poisons gbest.
        best_idx = self.safe_best_index(cm.cast(self.pbest_f), ctx.sense)
        self.gbest = cm.cast(self.pbest)[best_idx].copy()
        self.gbest_f = float(cm.cast(self.pbest_f)[best_idx])

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one standard PSO generation.

        Pipeline: read the historical global best, update the velocities
        through `velocity`
          ,
        clamp them, move and score the swarm while tracking personal
        bests, then refresh the historical global best.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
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
            float(self.w),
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

"""Quantum-behaved particle swarm optimization (QPSO) family.

Implements the quantum-behaved particle swarm optimization of Sun et al.
(2004). Each particle samples its next position from a quantum
wave-function distribution centered on a personal attractor
$p = phi pbest + (1 - phi) gbest$ with a characteristic length set by the
mean-best position ``mbest`` and the contraction-expansion coefficient
``beta``: $x' = p +- beta |mbest - x| ln(1/u)$. The personal best is
updated only when the sampled position improves the particle.

Metaphor
    A classical particle has a definite trajectory; a quantum-behaved one
    has a wave function, so its position is a random draw whose spread is
    the distance to the swarm's mean-best.``beta`` is the aperture of
    that wave function, shrinking over the run.

Balance
    Exploration comes from the logarithmic tail of the quantum sample
    (rare long jumps bounded by ``|mbest - x|``) and the per-gene fair
    sign; exploitation comes from the attractor pull toward
``pbest``/``gbest`` and the shrinking ``beta``.

Operator inventory (all vectorized):

* `sample`
  —
  the quantum-behaved position sample (``@cm.vectorize``).
*``greedy``/``clip``/``bounds``/``uniform``—
  inherited elitist selection, bound repair, bound expansion and seeding
  from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Sun, J., Feng, B., & Xu, W. (2004). Particle swarm optimization with
    particles having quantum behavior. *Proceedings of the 2004 Congress
    on Evolutionary Computation*, 1, 325-331."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.quantum.qpso.operators import (
    QuantumBehavedParticleSwarmOptimizationOperatorMixin,
)

__all__ = [
    "QuantumBehavedParticleSwarmOptimization",
    "QuantumBehavedParticleSwarmOptimizationOperatorMixin",
]


@cm.template
class QuantumBehavedParticleSwarmOptimization(
    QuantumBehavedParticleSwarmOptimizationOperatorMixin
):
    """Quantum-behaved particle swarm optimization.

    Sun, J., Feng, B., & Xu, W. (2004). Particle swarm optimization with
    particles having quantum behavior. *Proceedings of the 2004 Congress
    on Evolutionary Computation*, 1, 325-331.

    Each particle keeps a personal best ``pbest``; the swarm samples
    positions around the local attractor $phi pbest + (1 - phi) gbest$
    with logarithmic characteristic length, and ``pbest`` is updated only
    on improvement.

    Attributes:
        beta: contraction-expansion coefficient (shrinks over the run).
        pbest: personal-best position of each particle, updated on improvement.
        pbest_f: fitness of each personal best."""

    beta: cm.Argument[float, (0.0, 2.0), 0.75]

    pbest: cm.Variable[np.ndarray]
    pbest_f: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the swarm uniformly and record the initial personal bests.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.pbest = cm.cast(pop.X[: pop.size]).copy()
        self.pbest_f = cm.cast(pop.F[: pop.size], float).copy()

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one quantum-behaved particle swarm generation.

        The pipeline builds the mean-best position ``mbest`` and the local
        attractors, decays ``beta``, samples the next positions through
        `sample`
          ,
        moves every particle there, whether or not it improves, and updates
        ``pbest`` only where the new position is better.

        Args:
            e: current epoch index (drives the ``beta`` decay).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        t = e / ctx.epochs
        x = cm.cast(pop.X[:n], float)
        pb = cm.cast(self.pbest)
        pb_f = cm.cast(self.pbest_f, float)
        if pb.shape != (n, ndim):
            pb, pb_f = x.copy(), cm.cast(pop.F[:n], float).copy()

        def rank(fitness: np.ndarray) -> np.ndarray:
            """Order fitness for minimization, non-finite values last."""
            value = self.cost(fitness, ctx.sense)
            return np.where(np.isfinite(value), value, np.inf)

        best = pb[int(np.argmin(rank(pb_f)))]
        mbest = np.mean(pb, axis=0)
        phi = rng.random((n, ndim))
        attract = phi * pb + (1.0 - phi) * best
        beta = float(self.beta) * (1.0 - self.BETA_DECAY * t)
        low, high = self.bounds(bounds)
        signs = np.where(rng.random((n, ndim)) < self.SIGN_COIN, 1.0, -1.0)
        new_x = self.sample(x, attract, mbest, rng.random((n, ndim)), signs, beta)
        cand = self.clip(new_x, low, high)
        pop.compute << cand
        new_f = cm.cast(pop.F[:n], float).copy()
        improved = rank(new_f) < rank(pb_f)
        self.pbest = np.where(improved[:, None], cand, pb)
        self.pbest_f = np.where(improved, new_f, pb_f)

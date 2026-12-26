"""ComprehensiveLearningParticleSwarmOptimization"""

from typing import Literal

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

    Differs from `ParticleSwarmOptimization` in that:

    * No global-best term is used in the velocity update (Eq. 5):
      $V' = w * V + c * r * (pbest_{f_i} - X)$.
    * Each particle has a heterogeneous learning probability (Eq. 8):
      $P_{c_i} = 0.05 + 0.45 * (exp(10 i / (n - 1)) - 1) / (exp(10) - 1)$.
    * For each dimension, the exemplar index is chosen by binary
      tournament among the other particles (excluding ``i``); if no
      dimension learns from another particle, one random dimension is
      forced to do so.
    * Exemplars are kept until a particle fails to improve its personal
      best for ``m`` consecutive epochs (refreshing gap, default ``7``).
    * Inertia weight ``w`` decreases linearly from ``0.9`` to ``0.4``.
    * Particles fly unconstrained; out-of-bounds particles skip fitness
      evaluation until they return inside the box.

    Attributes:
        c_coef: acceleration coefficient applied to the exemplar.
        m: refreshing gap (epochs without improvement before redrawing
            exemplar indices).
        pos: unconstrained per-particle positions.
        vel: per-particle velocity, zeroed on seeding and clamped each epoch.
        pbest: personal-best position of each particle.
        pbest_f: personal-best fitness of each particle.
        gbest: historical global-best position, refreshed when improved.
        gbest_f: fitness of the historical global best.
        exempl_idx: exemplar particle index per ``(particle, dim)``.
        stagnation: consecutive non-improving epochs per particle."""

    c_coef: cm.Argument[float, (0.0, 4.0), 1.49445]
    m: cm.Argument[int, (1, 50), 7]
    pos: cm.Variable[np.ndarray]
    vel: cm.Variable[np.ndarray]
    pbest: cm.Variable[np.ndarray]
    pbest_f: cm.Variable[np.ndarray]
    gbest: cm.Variable[np.ndarray]
    gbest_f: cm.Variable[float]
    exempl_idx: cm.Variable[np.ndarray]
    stagnation: cm.Variable[np.ndarray]

    @staticmethod
    def _learning_probs(n: int) -> np.ndarray:
        """Compute heterogeneous ``P_c_i`` (Liang et al., 2006, Eq. 8)."""
        denom = max(n - 1, 1)
        return 0.05 + 0.45 * (np.exp(10.0 * np.arange(n) / denom) - 1.0) / (
            np.exp(10.0) - 1.0
        )

    @staticmethod
    def _select_exemplar(
        i: int,
        n: int,
        ndim: int,
        pbest_f: np.ndarray,
        pc_i: float,
        rng: np.random.Generator,
        sense: Literal["min", "max"],
    ) -> np.ndarray:
        """Build exemplar indices for particle ``i`` via binary tournament."""
        out = np.full(ndim, i, dtype=int)
        if n <= 1:
            return out
        worst = np.inf if sense == "min" else -np.inf
        clean_f = np.where(np.isfinite(pbest_f), pbest_f, worst)
        learn = rng.random(ndim) < pc_i
        if not np.any(learn):
            learn[int(rng.integers(0, ndim))] = True
        k = int(np.sum(learn))
        c1 = rng.integers(0, n - 1, size=k)
        c1 = np.where(c1 >= i, c1 + 1, c1)
        c2 = rng.integers(0, n - 1, size=k)
        c2 = np.where(c2 >= i, c2 + 1, c2)
        better = (
            clean_f[c1] <= clean_f[c2] if sense == "min" else clean_f[c1] >= clean_f[c2]
        )
        out[learn] = np.where(better, c1, c2)
        return out

    def _init_exemplars(
        self,
        n: int,
        ndim: int,
        pbest_f: np.ndarray,
        rng: np.random.Generator,
        sense: Literal["min", "max"],
    ) -> np.ndarray:
        """Initialize exemplar indices for the entire swarm."""
        pc = self._learning_probs(n)
        exempl_idx = np.empty((n, ndim), dtype=int)
        for i in range(n):
            exempl_idx[i] = self._select_exemplar(
                i, n, ndim, pbest_f, float(pc[i]), rng, sense
            )
        return exempl_idx

    def initialize(self, ctx: Context) -> None:
        """Seed the swarm, memory, exemplars and stagnation counters.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << ctx.bounds.sample(ctx.rng, pop.size)
        n = pop.size
        ndim = ctx.bounds.ndim
        self.pos = cm.cast(pop.X[:n], float).copy()
        self.vel = np.zeros((n, ndim), dtype=float)
        self.pbest = cm.cast(pop.X[:n], float).copy()
        self.pbest_f = cm.cast(pop.F[:n], float).copy()
        self.exempl_idx = self._init_exemplars(
            n, ndim, cm.cast(self.pbest_f), ctx.rng, ctx.sense
        )
        self.stagnation = np.zeros(n, dtype=int)
        best_idx = self.safe_best_index(cm.cast(self.pbest_f), ctx.sense)
        self.gbest = cm.cast(self.pbest)[best_idx].copy()
        self.gbest_f = float(cm.cast(self.pbest_f)[best_idx])

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one comprehensive-learning PSO generation.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        ndim = bounds.ndim
        if cm.cast(self.vel).shape != (n, ndim):
            self.pos = cm.cast(pop.X[:n], float).copy()
            self.vel = np.zeros((n, ndim), dtype=float)
            self.pbest = cm.cast(pop.X[:n], float).copy()
            self.pbest_f = cm.cast(pop.F[:n], float).copy()
            self.exempl_idx = self._init_exemplars(
                n, ndim, cm.cast(self.pbest_f), rng, ctx.sense
            )
            self.stagnation = np.zeros(n, dtype=int)
            best_idx = self.safe_best_index(cm.cast(self.pbest_f), ctx.sense)
            self.gbest = cm.cast(self.pbest)[best_idx].copy()
            self.gbest_f = float(cm.cast(self.pbest_f)[best_idx])

        x = np.asarray(cm.cast(self.pos), dtype=float)
        pb = np.asarray(cm.cast(self.pbest), dtype=float)
        pbf = np.asarray(cm.cast(self.pbest_f), dtype=float)
        exempl_idx = np.asarray(cm.cast(self.exempl_idx), dtype=int)
        stagnation = np.asarray(cm.cast(self.stagnation), dtype=int)

        # Refresh exemplars for particles that reached the refreshing gap m.
        gap = int(self.m)
        stale = np.flatnonzero(stagnation >= gap)
        if stale.size > 0:
            pc = self._learning_probs(n)
            for i in stale:
                exempl_idx[i] = self._select_exemplar(
                    int(i), n, ndim, pbf, float(pc[i]), rng, ctx.sense
                )
                stagnation[i] = 0

        exempl = pb[exempl_idx, np.arange(ndim)]
        t = e / max(ctx.epochs - 1, 1)
        w = 0.9 - 0.5 * t
        low, high = self.bounds(bounds)
        vmax = (high - low) * self.VELOCITY_CLAMP + 1e-12
        v = self.velocity_cognitive(
            x,
            cm.cast(self.vel),
            exempl,
            w,
            float(self.c_coef),
            rng.random((n, ndim)),
        )
        self.vel = np.clip(v, -vmax, vmax)
        new_x = x + cm.cast(self.vel)
        self.pos = new_x

        # Skip fitness evaluation for particles outside the search bounds.
        inside = np.all((new_x >= low) & (new_x <= high), axis=1)
        inside_idx = np.flatnonzero(inside)
        improved = np.zeros(n, dtype=bool)
        if inside_idx.size > 0:
            pop.compute[inside_idx] << new_x[inside_idx]
            moved = cm.cast(pop.X[:n], float)[inside_idx]
            f = cm.cast(pop.F[:n], float)[inside_idx]
            worst = np.inf if ctx.sense == "min" else -np.inf
            f_clean = np.where(np.isfinite(f), f, worst)
            pbf_clean = np.where(np.isfinite(pbf[inside_idx]), pbf[inside_idx], worst)
            local_mask = cm.is_best((f_clean, pbf_clean), ctx.sense)
            if local_mask.size > 0:
                upd_idx = inside_idx[local_mask]
                pb[upd_idx] = moved[local_mask]
                pbf[upd_idx] = f_clean[local_mask]
                improved[upd_idx] = True

        stagnation[improved] = 0
        stagnation[~improved] += 1
        self.pbest = pb
        self.pbest_f = pbf
        self.exempl_idx = exempl_idx
        self.stagnation = stagnation

        best_idx = self.safe_best_index(pbf, ctx.sense)
        best_fitness = float(pbf[best_idx])
        if self.beats(best_fitness, float(cm.cast(self.gbest_f)), ctx.sense):
            self.gbest = pb[best_idx].copy()
            self.gbest_f = best_fitness

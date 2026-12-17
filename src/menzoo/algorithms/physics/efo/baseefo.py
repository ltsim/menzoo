"""DevelopedElectromagneticFieldOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.physics.efo.operators import (
    ElectromagneticFieldOptimizationOperatorMixin,
)

__all__ = ["DevelopedElectromagneticFieldOptimization"]


@cm.template
class DevelopedElectromagneticFieldOptimization(
    ElectromagneticFieldOptimizationOperatorMixin
):
    """Developed electromagnetic field optimization (mealpy ``DevEFO``).

    Abedinpourshotorban, H., Shamsuddin, S. M., Beheshti, Z., & Jawawi,
    D. N. A. (2016). Electromagnetic field optimization: a
    physics-inspired metaheuristic optimization algorithm. *Swarm and
    Evolutionary Computation*, 26, 8-19.

    Unlike
    `ElectromagneticFieldOptimization`, every agent is
    rebuilt at once through`attract`, with a per-agent
    probability ``ps_rate`` of using the rebuild and ``r_rate`` of
    randomizing one dimension.

    Attributes:
        r_rate: probability of random-dimension diversification.
        ps_rate: probability of using the attracted rebuild.
        p_field: fraction of positive-field (best) members.
        n_field: fraction of negative-field (worst) members."""

    r_rate: cm.Argument[float, (0.0, 1.0), 0.3]
    ps_rate: cm.Argument[float, (0.0, 1.0), 0.85]
    p_field: cm.Argument[float, (0.0, 1.0), 0.1]
    n_field: cm.Argument[float, (0.0, 1.0), 0.45]

    def initialize(self, ctx: Context) -> None:
        """Seed the particles uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one developed-EFO generation.

                In order: partition the sorted population into field groups,
                sample the pole indices, combine with`attract`, apply
                the ``ps_rate`` keep mask, spray random dimensions for the
        ``r_rate`` subset, then clip and greedily select.

                Args:
                    e: current epoch index.
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = np.asarray(x[int(order[0])], dtype=float)

        top_end = max(int(n * float(self.p_field)), 1)
        bot_start = min(int(n * (1.0 - float(self.n_field))), n - 1)
        mid_lo = top_end + 1
        mid_hi = max(int(n * (1.0 - float(self.n_field))), top_end + 2)
        r1 = rng.integers(0, top_end, n)
        r2 = rng.integers(bot_start, n, n)
        r3 = rng.integers(mid_lo - 1, mid_hi, n) % n
        xs = x[order]
        cand = self.attract(
            xs[r1 % n],
            xs[np.clip(r3, 0, n - 1)],
            xs[r2 % n],
            gbest,
            np.asarray(rng.random((n, ndim)), dtype=float),
            np.asarray(rng.random((n, ndim)), dtype=float),
            self.GOLDEN_RATIO,
        )
        use_new = rng.random(n) < float(self.ps_rate)
        cand = np.where(use_new[:, None], cand, xs[r1 % n])
        diversify = rng.random(n) < float(self.r_rate)
        low, high = self.bounds(bounds)
        for i in np.where(diversify)[0]:
            ri = int(rng.integers(0, ndim))
            cand[int(i), int(rng.integers(0, ndim))] = float(
                rng.uniform(low[ri], high[ri])
            )
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

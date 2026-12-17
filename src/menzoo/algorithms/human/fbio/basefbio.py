"""DevelopedForensicBasedInvestigationOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.human.fbio.operators import (
    ForensicBasedInvestigationOptimizationOperatorMixin,
)

__all__ = ["DevelopedForensicBasedInvestigationOptimization"]


@cm.template
class DevelopedForensicBasedInvestigationOptimization(
    ForensicBasedInvestigationOptimizationOperatorMixin
):
    """Forensic-based investigation optimization, developed variant.

    Chou, J. S., & Nguyen, N. M. (2020). FBI inspired meta-optimization.
    *Applied Soft Computing*, 93, 106339.

    Investigation team probes single-dimension leads with Gaussian,
    probability-weighted follows; the pursuit team chases the global best
    (mealpy DevFBIO, third loops removed). Differs from
    `ForensicBasedInvestigationOptimization` in the A1 perturbation
    and the vectorized A2 crossover."""

    def initialize(self, ctx: Context) -> None:
        """Seed the suspects uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one developed FBIO generation through its four phases.

        Pipeline: A1 single-dimension probe, A2 probability-weighted follow
        or restart, B1 pursuit blend, B2 directed chase; each phase selects
        its winners greedily.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        low, high = self.bounds(bounds)
        # A1: single-dimension probe between two peers.
        x = cm.cast(pop.X[:n], float)
        a1 = x.copy()
        for i in range(n):
            nb_idx = rng.choice([k for k in range(n) if k != i], 2, replace=False)
            nc = int(rng.integers(0, ndim))
            a1[i, nc] = x[i, nc] + float(rng.standard_normal()) * (
                x[i, nc] - (x[int(nb_idx[0]), nc] + x[int(nb_idx[1]), nc]) / 2.0
            )
        self.greedy(ctx.buff, pop, self.clip(a1, low, high), ctx.sense)
        # A2: probability-weighted follow of gbest or random restart.
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        value = self.cost(f, ctx.sense)
        mx, mn = float(np.max(value)), float(np.min(value))
        prob = (mx - value) / (mx - mn + 1e-12)
        order = cm.cast(pop.sort[:n])
        gbest = cm.cast(x[order[0]], dtype=float)
        a2 = np.empty_like(x)
        for i in range(n):
            if rng.random() > float(prob[i]):
                r1, r2, r3 = rng.choice(
                    [k for k in range(n) if k != i], 3, replace=False
                )
                tmp = gbest + x[r1] + rng.random() * (x[r2] - x[r3])
                keep = rng.random(ndim) < self.KEEP_PROBABILITY
                a2[i] = np.where(keep, tmp, x[i])
            else:
                a2[i] = rng.uniform(low, high)
        self.greedy(ctx.buff, pop, self.clip(a2, low, high), ctx.sense)
        # B1: pursuit blend.
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = cm.cast(x[order[0]], dtype=float)
        b1 = self.suspect(x, gbest, rng.random((n, ndim)), rng.random((n, ndim)))

        self.greedy(ctx.buff, pop, self.clip(b1, low, high), ctx.sense)
        # B2: directed chase.
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = cm.cast(x[order[0]], dtype=float)
        other = np.empty_like(x)
        better = np.empty(n, dtype=np.int64)
        for i in range(n):
            rr = int(rng.choice([k for k in range(n) if k != i]))
            other[i] = x[rr]
            better[i] = 1 if int(cm.best_index([f[i], f[rr]], ctx.sense)) == 0 else 0
        b2 = self.chase(x, other, gbest, rng.random((n, ndim)), rng.random(n), better)

        self.greedy(ctx.buff, pop, self.clip(b2, low, high), ctx.sense)

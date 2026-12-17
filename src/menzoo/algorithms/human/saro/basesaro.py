"""DevelopedSearchAndRescueOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.human.saro.operators import (
    SearchAndRescueOptimizationOperatorMixin,
)

__all__ = ["DevelopedSearchAndRescueOptimization"]


@cm.template
class DevelopedSearchAndRescueOptimization(SearchAndRescueOptimizationOperatorMixin):
    """Developed search and rescue optimization.

    Shabani, A., et al. (2019). *Mathematical Problems in Engineering*,
    2019, 2482543 (mealpy DevSARO). Vectorized social/individual phases
    with uniform random flight-back instead of midpoint correction.

    Attributes:
        se: social-phase probability.
        mu: unsuccessful-search limit before a restart.
        usn: Consecutive unsuccessful searches of each rescuer.
        memory: Clue memory of successful positions."""

    se: cm.Argument[float, (0.0, 1.0), 0.5]
    mu: cm.Argument[int, (2, 60), 15]

    usn: cm.Variable[np.ndarray]
    memory: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the rescuers and the empty clue memory.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.usn = np.zeros(pop.size, dtype=float)
        self.memory = self.init_memory(ctx, pop)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one developed search-and-rescue generation.

        Pipeline: vectorized social phase guided by random clue partners,
        individual phase starting from the global best, then random
        restart of stale rescuers.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        mem = cm.cast(self.memory)
        if mem.shape != (n, ndim):
            mem = self.init_memory(ctx, pop)
        usn = cm.cast(self.usn, float)
        if usn.shape[0] != n:
            usn = np.zeros(n, dtype=float)
        low, high = self.bounds(bounds)
        pool_x = np.vstack([x, mem])
        pool_f = np.concatenate(
            [f, np.full(n, np.inf if ctx.sense == "min" else -np.inf)]
        )
        k = rng.integers(0, 2 * n, n)
        sd = x - pool_x[k]
        lead_better = (
            pool_f[k][:, None] < f[:, None]
            if ctx.sense == "min"
            else pool_f[k][:, None] > f[:, None]
        )
        cond = (rng.uniform(0.0, 1.0, (n, ndim)) < self.se) & lead_better
        soc = np.where(
            cond, pool_x[k] + rng.uniform(0.0, 1.0) * sd, x + rng.uniform(0.0, 1.0) * sd
        )
        soc = self.clip(soc, low, high)
        n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
        n_pop.compute << soc
        win = cm.is_best((n_pop.F, pop.F), ctx.sense).ravel().astype(int)
        usn[win] = 0.0
        rest = np.setdiff1d(np.arange(n), win)
        usn[rest] += 1.0
        self.greedy(ctx.buff, pop, soc, ctx.sense)
        x = cm.cast(pop.X[:n], float)
        pool_x = np.vstack([x, mem])
        k1 = rng.integers(0, 2 * n, n)
        k2 = rng.integers(0, 2 * n, n)
        order = cm.cast(pop.sort[:n])
        gbest = x[order[0]]
        ind = gbest + rng.uniform(0.0, 1.0, (n, 1)) * (pool_x[k1] - pool_x[k2])
        ind = self.clip(ind, low, high)
        n_pop2 = cm.PopulationSwarm(ctx.buff.snapshot)
        n_pop2.compute << ind
        win2 = cm.is_best((n_pop2.F, pop.F), ctx.sense).ravel().astype(int)
        usn[win2] = 0.0
        rest2 = np.setdiff1d(np.arange(n), win2)
        usn[rest2] += 1.0
        self.greedy(ctx.buff, pop, ind, ctx.sense)
        x = cm.cast(pop.X[:n], float)
        stale = np.where(usn > self.mu)[0]
        if len(stale):
            x[stale] = rng.uniform(low, high, (len(stale), ndim))
            usn[stale] = 0.0
            self.greedy(ctx.buff, pop, self.clip(x, low, high), ctx.sense)
        self.memory = mem
        self.usn = usn

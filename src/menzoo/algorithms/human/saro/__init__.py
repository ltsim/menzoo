"""Search and rescue optimization (SARO).

Implements the search and rescue optimizer of Shabani et al. (2019).
Rescuers move in pairs: a social phase searches the clues left in a
shared memory (the personal bests of earlier successes), and an
individual phase searches around the global best. Rescuers that fail
``mu`` times in a row restart at random. The memory of successful clue
positions is the exploitation backbone, while the individual phase and
random restarts drive exploration.

Operator inventory:

* `social_step`
  — the
  social clue-search update (``@cm.vectorize``, pure elementwise math).
* `init_memory`
  — sample
  the clue memory (``@staticmethod``, needs ``ctx.rng``).
*``greedy``/``clip``/``bounds``/``uniform``— inherited elitist
  selection, bound repair, bound expansion, and uniform seeding from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
---------
Shabani, A., Asgarian, B., Gharebaghi, S. A., Salido, M. A., & Giret,
A. (2019). A new optimization algorithm based on search and rescue
operations. *Mathematical Problems in Engineering*, 2019, 2482543."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.human.saro.basesaro import (
    DevelopedSearchAndRescueOptimization,
)
from menzoo.algorithms.human.saro.operators import (
    SearchAndRescueOptimizationOperatorMixin,
)

__all__ = [
    "DevelopedSearchAndRescueOptimization",
    "SearchAndRescueOptimization",
    "SearchAndRescueOptimizationOperatorMixin",
]


@cm.template
class SearchAndRescueOptimization(SearchAndRescueOptimizationOperatorMixin):
    """Search and rescue optimization.

    Shabani, A., et al. (2019). A new optimization algorithm based on
    search and rescue operations. *Mathematical Problems in Engineering*,
    2019, 2482543.

    Social clue search plus individual search around the global best with
    an unsuccessful-search restart memory.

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
        """Run one search-and-rescue generation.

        Pipeline: social clue search with midpoint flight-back, memory
        and unsuccessful-search updates, individual search around the
        global best, then random restart of stale rescuers.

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
        # social phase
        k = np.array(
            [rng.choice([j for j in range(2 * n) if j != i]) for i in range(n)]
        )
        xk, kf = pool_x[k], pool_f[k]
        better = (
            (kf < f).astype(float) if ctx.sense == "min" else (kf > f).astype(float)
        )
        se_mask = (rng.uniform(0.0, 1.0, (n, ndim)) < self.se).astype(float)
        j_rand = rng.integers(0, ndim, n)
        se_mask[np.arange(n), j_rand] = 1.0
        r1 = rng.uniform(-1.0, 1.0, n)
        soc = self.social_step(x, xk, better[:, None], se_mask, r1[:, None])
        # midpoint flight-back for out-of-bounds entries
        over = (soc < low) | (soc > high)
        soc = np.where(soc < low, (x + low) / 2.0, soc)
        soc = np.where(soc > high, (x + high) / 2.0, soc)
        cand = self.clip(np.where(over, soc, soc), low, high)
        n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
        n_pop.compute << cand
        win = cm.is_best((n_pop.F, pop.F), ctx.sense).ravel().astype(int)
        for j in win:
            mem[int(rng.integers(0, n))] = x[int(j)]
        usn[win] = 0.0
        rest = np.setdiff1d(np.arange(n), win)
        usn[rest] += 1.0
        self.greedy(ctx.buff, pop, cand, ctx.sense)
        # individual phase around the global best
        x = cm.cast(pop.X[:n], float)
        k1 = np.array(
            [rng.choice([j for j in range(2 * n) if j != i]) for i in range(n)]
        )
        k2 = np.array(
            [rng.choice([j for j in range(2 * n) if j != i]) for i in range(n)]
        )
        pool_x = np.vstack([x, mem])
        ind = x + rng.uniform(0.0, 1.0, (n, 1)) * (pool_x[k1] - pool_x[k2])
        ind = np.where(ind < low, (x + low) / 2.0, ind)
        ind = np.where(ind > high, (x + high) / 2.0, ind)
        ind = self.clip(ind, low, high)
        n_pop2 = cm.PopulationSwarm(ctx.buff.snapshot)
        n_pop2.compute << ind
        win2 = cm.is_best((n_pop2.F, pop.F), ctx.sense).ravel().astype(int)
        usn[win2] = 0.0
        rest2 = np.setdiff1d(np.arange(n), win2)
        usn[rest2] += 1.0
        self.greedy(ctx.buff, pop, ind, ctx.sense)
        # restart agents exceeding mu unsuccessful searches
        x = cm.cast(pop.X[:n], float)
        stale = np.where(usn > self.mu)[0]
        if len(stale):
            x[stale] = rng.uniform(low, high, (len(stale), ndim))
            usn[stale] = 0.0
            self.greedy(ctx.buff, pop, self.clip(x, low, high), ctx.sense)
        self.memory = mem
        self.usn = usn

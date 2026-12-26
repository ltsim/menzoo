"""RandomWalkGreyWolfOptimizer"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.gwo.operators import (
    GreyWolfOptimizerOperatorMixin,
)

__all__ = ["RandomWalkGreyWolfOptimizer"]


@cm.template
class RandomWalkGreyWolfOptimizer(GreyWolfOptimizerOperatorMixin):
    """Random-walk grey wolf optimizer.

    Gupta, S., & Deep, K. (2019). A novel random walk grey wolf
    optimizer. *Swarm and Evolutionary Computation*, 44, 101-112.

    As `GreyWolfOptimizer`, but the three leaders (alpha, beta, delta)
    undergo a Cauchy random walk with greedy selection before guiding
    the pack through `hunt`.

    Attributes:
        WALK_SCALE: span fraction of the per-epoch Cauchy walk."""

    #: Span fraction of the shrinking Cauchy random walk
    #: (Gupta & Deep 2019, Eq. 12).
    WALK_SCALE: cm.Constant[float, 0.05]

    def initialize(self, ctx: Context) -> None:
        """Seed the pack uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one random-walk grey-wolf generation.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        t = e / max(ctx.epochs - 1, 1)
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        idx = order[: min(3, n)]
        if idx.size < 3:
            idx = np.resize(idx, 3)
        leaders = np.array(x[idx], dtype=float, copy=True)
        leader_f = f[idx]

        low, high = self.bounds(bounds)
        span = high - low
        step = rng.standard_cauchy(leaders.shape) * self.WALK_SCALE * span * (1.0 - t)
        rw_leaders = self.clip(leaders + step, low, high)
        rw_f = self.score(ctx.buff, rw_leaders)
        for k in range(leaders.shape[0]):
            if self.beats(float(rw_f[k]), float(leader_f[k]), ctx.sense):
                leaders[k] = rw_leaders[k]

        a = self.CONTROL_A_START * (1.0 - t)
        r1 = rng.random((n, 3, bounds.ndim))
        r2 = rng.random((n, 3, bounds.ndim))
        a_mat = self.scale(r1, a)
        c_mat = self.sweep(r2)

        new_x = self.hunt(x, leaders, a_mat, c_mat)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

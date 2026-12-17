"""DevelopedGerminalCenterOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.system.gco.operators import (
    GerminalCenterOptimizationOperatorMixin,
)

__all__ = ["DevelopedGerminalCenterOptimization"]


@cm.template
class DevelopedGerminalCenterOptimization(GerminalCenterOptimizationOperatorMixin):
    """Developed germinal center optimization (mealpy ``DevGCO``).

    Nguyen, T., et al. Dark-zone donors are built around the global best
    as $best + wf (r2 - r1)$ with binomial crossover at rate ``cr``;
    B-cell counters grow on improvement and the light zone resets them
    from normalized fitness.

    Attributes:
        cr: binomial crossover rate.
        wf: mutation weight scaling the difference vector.
        counter: per-cell affinity counter recomputed from the normalized fitness.
        life: per-cell life signal; never updated after initialization (dead state)."""

    cr: cm.Argument[float, (0.0, 1.0), 0.7]
    wf: cm.Argument[float, (0.0, 3.0), 1.25]

    counter: cm.Variable[np.ndarray]
    life: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the B-cells and reset the counters and life signals.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.counter = np.ones(pop.size, dtype=float)
        self.life = np.full(pop.size, self.LIFE_INIT, dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one developed GCO epoch: counter update, dark zone, light zone.

        Pipeline: age each B-cell counter by its life signal, build the
        whole donor block around the global best, crossover every cell at
        once and accept the winners greedily, boost their counters, then
        reset the light-zone counters from the normalized fitness.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = x[order[0]]

        counter = cm.cast(self.counter, float)
        life = cm.cast(self.life, float)
        if counter.shape != (n,):
            counter = np.ones(n, dtype=float)
            life = np.full(n, self.LIFE_INIT, dtype=float)
        for i in range(n):
            if rng.uniform(0.0, self.LIFE_DRAW_MAX) < life[i]:
                counter[i] += 1.0
            else:
                counter[i] = 1.0

        donors = self.dark_zone_donors(rng, x, best, float(self.wf))
        keep = rng.random((n, ndim)) < float(self.cr)
        low, high = self.bounds(bounds)
        trial = self.mutate(x, donors, keep.astype(float))
        before = cm.cast(pop.F[:n], float).copy()
        self.greedy(ctx.buff, pop, self.clip(trial, low, high), ctx.sense)
        after = cm.cast(pop.F[:n], float)
        improved = cm.cast(cm.is_best((after, before), ctx.sense))
        counter[improved] += self.LIFE_BOOST

        f = cm.cast(pop.F[:n], float)
        fmax, fmin = float(np.max(f)), float(np.min(f))
        counter = np.full(n, self.LIFE_BOOST) + self.LIFE_BOOST * (f - fmax) / (
            fmin - fmax + 1e-12
        )
        self.counter, self.life = counter, life

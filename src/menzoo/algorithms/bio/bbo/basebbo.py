"""DevelopedBiogeographyBasedOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.bio.bbo.operators import (
    BiogeographyBasedOptimizationOperatorMixin,
)

__all__ = ["DevelopedBiogeographyBasedOptimization"]


@cm.template
class DevelopedBiogeographyBasedOptimization(
    BiogeographyBasedOptimizationOperatorMixin
):
    """Developed biogeography-based optimization (mealpy ``DevBBO``).

    Simon, D. (2008). Biogeography-based optimization. *IEEE Transactions
    on Evolutionary Computation*, 12(6), 702-713.

    Development variant: one fitness-proportionate donor is drawn per
    habitat (not per SIV) with the inherited ``roulette`` operator, then
    the same migration/mutation blend and elite preservation apply.

    Attributes:
        p_m: per-SIV mutation probability.
        n_elites: number of elites preserved each generation."""

    p_m: cm.Argument[float, (0.0, 1.0), 0.01]
    n_elites: cm.Argument[int, (2, 10), 2]

    def initialize(self, ctx: Context) -> None:
        """Seed the habitats uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one developed-BBO generation.

        Pipeline: rank habitats, sample the immigration mask, draw one
        fitness-proportionate donor per habitat, apply the blend, greedily
        replace, then restore elites.

        Args:
            e: current epoch index (BBO is epoch-independent).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        n_elites = int(self.n_elites)
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        elites = cm.cast(x[order[:n_elites]], dtype=float)

        mu = self.migration_rates(n, order)
        mr = 1.0 - mu
        span_f = float(np.max(f) - np.min(f))
        if str(ctx.sense).lower().startswith("max"):
            fw = f - np.min(f) + 1e-12
        else:
            fw = np.max(f) - f + 1e-12
        fw = fw / (np.sum(fw) + 1e-12)

        donor = np.empty_like(x)
        immigrate = rng.random((n, ndim)) < mr[:, None]
        weights = fw if span_f > 0.0 else np.full(n, 1.0 / n)
        for i in range(n):
            donor[i] = x[self.roulette(rng, weights)]

        low, high = self.bounds(bounds)
        uni = rng.uniform(low, high, (n, ndim))
        do_mutate = rng.random((n, ndim)) < float(self.p_m)
        cand = self.blend(x, donor, immigrate, uni, do_mutate)
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)
        self.restore_elites(ctx.buff, n, n_elites, elites)

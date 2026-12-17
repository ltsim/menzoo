"""Biogeography-based optimization (BBO) family.

Implements the biogeography-based optimization of Simon (2008) and its
developed (mealpy ``DevBBO``) variant. A habitat is a candidate solution
whose *suitability index variables* (SIVs) are its dimensions; good
habitats have high emigration ``mu`` and low immigration $lambda = 1 -
mu$. Each generation every SIV migrates from a roulette-selected donor
habitat, uniform mutation replaces random SIVs, and the fittest habitats
are preserved as elites. The developed variant draws one
fitness-proportional donor per habitat and applies the migration to whole
rows.

Model/metaphor
    Islands exchange species: successful habitats emigrate traits, poor
    habitats immigrate them, and occasional mutation injects novelty.

Balance
``lambda``/``mu`` are rank-linear, so exploration dominates the poor
    tail while the fit head is refined by migration; mutation and elitism
    keep diversity and guarantee non-degradation.

Operator inventory (family-specific):

* `blend`
  — migration
  followed by mutation selection (``@cm.vectorize``).
* `migration_rates`
  —
  rank-linear ``mu`` profile (``@staticmethod``).
* `restore_elites`
  —
  elitist copy-back of the saved variants (``@staticmethod``).
*``clip``/``bounds``/``roulette``/``greedy``— inherited bound
  repair, bound expansion, fitness-proportionate sampling and elitist
  selection from [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Simon, D. (2008). Biogeography-based optimization. *IEEE
    Transactions on Evolutionary Computation*, 12(6), 702-713."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.bio.bbo.basebbo import (
    DevelopedBiogeographyBasedOptimization,
)
from menzoo.algorithms.bio.bbo.operators import (
    BiogeographyBasedOptimizationOperatorMixin,
)

__all__ = [
    "BiogeographyBasedOptimization",
    "BiogeographyBasedOptimizationOperatorMixin",
    "DevelopedBiogeographyBasedOptimization",
]


@cm.template
class BiogeographyBasedOptimization(BiogeographyBasedOptimizationOperatorMixin):
    """Biogeography-based optimization.

    Simon, D. (2008). Biogeography-based optimization. *IEEE Transactions
    on Evolutionary Computation*, 12(6), 702-713.

    The reference variant: migration is applied SIV-by-SIV with a shared
    cumulative emigration profile (one roulette draw per immigrating gene),
    uniform mutation follows, and the best ``n_elites`` habitats are copied
    back unchanged.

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
        """Run one BBO generation: migrate, mutate, restore elites.

        Pipeline: rank habitats, sample the immigration mask, draw one
        cumulative-roulette donor per immigrating SIV, apply the
        migration/mutation blend, greedily replace, then restore elites.

        Args:
            e: current epoch index (BBO is epoch-independent).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        n_elites = int(self.n_elites)
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        elites = cm.cast(x[order[:n_elites]], dtype=float)

        mu = self.migration_rates(n, order)
        mr = 1.0 - mu

        donor = np.empty_like(x)
        immigrate = rng.random((n, ndim)) < mr[:, None]
        cum_mu = np.cumsum(mu)
        total = float(cum_mu[-1])
        for i in range(n):
            for j in range(ndim):
                if immigrate[i, j]:
                    pick = float(rng.random()) * total
                    donor[i, j] = x[
                        int(np.searchsorted(cum_mu, pick, side="right").clip(0, n - 1)),
                        j,
                    ]
                else:
                    donor[i, j] = x[i, j]

        low, high = self.bounds(bounds)
        uni = rng.uniform(low, high, (n, ndim))
        do_mutate = rng.random((n, ndim)) < float(self.p_m)
        cand = self.blend(x, donor, immigrate, uni, do_mutate)
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)
        self.restore_elites(ctx.buff, n, n_elites, elites)

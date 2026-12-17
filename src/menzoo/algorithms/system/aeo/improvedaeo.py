"""ImprovedArtificialEcosystemBasedOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.system.aeo.operators import (
    ArtificialEcosystemBasedOptimizationOperatorMixin,
)

__all__ = ["ImprovedArtificialEcosystemBasedOptimization"]


@cm.template
class ImprovedArtificialEcosystemBasedOptimization(
    ArtificialEcosystemBasedOptimizationOperatorMixin
):
    """Improved artificial ecosystem-based optimization (IAEO).

    Rizk-Allah, R. M., & El-Fergany, A. A. (2021). Artificial ecosystem
    optimizer for parameters identification of proton exchange membrane
    fuel cells model. *International Journal of Hydrogen Energy*, 46(75),
    37612-37627.

    As `ArtificialEcosystemBasedOptimization` but the decomposition
    stage blends the best-guided move with a time-decayed random-individual
    crossover (Eq. 21)."""

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one improved AEO epoch: produce, consume, blend decompositions.

        Pipeline: as the reference variant, but the decomposition candidate
        is either the best-guided move or the beta-blended random-individual
        crossover (Eq. 21), chosen per row.

        Args:
            e: current epoch index (drives the production rate and blend).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        t = e / ctx.epochs
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        best, worst = x[order[0]], x[int(cm.worst_index(f, ctx.sense))]

        low, high = self.bounds(bounds)
        prod = self.production(rng, worst, low, high, t)

        mates = np.empty_like(x)
        for i in range(n):
            j = 1 if i == 0 else int(rng.integers(0, i))
            mates[i] = x[order[j]] if i > 0 else x[order[1]]
        c_vec, r2_vec, kinds = self.consumption_inputs(rng, n)
        cons = self.consume(
            x,
            best,
            mates,
            np.broadcast_to(c_vec[:, None], (n, ndim)),
            np.broadcast_to(r2_vec[:, None], (n, ndim)),
            np.broadcast_to(kinds[:, None].astype(float), (n, ndim)),
        )

        beta = 1.0 - t
        d_vec, e_vec, h_vec = self.decompose_inputs(rng, n)
        guided = self.decompose(
            x,
            np.broadcast_to(best, (n, ndim)),
            np.broadcast_to(d_vec[:, None], (n, ndim)),
            np.broadcast_to(e_vec[:, None], (n, ndim)),
            np.broadcast_to(h_vec[:, None], (n, ndim)),
        )
        xr = x[rng.integers(0, n, n)]
        blend = np.where(
            (rng.random((n, 1)) < 0.5),
            beta * xr + (1.0 - beta) * x,
            beta * x + (1.0 - beta) * xr,
        )
        dec = np.where((rng.random(n) < self.BRANCH_COIN)[:, None], blend, guided)

        worst_idx = int(cm.worst_index(f, ctx.sense))
        stage = cons.copy()
        stage[worst_idx] = prod
        self.greedy(ctx.buff, pop, self.clip(stage, low, high), ctx.sense)
        self.greedy(ctx.buff, pop, self.clip(dec, low, high), ctx.sense)

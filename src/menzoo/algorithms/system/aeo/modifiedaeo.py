"""ModifiedArtificialEcosystemBasedOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.system.aeo.operators import (
    ArtificialEcosystemBasedOptimizationOperatorMixin,
)

__all__ = ["ModifiedArtificialEcosystemBasedOptimization"]


@cm.template
class ModifiedArtificialEcosystemBasedOptimization(
    ArtificialEcosystemBasedOptimizationOperatorMixin
):
    """Modified artificial ecosystem-based optimization (mAEO).

    Menesy, A. S., et al. (2020). Effective parameter extraction of
    different polymer electrolyte membrane fuel cell stack models using a
    modified artificial ecosystem optimization algorithm. *IEEE Access*,
    8, 31892-31909.

    Consumption is scaled by $H = 2(1 - t)$ (Eqs. 22-25) and the
    decomposition uses the Eq. 21 beta-blend."""

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one modified AEO epoch: produce, scale consumption, decompose.

        Pipeline: produce with the reference rate, scale the whole
        consumption step by $H = 2(1 - t)$ (Eqs. 22-25), then blend the
        decomposition candidates with the random-individual crossover.

        Args:
            e: current epoch index (drives ``H`` and the blend).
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
        hh = self.ACTIVATION_SCALE * (1.0 - t)
        prod = self.production(rng, worst, low, high, t)

        mates = np.empty_like(x)
        for i in range(n):
            j = 1 if i == 0 else int(rng.integers(0, i))
            mates[i] = x[order[j]] if i > 0 else x[order[1]]
        c_vec, r2_vec, kinds = self.consumption_inputs(rng, n)
        cons = x + hh * (
            self.consume(
                x,
                best,
                mates,
                np.broadcast_to(c_vec[:, None], (n, ndim)),
                np.broadcast_to(r2_vec[:, None], (n, ndim)),
                np.broadcast_to(kinds[:, None].astype(float), (n, ndim)),
            )
            - x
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
            (1.0 - beta) * xr + beta * x,
        )
        dec = np.where((rng.random(n) < self.BRANCH_COIN)[:, None], blend, guided)

        worst_idx = int(cm.worst_index(f, ctx.sense))
        stage = cons.copy()
        stage[worst_idx] = prod
        self.greedy(ctx.buff, pop, self.clip(stage, low, high), ctx.sense)
        self.greedy(ctx.buff, pop, self.clip(dec, low, high), ctx.sense)

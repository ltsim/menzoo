"""AugmentedArtificialEcosystemBasedOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.system.aeo.operators import (
    ArtificialEcosystemBasedOptimizationOperatorMixin,
)

__all__ = ["AugmentedArtificialEcosystemBasedOptimization"]


@cm.template
class AugmentedArtificialEcosystemBasedOptimization(
    ArtificialEcosystemBasedOptimizationOperatorMixin
):
    """Augmented artificial ecosystem-based optimization (AAEO).

    Van Thieu, N., et al. (2022). Groundwater level modeling using
    Augmented Artificial Ecosystem Optimization. *Journal of Hydrology*,
    129034.

    Consumption is scaled by $wf = 2(1 - t)$ with a Levy-flight branch
    toward the global best; decomposition mixes Gaussian and Levy steps
    around the best individual."""

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one augmented AEO epoch: produce, Levy-consume, Levy-decompose.

        Pipeline: produce with the reference rate, mix the scaled
        consumption step with a Levy branch toward the best, then mix a
        Gaussian step with a Levy step around the best for the
        decomposition candidate.

        Args:
            e: current epoch index (drives ``wf`` and the Levy decay).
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
        wf = self.ACTIVATION_SCALE * (1.0 - t)
        prod = self.production(rng, worst, low, high, t)

        mates = np.empty_like(x)
        for i in range(n):
            j = 1 if i == 0 else int(rng.integers(0, i))
            mates[i] = x[order[j]] if i > 0 else x[order[1]]
        c_vec, r2_vec, kinds = self.consumption_inputs(rng, n)
        classic = x + wf * (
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
        levy = self.levy(rng, (n, ndim)) * self.LEVY_SCALE / np.sqrt(e + 1.0)
        levy_branch = x + levy * np.sign(rng.random((n, ndim)) - 0.5) * (x - best)
        cons = np.where(
            (rng.random(n) < self.BRANCH_COIN)[:, None], classic, levy_branch
        )

        gauss = best + rng.standard_normal((n, ndim)) * (best - x)
        betas = rng.uniform(self.BETA_MIN, 1.0, n)[:, None]
        levy_d = self.levy(rng, (n, ndim)) * 0.01 * (best - x)
        _ = betas
        dec = np.where(
            (rng.random(n) < self.BRANCH_COIN)[:, None], gauss, best + levy_d
        )

        worst_idx = int(cm.worst_index(f, ctx.sense))
        stage = cons.copy()
        stage[worst_idx] = prod
        self.greedy(ctx.buff, pop, self.clip(stage, low, high), ctx.sense)
        self.greedy(ctx.buff, pop, self.clip(dec, low, high), ctx.sense)

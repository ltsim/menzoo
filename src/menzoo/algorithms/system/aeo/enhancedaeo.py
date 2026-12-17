"""EnhancedArtificialEcosystemBasedOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.system.aeo.operators import (
    ArtificialEcosystemBasedOptimizationOperatorMixin,
)

__all__ = ["EnhancedArtificialEcosystemBasedOptimization"]


@cm.template
class EnhancedArtificialEcosystemBasedOptimization(
    ArtificialEcosystemBasedOptimizationOperatorMixin
):
    """Enhanced artificial ecosystem-based optimization (EAEO).

    Eid, A., Kamel, S., Korashy, A., & Khurshaid, T. (2020). An enhanced
    artificial ecosystem-based optimization for optimal allocation of
    multiple distributed generations. *IEEE Access*, 8, 178493-178513.

    Production uses $a = 2(1 - t)$ (Eq. 13) and consumption is modulated
    by sine/cosine rotations (Eqs. 13-17) with a distinct rotation applied
    to the omnivores."""

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one enhanced AEO epoch: produce, rotate, consume, decompose.

        Pipeline: produce with an amplified rate, take the consumption step
        and rotate it towards the original positions with ``sin``/``cos``
        (omnivores use an independent rotation), then blend the
        decomposition candidates with the random-individual crossover.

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
        prod = self.production(rng, worst, low, high, t, scale=2.0)

        mates = np.empty_like(x)
        for i in range(n):
            j = 1 if i == 0 else int(rng.integers(0, i))
            mates[i] = x[order[j]] if i > 0 else x[order[1]]
        c_vec, _, kinds = self.consumption_inputs(rng, n)
        r3 = 2.0 * np.pi * rng.random(n)
        r4 = rng.random(n)
        r5 = rng.random(n)
        trig = np.where(r4 < self.BRANCH_COIN, np.sin(r3), np.cos(r3))[:, None]
        omni_trig = np.where(r4 < self.BRANCH_COIN, np.sin(r5), np.cos(r5))[:, None]
        base = self.consume(
            x,
            best,
            mates,
            np.broadcast_to(c_vec[:, None], (n, ndim)),
            np.broadcast_to(r5[:, None], (n, ndim)),
            np.broadcast_to(kinds[:, None].astype(float), (n, ndim)),
        )
        cons = x + trig * (base - x)
        omni = (kinds == 2)[:, None]
        cons = np.where(omni, x + omni_trig * (base - x), cons)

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

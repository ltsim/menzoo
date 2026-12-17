"""DevelopedVirusColonySearch"""

import math

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.bio.vcs.operators import (
    VirusColonySearchOperatorMixin,
)

__all__ = ["DevelopedVirusColonySearch"]


@cm.template
class DevelopedVirusColonySearch(VirusColonySearchOperatorMixin):
    """Developed virus colony search (mealpy ``DevVCS``).

    Li, M. D., Zhao, H., Weng, X. W., & Han, T. (2016). A novel
    nature-inspired algorithm for optimization: Virus colony search.
    *Advances in Engineering Software*, 92, 65-88.

    Development variant: diffusion is scaled by ``log1p(epoch + 1)`` and
    the immune phase is vectorized, drawing the random weights once for the
    whole colony.

    Attributes:
        lamda: fraction of best members used for the infection mean.
        sigma: infection deviation scale."""

    lamda: cm.Argument[float, (0.0, 1.0), 0.5]
    sigma: cm.Argument[float, (0.0, 5.0), 1.5]

    def initialize(self, ctx: Context) -> None:
        """Seed the viruses uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one developed virus-colony generation.

        Pipeline: diffusion around the best, greedily accept; Gaussian
        infection around the weighted mean, greedily accept; then the
        vectorized immune crossover, greedily accept.

        Args:
            e: current epoch index (drives the diffusion scale).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        low, high = self.bounds(bounds)
        n_best = max(1, int(float(self.lamda) * n))
        logt = math.log1p(e + 1)

        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gb = cm.cast(x[order[0]], dtype=float)
        sig = (logt / max(ctx.epochs, 1)) * (x - gb)
        cand = self.diffuse(
            gb,
            x,
            sig,
            cm.cast(rng.random(n), dtype=float)[:, None],
            cm.cast(rng.random(n), dtype=float)[:, None],
            cm.cast(rng.standard_normal((n, ndim)), dtype=float),
        )

        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        mean = self.xmean(cm.cast(x[order], dtype=float), n_best)
        sig2 = float(self.sigma) * (1.0 - e / max(ctx.epochs, 1))
        cand = cm.cast(mean + sig2 * rng.standard_normal((n, ndim)))
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        rank_of = np.empty(n, dtype=int)
        rank_of[order] = np.arange(n)
        xa = np.empty_like(x)
        xb = np.empty_like(x)
        for i in range(n):
            a_id, b_id = rng.choice([k for k in range(n) if k != i], 2, replace=False)
            xa[i], xb[i] = x[int(a_id)], x[int(b_id)]
        pr = (ndim - rank_of.astype(float) + 1.0) / ndim
        pick = rng.random((n, ndim)) < pr[:, None]
        cand = self.immune(
            x,
            xa,
            xb,
            cm.cast(rng.random(n), dtype=float)[:, None],
            pick,
        )

        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

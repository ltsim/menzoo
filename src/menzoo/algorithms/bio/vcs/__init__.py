"""Virus colony search (VCS) family.

Implements the virus colony search of Li et al. (2016) and its developed
(mealpy ``DevVCS``) variant. Each generation has three phases: diffusion
of viruses around the best colony member, Gaussian infection around a
log-weighted mean of the best members, and an immune-response crossover
with random colony members whose probability depends on each member's
rank. Every phase replaces its candidates greedily.

Model/metaphor
    A virus population spreads by diffusion, infects hosts around the
    colony centre, and evolves through the host immune response.

Balance
    Diffusion explores around the best, the rank-weighted mean infection
    exploits the elite core, and the rank-dependent immune crossover
    controls how much of each member is rewritten.

Operator inventory (family-specific):

* `diffuse`
  — diffusion around the
  best colony member (``@cm.vectorize``).
* `immune`
  — immune-response
  crossover (``@cm.vectorize``).
* `xmean`
  — log-weighted mean of the
  best members (``@staticmethod``).
*``clip``/``bounds``/``greedy``— inherited bound repair, bound
  expansion and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Li, M. D., Zhao, H., Weng, X. W., & Han, T. (2016). A novel
    nature-inspired algorithm for optimization: Virus colony search.
    *Advances in Engineering Software*, 92, 65-88."""

import math

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.bio.vcs.basevcs import DevelopedVirusColonySearch
from menzoo.algorithms.bio.vcs.operators import (
    VirusColonySearchOperatorMixin,
)

__all__ = [
    "DevelopedVirusColonySearch",
    "VirusColonySearch",
    "VirusColonySearchOperatorMixin",
]


@cm.template
class VirusColonySearch(VirusColonySearchOperatorMixin):
    """Virus colony search.

    Li, M. D., Zhao, H., Weng, X. W., & Han, T. (2016). A novel
    nature-inspired algorithm for optimization: Virus colony search.
    *Advances in Engineering Software*, 92, 65-88.

    The reference variant: diffusion is scaled by ``log1p(epoch)`` and the
    immune phase is a sequential per-gene loop that re-draws random members
    whenever a gene is rewritten.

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
        """Run one virus-colony generation (diffuse, infect, immune).

        Pipeline: diffusion around the best, greedily accept; Gaussian
        infection around the weighted mean, greedily accept; then the
        sequential immune crossover, greedily accept.

        Args:
            e: current epoch index (drives the diffusion scale).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        low, high = self.bounds(bounds)
        n_best = max(1, int(float(self.lamda) * n))
        logt = math.log1p(e)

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
        cand = cm.cast(x, dtype=float).copy()
        for i in range(n):
            pr = (ndim - int(rank_of[i]) + 1) / ndim
            u = float(rng.random())
            for j in range(ndim):
                if rng.random() > pr:
                    a_id, b_id = rng.choice(
                        [k for k in range(n) if k != i], 2, replace=False
                    )
                    cand[i, j] = x[int(a_id), j] - (x[int(b_id), j] - x[i, j]) * u
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

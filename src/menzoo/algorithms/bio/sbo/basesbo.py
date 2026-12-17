"""DevelopedSatinBowerbirdOptimizer"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.bio.sbo.operators import (
    SatinBowerbirdOptimizerOperatorMixin,
)

__all__ = ["DevelopedSatinBowerbirdOptimizer"]


@cm.template
class DevelopedSatinBowerbirdOptimizer(SatinBowerbirdOptimizerOperatorMixin):
    """Developed satin bowerbird optimizer (mealpy ``DevSBO``).

    Moosavi, S. H. S., & Bardsiri, V. K. (2017). Satin bowerbird
    optimizer. *Engineering Applications of Artificial Intelligence*, 60,
    1-15.

    Development variant: selection probabilities come from the
    fitness-shifted mapping ``roulette_probs``, and ``lamda`` is a uniform
    sample scaled by ``alpha``.

    Attributes:
        alpha: attraction scale.
        p_m: per-gene Gaussian mutation probability.
        psw: mutation radius (fraction of the space width)."""

    alpha: cm.Argument[float, (0.5, 3.0), 0.94]
    p_m: cm.Argument[float, (0.0, 1.0), 0.05]
    psw: cm.Argument[float, (0.0, 1.0), 0.02]

    def initialize(self, ctx: Context) -> None:
        """Seed the bowers uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one developed satin-bowerbird generation.

        Pipeline: rank the bowers, draw one roulette guide per bower,
        take the attraction step with a uniform ``lamda``, then apply
        Gaussian mutation and accept greedily.

        Args:
            e: current epoch index (SBO is epoch-independent).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = cm.cast(x[order[0]], dtype=float)

        low, high = self.bounds(bounds)
        sigma = float(self.psw) * (high - low)
        prob = self.roulette_probs(f, ctx.sense)
        cum = np.cumsum(prob)
        guides = np.empty_like(x)
        for i in range(n):
            rdx = int(
                np.searchsorted(cum, float(rng.random()), side="right").clip(0, n - 1)
            )
            guides[i] = x[rdx]
        lamda = float(self.alpha) * cm.cast(rng.random(n), dtype=float)
        cand = self.step(x, guides, gbest, lamda[:, None])
        temp = x + rng.standard_normal((n, ndim)) * sigma
        cand = np.where(rng.random((n, ndim)) < float(self.p_m), temp, cand)
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

"""AdaptiveAquilaOptimizer"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.ao.operators import AquilaOptimizerOperatorMixin

__all__ = ["AdaptiveAquilaOptimizer"]


@cm.template
class AdaptiveAquilaOptimizer(AquilaOptimizerOperatorMixin):
    """Adaptive Aquila optimizer (AAO).

    Abualigah, L., et al. (2021). Aquila optimizer. *Computers & Industrial
    Engineering*, 157, 107250. Adaptive variant exposing the exploration
    (``alpha``) and exploitation (``delta``) coefficients as arguments
    instead of fixing them at ``0.1``.

    Attributes:
        alpha: exploration coefficient (early phase).
        delta: exploitation coefficient (late phase)."""

    alpha: cm.Argument[float, (0.0, 2.0), 0.1]
    delta: cm.Argument[float, (0.0, 2.0), 0.1]

    def initialize(self, ctx: Context) -> None:
        """Seed the eagles uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one adaptive Aquila epoch: early blend or late dive.

                Pipeline: identical to
                `AquilaOptimizer`, but the exploration
                coefficient scales by ``alpha`` and the exploitation coefficient by
        ``delta``.

                Args:
                    e: current epoch index (selects the phase).
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        t = e / ctx.epochs
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = cm.cast(x[order[0]], float)
        mean = np.mean(x, axis=0)
        low, high = self.bounds(bounds)
        levy = self.levy(rng, (n, ndim))
        if t < self.PHASE_BOUNDARY:
            coef = (1.0 - t) * rng.random(n) * float(
                self.alpha
            ) * self.SMALL_STEP_SCALE + self.STEP_RATE
            cand = self.ao_blend(best[None, :], mean[None, :], coef[:, None], levy)
        else:
            coef = rng.random(n) * float(self.delta) * self.WIDE_STEP_SCALE
            rand_step = (
                rng.uniform(-1.0, 1.0, (n, ndim)) * self.STEP_RATE * (high - low)
            )
            cand = self.ao_exploit(x, best[None, :], coef[:, None], rand_step)
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

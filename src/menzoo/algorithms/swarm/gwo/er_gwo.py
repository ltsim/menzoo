"""EfficientRobustGreyWolfOptimizer"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.gwo.operators import (
    GreyWolfOptimizerOperatorMixin,
)

__all__ = ["EfficientRobustGreyWolfOptimizer"]


@cm.template
class EfficientRobustGreyWolfOptimizer(GreyWolfOptimizerOperatorMixin):
    """Efficient and robust grey wolf optimizer.

    Long, W., et al. (2020). An efficient and robust grey wolf optimizer
    algorithm for large-scale numerical optimization. *Soft Computing*,
    24, 997-1026.

    Nonlinear control-parameter decay plus Gaussian mutation of the
    alpha wolf before it guides the pack.

    Attributes:
        a_initial: control value at epoch zero.
        a_final: control value at the final epoch.
        miu_factor: decay exponent.
        MUTATION_SCALE: span fraction of the alpha Gaussian mutation."""

    #: Span fraction of the alpha Gaussian mutation (Long et al. 2020,
    #: Eq. 18).
    MUTATION_SCALE: cm.Constant[float, 0.05]

    a_initial: cm.Argument[float, (0.0, 3.0), 2.0]
    a_final: cm.Argument[float, (0.0, 3.0), 0.0]
    miu_factor: cm.Argument[float, (1.0, 2.0), 1.5]

    def initialize(self, ctx: Context) -> None:
        """Seed the pack uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one efficient-robust grey-wolf generation.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        t = e / max(ctx.epochs - 1, 1)
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])

        low, high = self.bounds(bounds)
        span = high - low
        alpha_idx = order[0]
        alpha = x[alpha_idx]
        alpha_fit = float(f[alpha_idx])
        cand = alpha + rng.standard_normal(bounds.ndim) * self.MUTATION_SCALE * span
        cand = np.clip(cand, low, high)
        cand_fit = float(self.score(ctx.buff, cand[None, :])[0])
        if self.beats(cand_fit, alpha_fit, ctx.sense):
            alpha = cand
        rest_idx = order[1:3]
        if rest_idx.size < 2:
            rest_idx = np.resize(order, 3)[1:3]
        leaders = np.vstack([alpha, x[rest_idx]])

        a_span = self.a_initial - self.a_final
        a = self.a_final + a_span * (1.0 - t) ** self.miu_factor

        a_mat, c_mat = self.coefficients(rng, n, 3, bounds.ndim, float(a))

        new_x = self.hunt(x, leaders, a_mat, c_mat)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

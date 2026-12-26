"""HybridGreyWolfWhaleOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.gwo.operators import (
    GreyWolfOptimizerOperatorMixin,
)
from menzoo.algorithms.swarm.woa.operators import (
    WhaleOptimizationOperatorMixin,
)

__all__ = ["HybridGreyWolfWhaleOptimization"]


@cm.template
class HybridGreyWolfWhaleOptimization(
    GreyWolfOptimizerOperatorMixin, WhaleOptimizationOperatorMixin
):
    """Hybrid grey wolf-whale optimization.

    Obadina, O. O., et al. (2022). Dynamic characterization of a
    master-slave robotic manipulator using a hybrid grey wolf-whale
    optimization algorithm. *Journal of Vibration and Control*,
    28(15-16), 1992-2003.

    Each wolf follows either the grey-wolf hunt or a vectorized whale
    bubble-net update (with per-dimension ``a_w, c_w`` and ``l ~ U(-1, 1)``
    scaled by ``SPIRAL_B``), chosen at random per row."""

    def initialize(self, ctx: Context) -> None:
        """Seed the pack uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one hybrid generation (GWO and WOA candidates).

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        idx = order[: min(3, n)]
        if idx.size < 3:
            idx = np.resize(idx, 3)
        leaders = x[idx]
        alpha = leaders[0]

        a = self.CONTROL_A_START * (1.0 - e / max(ctx.epochs - 1, 1))
        r1 = rng.random((n, 3, ndim))
        r2 = rng.random((n, 3, ndim))
        a_mat = self.scale(r1, a)
        c_mat = self.sweep(r2)
        gwo_x = self.hunt(x, leaders, a_mat, c_mat)

        a_w = self.ENCIRCLE_SCALE * a * rng.random((n, ndim)) - a
        c_w = self.ENCIRCLE_SCALE * rng.random((n, ndim))
        prob = rng.random((n, 1))
        l_param = rng.uniform(-1.0, 1.0, (n, 1))
        rand_idx = rng.integers(0, n, n)
        target = np.where(np.abs(a_w) < 1.0, alpha[None, :], x[rand_idx])
        encircle_x = target - a_w * np.abs(c_w * target - x)
        spiral_x = (
            np.abs(alpha[None, :] - x)
            * np.exp(self.SPIRAL_B * l_param)
            * np.cos(2.0 * np.pi * l_param)
            + alpha[None, :]
        )
        woa_x = np.where(prob < 0.5, encircle_x, spiral_x)

        pick_gwo = (rng.random(n) < 0.5)[:, None]
        new_x = np.where(pick_gwo, gwo_x, woa_x)
        low, high = self.bounds(bounds)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

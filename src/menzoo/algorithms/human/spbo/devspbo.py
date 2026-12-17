"""DevelopedStudentPsychologyBasedOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.human.spbo.operators import (
    StudentPsychologyBasedOptimizationOperatorMixin,
)

__all__ = ["DevelopedStudentPsychologyBasedOptimization"]


@cm.template
class DevelopedStudentPsychologyBasedOptimization(
    StudentPsychologyBasedOptimizationOperatorMixin
):
    """Developed student psychology based optimization.

    Das, B., Mukherjee, V., & Das, D. (2020). *Advances in Engineering
    Software*, 146, 102804 (mealpy DevSPBO). Sorted thirds for
    best/good/average students, Gaussian steps for the top two groups
    and random restarts for the weakest third."""

    def initialize(self, ctx: Context) -> None:
        """Seed the class uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one developed SPBO generation.

        Pipeline: sort the class, set fixed best/good/average thirds,
        draw peers and randoms, apply the profile update plus Gaussian
        steps, restart the weakest third, and greedy-select after
        restoring the original order.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        xs = x[order]
        gbest = xs[0]
        mean = np.mean(xs, axis=0)
        good = n // 3
        avg = 2 * (n // 3)
        mode = np.full(n, 2.0)
        mode[0] = 0.0
        mode[1:good] = 1.0
        peer = xs[rng.integers(0, n, n)]
        gauss = rng.standard_normal((n, ndim))
        uni = rng.random((n, ndim))
        new_s = self.spbo_update(
            xs, gbest, mean, peer, uni, rng.random(n)[:, None], mode[:, None]
        )

        # Gaussian steps for best/good groups per the developed variant
        new_s[0] = gbest + gauss[0] * (gbest - peer[0])
        mask_good = np.arange(n) < good
        mask_good[0] = False
        pick = rng.random(n) > 0.5
        g_step = gbest + gauss * (gbest - xs)
        a_step = xs + uni * (gbest - xs) + (1.0 - uni) * (xs - mean)
        new_s[mask_good] = np.where(
            pick[mask_good, None], g_step[mask_good], a_step[mask_good]
        )
        mask_avg = (np.arange(n) >= good) & (np.arange(n) < avg)
        new_s[mask_avg] = xs[mask_avg] + gauss[mask_avg] * (mean - xs[mask_avg])
        new_s[avg:] = ctx.bounds.sample(rng, n - avg)
        low, high = self.bounds(bounds)
        inv = np.empty(n, dtype=int)
        inv[order] = np.arange(n)
        new_x = new_s[inv]
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

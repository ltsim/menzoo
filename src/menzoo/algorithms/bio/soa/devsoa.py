"""DevelopedSeagullOptimizationAlgorithm"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.bio.soa.operators import (
    SeagullOptimizationAlgorithmOperatorMixin,
)

__all__ = ["DevelopedSeagullOptimizationAlgorithm"]


@cm.template
class DevelopedSeagullOptimizationAlgorithm(SeagullOptimizationAlgorithmOperatorMixin):
    """Developed seagull optimization algorithm (mealpy ``DevSOA``).

    Dhiman, G., & Kumar, V. (2019). Seagull optimization algorithm.
    *Knowledge-Based Systems*, 165, 169-196.

    Development variant: the attack kick is scaled by a standard normal
    draw and candidates are accepted greedily.

    Attributes:
        fc: collision-avoidance frequency parameter."""

    fc: cm.Argument[float, (1.0, 10.0), 2.0]

    def initialize(self, ctx: Context) -> None:
        """Seed the seagulls uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one developed seagull generation.

        Pipeline: derive the decaying drift, sample the spiral, kick
        toward the best seagull scaled by a normal draw, clip and accept
        greedily.

        Args:
            e: current epoch index (drives the ``A`` schedule).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = cm.cast(x[order[0]], dtype=float)

        fc = float(self.fc)
        big_a = fc - fc * e / ctx.epochs
        bee = self.MIGRATION_GAIN * big_a * big_a * rng.random(n)
        disp = np.abs(big_a * x + (bee[:, None] * (gbest - x)))
        k = rng.uniform(0.0, self.SPIRAL_TURNS * np.pi, n)
        r = np.exp(k)
        spiral = r * np.cos(k) * r * np.sin(k) * (r * k)
        kick = rng.standard_normal(n)[:, None] * np.tile(gbest, (n, 1))
        cand = self.attack(disp, spiral[:, None], kick)
        low, high = self.bounds(bounds)
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

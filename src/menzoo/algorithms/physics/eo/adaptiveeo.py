"""AdaptiveEquilibriumOptimizer"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.physics.eo.operators import (
    EquilibriumOptimizerOperatorMixin,
)

__all__ = ["AdaptiveEquilibriumOptimizer"]


@cm.template
class AdaptiveEquilibriumOptimizer(EquilibriumOptimizerOperatorMixin):
    """Adaptive equilibrium optimizer.

    Faramarzi, A., Heidarinejad, M., Stephens, B., & Mirjalili, S.
    (2020). Equilibrium optimizer: a novel optimization algorithm.
    *Knowledge-Based Systems*, 191, 105190 (adaptive variant, as in
    mealpy ``AdaptiveEO``).

    Candidates no better than the population mean fitness are shrunk by
    a random factor in ``[0.5, 1.5]``before selection.

    Attributes:
        SHRINK_BASE: lower bound of the random shrink factor in ``[0.5, 1.5]``."""

    #: Lower bound of the shrink factor $0.5 + U(0, 1)$.
    SHRINK_BASE: cm.Constant[float, 0.5]

    def initialize(self, ctx: Context) -> None:
        """Seed the particles uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one adaptive equilibrium generation.

        In order: build the pool, sample the candidates, shrink the
        candidates no better than the population mean, then clip and
        greedily select.

        Args:
            e: current epoch index (drives the decay `` t``).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        t = (1.0 - (e + 1) / ctx.epochs) ** (self.DECAY_EXPONENT * (e + 1) / ctx.epochs)
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        pool = self.equilibrium_pool(x, order)
        new_x = self.candidates(rng, x, pool, float(t))
        avg = float(np.mean(f))
        worse = np.array([not self.improves(float(fi), avg, ctx.sense) for fi in f])
        new_x[worse] *= self.SHRINK_BASE + rng.random((int(np.sum(worse)), x.shape[1]))
        low, high = self.bounds(bounds)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

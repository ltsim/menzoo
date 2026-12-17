"""ModifiedEquilibriumOptimizer"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.physics.eo.operators import (
    EquilibriumOptimizerOperatorMixin,
)

__all__ = ["ModifiedEquilibriumOptimizer"]


@cm.template
class ModifiedEquilibriumOptimizer(EquilibriumOptimizerOperatorMixin):
    """Modified equilibrium optimizer with mutation and search stages.

    Faramarzi, A., Heidarinejad, M., Stephens, B., & Mirjalili, S.
    (2020). Equilibrium optimizer: a novel optimization algorithm.
    *Knowledge-Based Systems*, 191, 105190 (modified variant, as in
    mealpy ``ModifiedEO``).

    After the base step, the best third is mutated with Gaussian noise
    (`mutate`) and a search stage probes around the pool mean by
    relocating the worst third.

    Attributes:
        ELITE_DIVISOR: population divisor giving the elite/worst third size."""

    #: Population divisor giving the elite/worst group size.
    ELITE_DIVISOR: cm.Constant[int, 3]

    def initialize(self, ctx: Context) -> None:
        """Seed the particles uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one modified equilibrium generation.

        In order: base equilibrium step, Gaussian mutation of the best
        third, then a search-stage probe placed on the worst third,
        each stage clipped and greedily accepted.

        Args:
            e: current epoch index (drives the decay ``t``).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        t = (1.0 - (e + 1) / ctx.epochs) ** (self.DECAY_EXPONENT * (e + 1) / ctx.epochs)
        low, high = self.bounds(bounds)

        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        pool = self.equilibrium_pool(x, order)
        self.greedy(
            ctx.buff,
            pop,
            self.clip(self.candidates(rng, x, pool, float(t)), low, high),
            ctx.sense,
        )

        plen = max(n // self.ELITE_DIVISOR, 1)
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        s1 = order[:plen]
        mut = self.mutate(
            np.asarray(x[s1], dtype=float),
            np.asarray(rng.standard_normal((plen, ndim)), dtype=float),
        )
        full = x.copy()
        full[s1] = mut
        self.greedy(ctx.buff, pop, self.clip(full, low, high), ctx.sense)

        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        mean = np.mean(x[order[:plen]], axis=0)
        span = rng.random((plen, ndim)) * (
            low + rng.random((plen, ndim)) * (high - low)
        )
        probe = (pool[0] - mean) - span
        full = x.copy()
        victims = order[-plen:]
        full[victims] = probe
        self.greedy(ctx.buff, pop, self.clip(full, low, high), ctx.sense)

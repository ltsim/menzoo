"""Arithmetic optimization algorithm (AOA) family.

Implements the arithmetic optimization algorithm of Abualigah et al.
(2021). Each candidate is rebuilt by one of the four arithmetic rules:
division and multiplication widen the search (exploration) while
addition and subtraction narrow it (exploitation). The math-optimizer
accelerated (MOA) coefficient ramps from ``moa_min`` to ``moa_max`` and
the math-optimizer probability (MOP) decays nonlinearly, steering the
balance from exploration to exploitation.

Operator inventory (all vectorized):

* `arithmetic_move`
  —
  the four-rule arithmetic update (``@cm.reduce``).
*``greedy``/``clip``— inherited elitist selection and bound repair
  from [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.mathematics.aoa.operators import (
    ArithmeticOptimizationAlgorithmOperatorMixin,
)

__all__ = [
    "ArithmeticOptimizationAlgorithm",
    "ArithmeticOptimizationAlgorithmOperatorMixin",
]


@cm.template
class ArithmeticOptimizationAlgorithm(ArithmeticOptimizationAlgorithmOperatorMixin):
    """Arithmetic optimization algorithm.

    Abualigah, L., Diabat, A., Mirjalili, S., Abd Elaziz, M., &
    Gandomi, A. H. (2021). The arithmetic optimization algorithm.
    *Computer Methods in Applied Mechanics and Engineering*, 376, 113609.

    Attributes:
        alpha: sensitivity exponent of the MOP decay.
        miu: exploration sensitivity control.
        moa_min: MOA at epoch zero.
        moa_max: MOA at the final epoch."""

    alpha: cm.Argument[int, (2, 10), 5]
    miu: cm.Argument[float, (0.1, 2.0), 0.5]
    moa_min: cm.Argument[float, (0.0, 0.41), 0.2]
    moa_max: cm.Argument[float, (0.41, 1.0), 0.9]

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one AOA generation: move, clip, elitist select.

        Args:
            e: current epoch index (drives MOA and MOP).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = np.asarray(x[order[0]], dtype=float)

        moa = self.moa_min + e * (self.moa_max - self.moa_min) / ctx.epochs
        mop = 1.0 - (e + 1) ** (1.0 / self.alpha) / ctx.epochs ** (1.0 / self.alpha)

        low, high = self.bounds(bounds)
        span = high - low
        r1 = rng.random((n, bounds.ndim))
        r23 = rng.random((n, bounds.ndim))
        new_x = self.arithmetic_move(
            x, gbest, span, low, r1, r23, float(mop), float(moa), float(self.miu)
        )
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

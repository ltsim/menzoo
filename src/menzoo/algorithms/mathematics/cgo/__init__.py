"""Chaos game optimization (CGO) family.

Implements the chaos game optimization of Talatahari & Azizi (2021).
Each agent is a point of a Sierpinski-triangle-like chaos game: three
randomly chosen companions define a temporary mean, and four seed
positions are formed from the agent, the best solution, that mean and a
random mutation. The best seed per agent survives and is kept by
elitist selection.

Operator inventory (all vectorized):

* `chaos_seeds`
  — the four
  chaos-game seeds for one agent (``@cm.precompile``).
* `evaluate`
  — chunked fitness
  scoring through the snapshot buffer (``@staticmethod``).
*``clip``/``greedy``— inherited bound repair and elitist selection
  from [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.mathematics.cgo.operators import (
    ChaosGameOptimizationOperatorMixin,
)

__all__ = [
    "ChaosGameOptimization",
    "ChaosGameOptimizationOperatorMixin",
]


@cm.template
class ChaosGameOptimization(ChaosGameOptimizationOperatorMixin):
    """Chaos game optimization.

    Talatahari, S., & Azizi, M. (2021). Chaos game optimization: a novel
    metaheuristic algorithm. *Artificial Intelligence Review*, 54(2),
    917-1004."""

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one chaos-game generation.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = np.asarray(x[order[0]], dtype=float)

        low, high = self.bounds(bounds)
        seeds = np.empty((4 * n, ndim), dtype=float)
        for idx in range(n):
            s1, s2, s3 = rng.choice(n, 3, replace=False)
            mg = (x[s1] + x[s2] + x[s3]) / 3.0
            alphas = np.array(
                [rng.random(), 2.0 * rng.random(), 1.0 + rng.random() * rng.random()]
            )
            beta = rng.integers(0, 2, 3).astype(float)
            gama = rng.integers(0, 2, 3).astype(float)
            k = int(rng.integers(0, ndim + 1))
            mut = np.zeros(ndim)
            if k > 0:
                k_idx = rng.choice(ndim, k, replace=False)
                mut[k_idx] = rng.uniform(0, 1, k)
            seeds[4 * idx : 4 * idx + 4] = self.chaos_seeds(
                x[idx], gbest, mg, alphas, beta, gama, mut
            )
        seeds = self.clip(seeds, low, high)
        fits = self.evaluate(ctx.buff, seeds)

        best_x = np.empty_like(x)
        for idx in range(n):
            if ctx.sense == "min":
                b = int(np.argmin(fits[4 * idx : 4 * idx + 4]))
            else:
                b = int(np.argmax(fits[4 * idx : 4 * idx + 4]))
            best_x[idx] = seeds[4 * idx + b]

        self.greedy(ctx.buff, pop, best_x, ctx.sense)

"""Gradient-based optimizer (GBO) family.

Implements the gradient-based optimizer of Ahmadianfar et al. (2020).
Each candidate follows a numerical gradient search rule built from two
random positions and a set of direction vectors, then combines three
search curves (``x1``,``x2``,``x3``) with per-row weights ``ra`` and
``rb``. A random escape phase replaces some candidates with local
perturbations around the best solution, and the control parameters
``beta`` and ``alpha`` decay over the run to shift exploration towards
exploitation.

Operator inventory (all vectorized):

* `blend`
  — per-element blend
  of the three search curves (``@cm.vectorize``).
*``greedy``/``clip``— inherited elitist selection and bound repair
  from [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.mathematics.gbo.operators import (
    GradientBasedOptimizerOperatorMixin,
)

__all__ = [
    "GradientBasedOptimizer",
    "GradientBasedOptimizerOperatorMixin",
]


@cm.template
class GradientBasedOptimizer(GradientBasedOptimizerOperatorMixin):
    """Gradient-based optimizer.

    Ahmadianfar, I., Bozorg-Haddad, O., & Chu, X. (2020).
    Gradient-based optimizer: a new metaheuristic optimization algorithm.
    *Information Sciences*, 540, 131-159.

    Attributes:
        pr: probability of the random escape phase.
        beta_min: gradient control at the final epoch.
        beta_max: gradient control at epoch zero."""

    pr: cm.Argument[float, (0.0, 1.0), 0.5]
    beta_min: cm.Argument[float, (0.0, 2.0), 0.2]
    beta_max: cm.Argument[float, (0.0, 5.0), 1.2]

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one gradient-based generation.

        Args:
            e: current epoch index (drives ``beta``/``alpha``).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = x[order[0]]
        gworst = x[order[-1]]
        low, high = self.bounds(bounds)

        beta = (
            self.beta_min
            + (self.beta_max - self.beta_min) * (1 - (e / ctx.epochs) ** 3) ** 2
        )
        alpha = abs(beta * np.sin(3 * np.pi / 2 + np.sin(beta * 3 * np.pi / 2)))
        eps = 5e-3 * rng.random()

        idxs = np.arange(n)
        r14 = np.array(
            [rng.choice(idxs[idxs != i], 4, replace=False) for i in range(n)]
        )
        r0 = (x[r14[:, 0]] + x[r14[:, 1]] + x[r14[:, 2]] + x[r14[:, 3]]) / 4.0
        p1 = 2 * rng.random(n) * alpha - alpha
        p2 = 2 * rng.random(n) * alpha - alpha
        delta = 2 * rng.random((n, ndim)) * np.abs(r0 - x)
        step = (gbest - x[r14[:, 0]] + delta) / 2.0
        dx = rng.integers(0, n, n)[:, None] * np.abs(step)
        gn = rng.standard_normal((n, ndim))
        gr = rng.random((n, ndim))
        denom = gworst - gbest + eps
        x1 = x - gn * p1[:, None] * 2 * dx * x / denom + gr * p2[:, None] * (gbest - x)
        z = x - gn * 2 * dx * x / denom
        yp = gr * ((z + x) / 2 + rng.random((n, ndim)) * dx)
        yq = gr * ((z + x) / 2 - rng.random((n, ndim)) * dx)
        x2 = (
            gbest
            - gn * p1[:, None] * 2 * dx * x / (yp - yq + eps)
            + gr * p2[:, None] * (x[r14[:, 0]] - x[r14[:, 1]])
        )
        x3 = x - p1[:, None] * (x2 - x1)
        ra = rng.random(n)
        rb = rng.random(n)
        pos = self.blend(x1, x2, x3, ra[:, None], rb[:, None])

        esc = rng.random(n) < self.pr
        if np.any(esc):
            f1 = rng.uniform(-1, 1, n)
            f2 = rng.standard_normal(n)
            l1 = np.round(1 - rng.random(n))
            u1 = l1 * 2 * rng.random(n) + (1 - l1)
            u2 = l1 * rng.random(n) + (1 - l1)
            u3 = l1 * rng.random(n) + (1 - l1)
            l2 = np.round(1 - rng.random(n))
            xr = rng.uniform(low, high, (n, ndim))
            xp = x[rng.integers(0, n, n)]
            xm = l2[:, None] * xp + (1 - l2)[:, None] * xr
            flip = rng.random(n) < 0.5
            term = (
                u3[:, None] * (x2 - x1) + u2[:, None] * (x[r14[:, 0]] - x[r14[:, 1]])
            ) / 2.0
            alt = np.where(
                flip[:, None],
                pos
                + f1[:, None] * (u1[:, None] * gbest - u2[:, None] * xm)
                + f2[:, None] * p1[:, None] * term,
                gbest
                + f1[:, None] * (u1[:, None] * gbest - u2[:, None] * xm)
                + f2[:, None] * p1[:, None] * term,
            )
            pos = np.where(esc[:, None], alt, pos)

        self.greedy(ctx.buff, pop, self.clip(pos, low, high), ctx.sense)

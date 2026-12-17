"""Runge Kutta optimizer (RUN) family.

Implements the RUN optimizer of Ahmadianfar et al. (2021). Each epoch
builds the four Runge-Kutta slopes from a per-agent best/worst pair and
combines them into a search-mechanism step; an enhanced solution quality
stage then refines the population around a weighted average of the best
solution. The step controls decay over the run, shifting exploration
towards exploitation.

Operator inventory (all vectorized):

* `slope_blend`
  — the classic
  RK4 slope blend (``@cm.vectorize``).
* `search_step`
  — the RUN search
  mechanism of Eq. 18 (``@cm.reduce``).
*``greedy``/``clip``— inherited elitist selection and bound repair
  from [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.mathematics.run.operators import (
    RungeKuttaOptimizerOperatorMixin,
)

__all__ = [
    "RungeKuttaOptimizer",
    "RungeKuttaOptimizerOperatorMixin",
]


@cm.template
class RungeKuttaOptimizer(RungeKuttaOptimizerOperatorMixin):
    """Runge Kutta optimizer.

    Ahmadianfar, I., Heidari, A. A., Gandomi, A. H., Chu, X., & Chen, H.
    (2021). RUN beyond the metaphor: an efficient optimization algorithm
    based on Runge Kutta method. *Expert Systems with Applications*,
    181, 115079."""

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one RUN generation: search mechanism then quality stage.

        Args:
            e: current epoch index (drives the decaying controls).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = x[order[0]]
        x_avg = np.mean(x, axis=0)
        low, high = self.bounds(bounds)
        span = high - low

        decay = float(np.exp(-self.DECAY_RATE * e / ctx.epochs))
        fdecay = float(self.GAIN * np.exp(-self.FAST_DECAY * e / ctx.epochs))
        sf = 2.0 * (0.5 - rng.random(n)) * fdecay

        triplets = np.array(
            [rng.choice(np.delete(np.arange(n), i), 3, replace=False) for i in range(n)]
        )
        ta, tb = triplets[:, 0], triplets[:, 1]
        # best of the triplet (xb) vs. the other (xw), per-agent orientation
        if ctx.sense == "min":
            xb_idx = np.where(
                (f[ta] < f[tb]) & (f[ta] < f[triplets[:, 2]]),
                ta,
                np.where(f[tb] < f[triplets[:, 2]], tb, triplets[:, 2]),
            )
        else:
            xb_idx = np.where(
                (f[ta] > f[tb]) & (f[ta] > f[triplets[:, 2]]),
                ta,
                np.where(f[tb] > f[triplets[:, 2]], tb, triplets[:, 2]),
            )
        if ctx.sense == "min":
            cur_better = (f <= f[xb_idx])[:, None]
        else:
            cur_better = (f >= f[xb_idx])[:, None]
        xb = np.where(cur_better, x, x[xb_idx])
        xw = np.where(cur_better, x[xb_idx], x)

        gama = (
            rng.random(n)[:, None] * (x - rng.uniform(0, 1, (n, ndim)) * span) * decay
        )
        stp = rng.uniform(0, 1, (n, ndim)) * ((gbest - rng.random() * x_avg) + gama)
        dx = 2 * rng.uniform(0, 1, (n, ndim)) * np.abs(stp)
        c_ = rng.integers(1, 3, n) * (1 - rng.random(n))
        r1 = rng.random((n, ndim))
        r2 = rng.random((n, ndim))
        s1 = rng.random(n)
        k1 = 0.5 * (s1[:, None] * xw - c_[:, None] * xb)
        k2 = 0.5 * (
            rng.random(n)[:, None] * (xw + r2 * k1 * dx / 2)
            - (c_[:, None] * xb + r1 * k1 * dx / 2)
        )
        k3 = 0.5 * (
            rng.random(n)[:, None] * (xw + r2 * k2 * dx / 2)
            - (c_[:, None] * xb + r1 * k2 * dx / 2)
        )
        k4 = 0.5 * (
            rng.random(n)[:, None] * (xw + r2 * k3 * dx)
            - (c_[:, None] * xb + r1 * k3 * dx)
        )
        sm = self.slope_blend(k1, k2, k3, k4)

        ell = rng.choice(2, (n, ndim)).astype(float)
        xc = ell * x + (1 - ell) * x[ta]
        xm = ell * gbest + (1 - ell) * x[order[0]]
        rr = rng.choice(np.array([1.0, -1.0]), (n, ndim))
        g = 2 * rng.random(n)
        mu = 0.5 + rng.uniform(0, 1, (n, ndim))
        pick = rng.random(n)
        pos = self.search_step(
            xc,
            xm,
            x[ta],
            x[tb],
            sm,
            np.broadcast_to(sf[:, None], (n, ndim)),
            np.broadcast_to(g[:, None], (n, ndim)),
            rr,
            mu,
            np.broadcast_to(pick[:, None], (n, ndim)),
        )
        self.greedy(ctx.buff, pop, self.clip(pos, low, high), ctx.sense)

        # Enhanced solution quality (Eqs. 19-20), greedy per agent.
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = x[order[0]]
        w = (rng.uniform(0, 1, (n, ndim)) * 2) * float(
            np.exp(-self.ENHANCED_DECAY * rng.random() * e / ctx.epochs)
        )
        beta = rng.random((n, ndim))
        x_ave = (x[ta] + x[tb] + x[triplets[:, 2]]) / 3.0
        x_new1 = beta * gbest + (1 - beta) * x_ave
        u = 2 * rng.random((n, ndim))
        t1 = x_new1 + float(np.floor(rng.uniform(-1, 2, 1)[0])) * w * np.abs(
            rng.standard_normal((n, ndim)) + (x_new1 - x_ave)
        )
        t2 = (
            x_new1
            - x_ave
            + float(np.floor(rng.uniform(-1, 2, 1)[0]))
            * w
            * np.abs(rng.standard_normal((n, ndim)) + u * x_new1 - x_ave)
        )
        x_new2 = np.where(w < 1, t1, t2)
        self.greedy(ctx.buff, pop, self.clip(x_new2, low, high), ctx.sense)

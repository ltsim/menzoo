"""Child Drawing Development Optimization (CDDO).

Abdulhameed & Rashid (2022) model how a child learns to draw: low
hand-pressure sketches are refined toward a personal best and the global
best with level-rate ``lr`` and skill-rate ``sr`` weights, while
golden-ratio drawings ($1.5 < gr < 2.0$) copy a learnt pattern with
creativity. The rates adapt inside every generation, balancing
exploitation (drawing from memory) and exploration (copying a pattern or
inventing).

Operator inventory (all vectorized):

* `draw`
  — the
  level/skill-rate drawing update (``@cm.precompile``, parallel, per-row
``gr`` rate).
*``uniform``/``bounds``/``clip``/``greedy``— inherited helpers from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Abdulhameed, S., & Rashid, T. A. (2022). Child drawing
development optimization algorithm based on child's cognitive development.
*Arabian Journal for Science and Engineering*, 47, 1337-1351."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.human.cddo.operators import (
    ChildDrawingDevelopmentOptimizationOperatorMixin,
)

__all__ = [
    "ChildDrawingDevelopmentOptimization",
    "ChildDrawingDevelopmentOptimizationOperatorMixin",
]


@cm.template
class ChildDrawingDevelopmentOptimization(
    ChildDrawingDevelopmentOptimizationOperatorMixin
):
    """Child Drawing Development Optimization.

    Abdulhameed, S., & Rashid, T. A. (2022). Child drawing development
    optimization algorithm based on child's cognitive development. *Arabian
    Journal for Science and Engineering*, 47, 1337-1351.

    Low hand-pressure drawings are refined through
    `draw`
      ;
    golden-ratio drawings copy a learnt pattern; dynamic ``lr``/``sr``
    rates adapt per improvement.

    Attributes:
        pattern_size: number of best drawings kept as the pattern set.
        creativity_rate: blend weight of the local drawing when copying.
        plocal: Personal-best drawing remembered by each child.
        gr: Golden-ratio rate of each child built from two dimensions.
        lr: Level-rate weight of the drawing update.
        sr: Skill-rate weight of the drawing update."""

    pattern_size: cm.Argument[int, (1, 1000), 10]
    creativity_rate: cm.Argument[float, (0.0, 1.0), 0.1]

    plocal: cm.Variable[np.ndarray]
    gr: cm.Variable[np.ndarray]
    lr: cm.Variable[float]
    sr: cm.Variable[float]

    def initialize(self, ctx: Context) -> None:
        """Seed the drawings and derive their golden-ratio rates.

        Each child's ``gr`` is built from two random dimensions (the paper's
        golden-ratio rule) and the initial ``lr``/``sr`` are random.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        gr = np.empty(n, dtype=float)
        for i in range(n):
            p1 = int(ctx.rng.integers(0, ctx.bounds.ndim))
            p2 = int(ctx.rng.integers(0, ctx.bounds.ndim))
            gr[i] = x[i, p2] if x[i, p1] == 0.0 else x[i, p1] + x[i, p2] / x[i, p1]
        self.plocal = x.copy()
        self.gr = gr
        self.lr = float(ctx.rng.uniform(self.RATE_MIN, self.RATE_MAX))
        self.sr = float(ctx.rng.uniform(self.RATE_MIN, self.RATE_MAX))

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one child-drawing generation.

        Pipeline: draw candidates with the current rates, apply the
        hand-pressure and golden-ratio branches (adapting ``lr``/``sr``),
        keep the winners and update each child's personal best.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = cm.cast(x[order[0]], dtype=float)
        pl = cm.cast(self.plocal, float)
        if pl.shape != (n, ndim):
            pl = x.copy()
        gr = cm.cast(self.gr, float)
        lr, sr = float(self.lr), float(self.sr)
        k = min(int(self.pattern_size), n)
        pattern = x[order[:k]]
        new_x = x.copy()
        low, high = self.bounds(bounds)
        r1 = rng.random((n, ndim))
        r2 = rng.random((n, ndim))
        drawn = self.draw(x, pl, gbest, gr, r1, r2, lr, sr)
        for i in range(n):
            pp = int(rng.integers(0, ndim))
            # hand pressure is drawn inside the problem bounds (paper Eq. 2)
            if x[i, pp] <= rng.uniform(low[pp], high[pp]):
                new_x[i] = drawn[i]
                lr = float(rng.integers(6, 11)) / 10.0
                sr = float(rng.integers(6, 11)) / 10.0
            elif self.GOLDEN_LOW < float(gr[i]) < self.GOLDEN_HIGH:
                new_x[i] = (
                    pattern[int(rng.integers(0, k))]
                    - float(self.creativity_rate) * pl[i]
                )
                lr = float(rng.integers(0, 6)) / 10.0
                sr = float(rng.integers(0, 6)) / 10.0
        self.lr, self.sr = lr, sr
        new_x = self.clip(new_x, low, high)
        before = cm.cast(pop.F[:n], float)
        self.greedy(ctx.buff, pop, new_x, ctx.sense)
        after = cm.cast(pop.F[:n], float)
        cur = cm.cast(pop.X[:n], float)
        pl_new = pl.copy()
        for i in range(n):
            if int(cm.best_index([after[i], before[i]], ctx.sense)) == 0:
                pl_new[i] = cur[i]
        self.plocal = pl_new

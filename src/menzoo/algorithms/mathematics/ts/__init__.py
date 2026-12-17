"""Tabu search (TS) family.

**Model.** A single current point is moved to the best neighbour in a
Gaussian neighbourhood each epoch, even when that neighbour is worse. A
short-term tabu list forbids returning near recently visited points, and
the neighbourhood step halves after ``patience`` epochs without a new best.

**Metaphor.** Tabu search (Glover, 1989) steers a local search through a
memory structure: recently visited solutions are marked "tabu" for a
number of iterations so the walk escapes local optima without cycling.

**Balance.** The Gaussian ``radius`` controls the neighbourhood width;
``tabu_radius`` and ``tenure`` control how strongly recently visited
regions are excluded, and the patience halving shifts from exploration
to exploitation when progress stalls.

**Operators.** `offset`
  (the Gaussian neighbour step, ``@cm.vectorize``) and `draw`
  (the tabu-aware neighbour sampler, ``@staticmethod``), plus the
  inherited globals ``self.uniform``, ``self.clip``, ``self.bounds`` and
  ``self.beats``.

**Reference.** Glover, F. (1989). Tabu search, part I. *ORSA Journal on
Computing*, 1(3), 190-206; continuous form after Chelouah, R., & Siarry,
P. (2000). Tabu search applied to global optimization. *European Journal
of Operational Research*, 123(2), 256-270."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.mathematics.ts.operators import (
    TabuSearchOperatorMixin,
)

__all__ = [
    "TabuSearch",
    "TabuSearchOperatorMixin",
]


@cm.template
class TabuSearch(TabuSearchOperatorMixin):
    """Continuous tabu search around a single current point.

    Glover, F. (1989). Tabu search, part I. *ORSA Journal on Computing*,
    1(3), 190-206; continuous form after Chelouah, R., & Siarry, P. (2000).
    Tabu search applied to global optimization. *European Journal of
    Operational Research*, 123(2), 256-270.

    Each epoch samples the population as Gaussian neighbours of the current
    point, redraws those inside the tabu radius of a recently visited point,
    and moves to the best neighbour even when it is worse. The neighbourhood
    halves after ``patience`` epochs without a new best.

    Attributes:
        radius: initial neighbourhood step as a fraction of the box span.
        tabu_radius: forbidden radius around recently visited points.
        tenure: number of recent points kept in the tabu list.
        patience: stalled epochs before the neighbourhood step halves.
        cur_x: current point the neighbourhood is centred on.
        tabu: recent points excluded by the tabu radius.
        step: current neighbourhood step fraction.
        best_f: best fitness recorded so far.
        stall: consecutive epochs since the last best-fitness improvement."""

    radius: cm.Argument[float, (0.0, 1.0), 0.1]
    tabu_radius: cm.Argument[float, (0.0, 1.0), 0.02]
    tenure: cm.Argument[int, (1, 1000), 10]
    patience: cm.Argument[int, (1, 1000), 10]

    cur_x: cm.Variable[np.ndarray]
    tabu: cm.Variable[np.ndarray]
    step: cm.Variable[float]
    best_f: cm.Variable[float]
    stall: cm.Variable[int]

    def initialize(self, ctx: Context) -> None:
        """Seed the population and start the tabu walk from its best point.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        best = cm.best_index(f, ctx.sense)
        self.cur_x = x[best].copy()
        self.tabu = self.cur_x[None, :].copy()
        self.step = float(self.radius)
        self.best_f = float(f[best])
        self.stall = 0

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one tabu-search epoch around the current point.

        In order: draw the Gaussian neighbourhood (redrawing tabu hits),
        score it, move to its best point, push the old point onto the tabu
        list, track the best fitness and halve the step on a stall.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        low, high = self.bounds(bounds)
        span = high - low
        cur = cm.cast(self.cur_x, float).reshape(bounds.ndim).copy()
        tabu = np.asarray(self.tabu, dtype=float)
        n = pop.size

        cand = self.draw(
            rng,
            cur,
            float(self.step),
            span,
            low,
            high,
            n,
            tabu,
            float(self.tabu_radius),
            int(self.REDRAW_ATTEMPTS),
        )
        pop.compute << cand

        f = cm.cast(pop.F[:n], float)
        i = cm.best_index(f, ctx.sense)
        self.cur_x = cand[i].copy()
        self.tabu = np.vstack([tabu, cur[None, :]])[-int(self.tenure) :]
        if self.beats(float(f[i]), float(self.best_f), ctx.sense):
            self.best_f = float(f[i])
            self.stall = 0
        else:
            self.stall = int(self.stall) + 1
        if int(self.stall) >= int(self.patience):
            self.step = max(float(self.step) / 2.0, float(self.MIN_STEP))
            self.stall = 0

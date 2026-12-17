"""Culture Algorithm (CA).

Reynolds (1994) models cultural evolution: a population of individuals
lives alongside a belief space that stores the range of accepted members.
Offspring are sampled uniformly inside that belief space box, so the search
box itself adapts (exploitation), while tournament selection among the
union of parents and children keeps population diversity (exploration).
After every generation the belief box is re-derived from the most accepted
fraction of the population.

Operator inventory (all vectorized):

* `spawn`
  — sample offspring inside the
  belief-space box (``@cm.reduce``, per-dimension bounds broadcast over the
  row axis, like [`clip`][menzoo.operators.clip]).
*``uniform``/``score``/``bounds``/``clip``/``greedy``— inherited
  helpers from [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Reynolds, R. G. (1994). An introduction to cultural algorithms.
*Proceedings of the 3rd Annual Conference on Evolutionary Programming*,
131-139."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.human.ca.operators import (
    CultureAlgorithmOperatorMixin,
)

__all__ = [
    "CultureAlgorithm",
    "CultureAlgorithmOperatorMixin",
]


@cm.template
class CultureAlgorithm(CultureAlgorithmOperatorMixin):
    """Culture Algorithm.

    Reynolds, R. G. (1994). An introduction to cultural algorithms.
    *Proceedings of the 3rd Annual Conference on Evolutionary Programming*,
    131-139.

    The belief space stores the range of the accepted individuals; faithful
    offspring are spawned inside it and tournament selection merges parents
    and children.

    Attributes:
        accepted_rate: fraction of best members defining the belief box.
        belief_low: Lower corner of the belief-space box.
        belief_high: Upper corner of the belief-space box."""

    accepted_rate: cm.Argument[float, (0.0, 1.0), 0.15]

    belief_low: cm.Variable[np.ndarray]
    belief_high: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the population and start the belief box at the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        low, high = self.bounds(ctx.bounds)
        self.belief_low = cm.cast(low, dtype=float)
        self.belief_high = cm.cast(high, dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one cultural generation.

        Pipeline: spawn offspring inside the belief box, clip them, score
        them, tournament-select from the union of parents and children,
        keep the winners and refresh the belief box from the accepted
        fraction.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        bl = cm.cast(self.belief_low, float)
        bh = cm.cast(self.belief_high, float)
        child = self.spawn(bl, bh, rng.random((n, ndim)))
        low, high = self.bounds(bounds)
        child = self.clip(child, low, high)
        # Score the children, then tournament-select from the union.
        cf = self.score(ctx.buff, child)
        new_x = x.copy()
        for i in range(n):
            a, b = rng.choice(2 * n, 2, replace=False)
            fa = f[a] if a < n else cf[a - n]
            fb = f[b] if b < n else cf[b - n]
            winner = a if int(cm.best_index([fa, fb], ctx.sense)) == 0 else b
            if winner < n:
                new_x[i] = x[winner]
            else:
                new_x[i] = child[winner - n]
        # Write the tournament winners back greedily.
        self.greedy(ctx.buff, pop, new_x, ctx.sense)
        xs = cm.cast(pop.X[:n], float)
        fs = cm.cast(pop.F[:n], float)
        order = np.argsort(self.cost(fs, ctx.sense), kind="stable")
        k = max(1, int(float(self.accepted_rate) * n))
        acc = xs[order[:k]]
        self.belief_low = np.min(acc, axis=0)
        self.belief_high = np.max(acc, axis=0)

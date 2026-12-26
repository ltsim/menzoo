"""Grid search (GS) family.

The deterministic grid-search baseline: the box is partitioned into
``grid_size`` evenly spaced levels per dimension (endpoints included),
and the Cartesian product of those levels is enumerated in flat index
order, ``pop_size`` points per epoch. The grid wraps around when it is
exhausted.

Operator inventory (all vectorized):

* `interpolate`
  — map a unit grid coordinate into its box interval (``@cm.vectorize``).
* `grid_batch`
  — decode a range of flat grid indices into bounded coordinates
  (``@staticmethod``).

**Reference.** Kolda, T. G., Lewis, R. M., & Torczon, V. (2003).
Optimization by direct search: New perspectives on some classical and
modern methods. *SIAM Review*, 45(3), 385-482."""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.mathematics.gs.operators import (
    GridSearchOperatorMixin,
)

__all__ = [
    "GridSearch",
    "GridSearchOperatorMixin",
]


@cm.template
class GridSearch(GridSearchOperatorMixin):
    """Deterministic Cartesian grid search.

    Kolda, T. G., Lewis, R. M., & Torczon, V. (2003). Optimization by
    direct search: New perspectives on some classical and modern methods.
    *SIAM Review*, 45(3), 385-482.

    Each epoch evaluates the next ``pop_size`` points of a regular grid
    with ``grid_size`` levels per dimension, wrapping when the grid is
    exhausted.

    Attributes:
        grid_size: number of evenly spaced levels per dimension.
        next_index: flat index of the first grid point of the next epoch."""

    grid_size: cm.Argument[int, (2, 1000), 10]

    next_index: cm.Variable[int]

    def initialize(self, ctx: Context) -> None:
        """Score the first grid batch and position the grid cursor.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        n = int(pop.size)  # a numpy int cannot take a modulus this large
        low, high = self.bounds(ctx.bounds)
        levels = int(self.grid_size)
        cand = self.grid_batch(0, n, levels, low, high)
        pop.compute << cand
        self.next_index = n % (levels**ctx.bounds.ndim)

    def evolve(self, e: int, ctx: Context) -> None:
        """Score the next grid batch and advance the grid cursor.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        n = int(pop.size)  # a numpy int cannot take a modulus this large
        low, high = self.bounds(ctx.bounds)
        levels = int(self.grid_size)
        start = int(self.next_index)
        cand = self.grid_batch(start, n, levels, low, high)
        pop.compute << cand
        self.next_index = (start + n) % (levels**ctx.bounds.ndim)

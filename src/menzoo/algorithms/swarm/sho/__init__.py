"""Spotted hyena optimizer (SHO) family.

Implements the spotted hyena optimizer of Dhiman & Kumar (2017). Spotted
hyenas are social hunters that encircle and exhaust prey before attacking:
each hyena updates its position around the current best (the leading
hyena) with a distance $D = |B * best - X|$ and a control vector
$E = 2 h r - h$. The ``h`` factor decays linearly to zero, shifting the
pack from exploration to exploitation.

Operator inventory:

* `encircle`
  — encircling step
  around the leading hyena (``@cm.vectorize``).
*``uniform``/``bounds``/``clip``/``greedy``— inherited seeding,
  bound expansion, bound repair and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Dhiman, G., & Kumar, V. (2017). Spotted hyena optimizer: A
novel bio-inspired based metaheuristic technique for engineering
applications. *Advances in Engineering Software*, 114, 48-70."""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.swarm.sho.operators import (
    SpottedHyenaOptimizerOperatorMixin,
)

__all__ = [
    "SpottedHyenaOptimizer",
    "SpottedHyenaOptimizerOperatorMixin",
]


@cm.template
class SpottedHyenaOptimizer(SpottedHyenaOptimizerOperatorMixin):
    """Spotted hyena optimizer.

    Dhiman, G., & Kumar, V. (2017). Spotted hyena optimizer: A novel
    bio-inspired based metaheuristic technique for engineering
    applications. *Advances in Engineering Software*, 114, 48-70.

    The reference variant: hyenas encircle the leading hyena through
    `encircle`with the control decay $h = h_factor (1 - t)$.

    Attributes:
        h_factor: initial control coefficient ``h``.
        n_trials: number of attacking trials (retained for parity)."""

    h_factor: cm.Argument[float, (0.0, 10.0), 5.0]
    n_trials: cm.Argument[int, (1, 100), 10]

    def initialize(self, ctx: Context) -> None:
        """Seed the pack uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one spotted-hyena generation.

                Decays the control factor ``h``, samples the ``B``/``E``
                coefficient matrices, then encircles the best through
        `encircle`; the candidates are clipped and selected with
        ``greedy``.

                Args:
                    e: current epoch index (drives the ``h`` decay).
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        t = e / ctx.epochs
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = x[order[0]]
        h = self.h_factor - t * self.h_factor
        b_mat = self.BITE_SCALE * rng.random((n, ndim))
        e_mat = self.BITE_SCALE * h * rng.random((n, ndim)) - h
        low, high = self.bounds(bounds)
        new_x = self.encircle(x, best, b_mat, e_mat)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

"""Circle search algorithm (CircleSA) family.

Implements the circle search algorithm of Qais et al. (2022). Each
candidate slides along a circle centred on the best solution: the
angular step ``w`` shrinks as the run progresses and a decaying tangent
factor controls the radius. Late in the run (``e`` past ``c_factor`` of
the epochs) the step uses a per-row random angle instead of the fixed
``p`` factor, sharpening exploitation.

!!! note
   The collection references list this as ``CircleSA`` from the
``OriginalCSA`` class; the class is renamed to
   `CircleSearchAlgorithm` to avoid colliding with Cuckoo
   Search's ``OriginalCSA``.

Operator inventory (all vectorized):

* `circle_step`
  — the
  circle-geometry update towards the best solution (``@cm.reduce``).
*``greedy``/``clip``— inherited elitist selection and bound repair
  from [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.mathematics.circlesa.operators import (
    CircleSearchAlgorithmOperatorMixin,
)

__all__ = [
    "CircleSearchAlgorithm",
    "CircleSearchAlgorithmOperatorMixin",
]


@cm.template
class CircleSearchAlgorithm(CircleSearchAlgorithmOperatorMixin):
    """Circle search algorithm.

    Qais, M. H., Hasanien, H. M., Turky, R. A., Alghuwainem, S.,
    Tostado-Veliz, M., & Jurado, F. (2022). Circle search algorithm: a
    geometry-based metaheuristic optimization algorithm. *Mathematics*,
    10(10), 1626.

    Attributes:
        c_factor: fraction of the run before the late phase starts."""

    c_factor: cm.Argument[float, (0.0, 1.0), 0.8]

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one circle-search generation: step, clip, elitist select.

        Args:
            e: current epoch index (drives the angular step).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = np.asarray(x[order[0]], dtype=float)

        t = e / ctx.epochs
        a = np.pi - np.pi * t**2
        p = 1.0 - self.ANGULAR_DECAY * t**0.5
        late = 1.0 if e > self.c_factor * ctx.epochs else 0.0
        w = a * rng.random(n) - a
        r = rng.random(n)
        new_x = self.circle_step(
            x,
            gbest,
            np.broadcast_to(w[:, None], (n, ndim)),
            np.broadcast_to(r[:, None], (n, ndim)),
            float(p),
            late,
        )

        low, high = self.bounds(bounds)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

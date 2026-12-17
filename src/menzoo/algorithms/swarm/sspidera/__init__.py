"""Social spider algorithm (SSpiderA) family.

Implements the social spider algorithm of James & Li (2015). Social
spiders live on a communal web and communicate through vibrations: each
spider is attracted to the best spider with vibration strength ``r_a`` and
occasionally mates with a random partner with probability ``p_m``. A
following probability ``p_c`` lets a spider jump to a random position
instead of moving. This is the mealpy developer variant behind this
collection's social spider algorithm entry.

Operator inventory:

* `vibrate`
  — vibration-attenuated
  attraction with mating perturbation (``@cm.vectorize``).
*``uniform``/``bounds``/``clip``/``greedy``— inherited seeding,
  bound expansion, bound repair and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: James, J. Q., & Li, V. O. (2015). A social spider algorithm for
global optimization. *Applied Soft Computing*, 30, 614-627."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.sspidera.operators import (
    SocialSpiderAlgorithmOperatorMixin,
)

__all__ = [
    "SocialSpiderAlgorithm",
    "SocialSpiderAlgorithmOperatorMixin",
]


@cm.template
class SocialSpiderAlgorithm(SocialSpiderAlgorithmOperatorMixin):
    """Social spider algorithm (mealpy DevSSpiderA).

    James, J. Q., & Li, V. O. (2015). A social spider algorithm for global
    optimization. *Applied Soft Computing*, 30, 614-627.

    The reference variant: vibration-attenuated attraction to the best
    through`vibrate`, with mating perturbation ``p_m`` and a
    following probability ``p_c`` that relocates a spider to a random
    position.

    Attributes:
        r_a: vibration attenuation.
        p_c: probability of following a random position.
        p_m: mating perturbation probability."""

    r_a: cm.Argument[float, (0.0, 5.0), 1.0]
    p_c: cm.Argument[float, (0.0, 1.0), 0.7]
    p_m: cm.Argument[float, (0.0, 1.0), 0.1]

    def initialize(self, ctx: Context) -> None:
        """Seed the colony uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one social-spider generation.

        Samples random mates and the following mask, moves the colony
        through`vibrate`, then replaces followers with their random
        mate before clipping and selecting with ``greedy``.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = x[order[0]]
        low, high = self.bounds(bounds)
        mut = rng.uniform(low, high, (n, ndim))
        follow = rng.random(n) < float(self.p_c)
        new_x = self.vibrate(
            x, best, rng.random((n, ndim)), float(self.r_a), float(self.p_m), mut
        )
        new_x = np.where(follow[:, None], new_x, mut)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

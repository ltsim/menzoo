"""Social spider optimization (SSpiderO) family.

Implements the social spider optimization of Cuevas et al. (2013). Spiders
are split into females and males by a random draw; females cooperate
toward the best spider with a vibration-weighted step in
``[fp_min, fp_max]``, adding a second dominance term, while males take a
shorter step toward the best. The female/male split is the balance
between cooperative exploitation and simpler male following.

Operator inventory:

* `cooperate`
  — female
  cooperative versus male dominance move toward the best
  (``@cm.precompile``, parallel over spiders).
*``uniform``/``bounds``/``clip``/``greedy``— inherited seeding,
  bound expansion, bound repair and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Cuevas, E., et al. (2013). A swarm optimization algorithm
inspired in the behavior of the social-spider. *Expert Systems with
Applications*, 40(16), 6374-6384."""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.swarm.sspidero.operators import (
    SocialSpiderOptimizationOperatorMixin,
)

__all__ = [
    "SocialSpiderOptimization",
    "SocialSpiderOptimizationOperatorMixin",
]


@cm.template
class SocialSpiderOptimization(SocialSpiderOptimizationOperatorMixin):
    """Social spider optimization.

    Cuevas, E., et al. (2013). A swarm optimization algorithm inspired in
    the behavior of the social-spider. *Expert Systems with Applications*,
    40(16), 6374-6384.

    The reference variant: a random 70% of the colony is female; females
    and males move through`cooperate`with vibration weights drawn
    from ``[fp_min, fp_max]``.

    Attributes:
        fp_min: lower vibration weight.
        fp_max: upper vibration weight."""

    fp_min: cm.Argument[float, (0.0, 1.0), 0.65]
    fp_max: cm.Argument[float, (0.0, 1.0), 0.9]

    def initialize(self, ctx: Context) -> None:
        """Seed the colony uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one social-spider generation.

                Draws the female/male split and vibration-weighted steps, moves the
                colony through`cooperate`, then clips and selects with
        ``greedy``.

                Args:
                    e: current epoch index.
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = x[order[0]]
        female = (rng.random(n) < self.FEMALE_FRACTION).astype(float)
        w = float(self.fp_min) + (float(self.fp_max) - float(self.fp_min)) * rng.random(
            (n, ndim)
        )
        low, high = self.bounds(bounds)
        new_x = self.cooperate(
            x, best, rng.random((n, ndim)) * w, rng.random((n, ndim)) * w, female
        )
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

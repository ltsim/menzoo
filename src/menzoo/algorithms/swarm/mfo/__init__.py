"""Moth-flame optimization (MFO) family.

Implements the moth-flame optimizer of Mirjalili (2015) and a developed
variant with an adaptive spiral parameter. Moths fly around a set of
flames (the best solutions ranked so far) along a logarithmic spiral; the
number of flames shrinks linearly from the population size to one, so the
moths are drawn from many local guides early to the single best late. The
developed variant additionally decays the spiral tightness parameter.

Model: population-based flier with the ranked flame list as shared memory.

Metaphor: moths navigate by transverse orientation and spiral toward a
light source (the flame), which both attracts them and can trap them.

Balance: many flames and a wide spiral angle explore; the shrinking flame
count and (in the variant) the decaying ``b`` parameter exploit.

Operator inventory:

* `spiral`
  — the logarithmic
  spiral flight around an assigned flame (``@cm.vectorize``; each gene is
  an elementwise function of the moth, its flame, the scalar ``b`` and the
  spiral parameter).
*``uniform``/``clip``/``greedy``— inherited seeding, bound repair
  and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Mirjalili, S. (2015). Moth-flame optimization algorithm: A
novel nature-inspired heuristic paradigm. *Knowledge-Based Systems*, 89,
228-249."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.mfo.basemfo import (
    DevelopedMothFlameOptimization,
)
from menzoo.algorithms.swarm.mfo.operators import (
    MothFlameOptimizationOperatorMixin,
)

__all__ = [
    "DevelopedMothFlameOptimization",
    "MothFlameOptimization",
    "MothFlameOptimizationOperatorMixin",
]


@cm.template
class MothFlameOptimization(MothFlameOptimizationOperatorMixin):
    """Moth-flame optimization.

    Mirjalili, S. (2015). Moth-flame optimization algorithm: A novel
    nature-inspired heuristic paradigm. *Knowledge-Based Systems*, 89,
    228-249.

    The reference variant: the ranked population provides the flames, the
    flame count shrinks linearly to one, and
    `spiral`
      flies each moth
    around its assigned flame with the fixed tightness ``b_param``.

    Attributes:
        b_param: spiral tightness parameter ``b``."""

    b_param: cm.Argument[float, (0.1, 3.0), 1.0]

    def initialize(self, ctx: Context) -> None:
        """Seed the moths uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one moth-flame generation.

        Pipeline: select the shrinking flame list, assign a flame to every
        moth, draw the spiral parameters, apply
        `spiral`
          , clip and keep
        the elitist winners.

        Args:
            e: current epoch index (drives the flame count).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        n_flames = int(max(1, round(n - e * (n - 1) / ctx.epochs)))
        flames = x[order[:n_flames]]
        assign = np.minimum(np.arange(n), n_flames - 1)
        t = rng.uniform(-1.0, 1.0, (n, bounds.ndim))
        low, high = self.bounds(bounds)
        new_x = self.spiral(x, flames[assign], float(self.b_param), t)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

"""Life choice-based optimization (LCO).

Implements the life choice-based optimizer of Khatri et al. (2020). At
each epoch every agent makes one shared life choice: learn from the best
and from the previous agent, follow the mean of the elite agents, or
mirror its position inside the bounds. The developed variant rebalances
the time weight and restarts the middle band uniformly; the improved
variant folds the randoms into the learning step and adds a Gaussian
mutation and a guided-search stage. Choosing among learning, elite
copying and mirroring is the exploration/exploitation balance.

Operator inventory:

* `lco_learn`
  — the
  learn-from-best-and-better update (``@cm.vectorize``, pure
  elementwise math).
* `lco_step`
  — the
  shared three-branch choice (``@staticmethod``, needs ``ctx.rng``).
*``greedy``/``clip``/``bounds``/``uniform``— inherited elitist
  selection, bound repair, bound expansion, and uniform seeding from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
---------
Khatri, A., Gaba, A., Rana, K. P. S., & Kumar, V. (2020). A novel life
choice-based optimizer. *Soft Computing*, 24(12), 9121-9141."""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.human.lco.baselco import (
    DevelopedLifeChoiceBasedOptimization,
)
from menzoo.algorithms.human.lco.improvedlco import (
    ImprovedLifeChoiceBasedOptimization,
)
from menzoo.algorithms.human.lco.operators import (
    LifeChoiceBasedOptimizationOperatorMixin,
)

__all__ = [
    "DevelopedLifeChoiceBasedOptimization",
    "ImprovedLifeChoiceBasedOptimization",
    "LifeChoiceBasedOptimization",
    "LifeChoiceBasedOptimizationOperatorMixin",
]


@cm.template
class LifeChoiceBasedOptimization(LifeChoiceBasedOptimizationOperatorMixin):
    """Life choice-based optimization.

    Khatri, A., Gaba, A., Rana, K. P. S., & Kumar, V. (2020). A novel
    life choice-based optimizer. *Soft Computing*, 24(12), 9121-9141.

    Agents learn from the best and the previous agent, from elite means,
    or from mirrored positions.

    Attributes:
        r1: learning coefficient."""

    r1: cm.Argument[float, (1.0, 3.0), 2.35]

    def initialize(self, ctx: Context) -> None:
        """Seed the agents uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one life-choice generation.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        prob = rng.random(n)
        low, high = self.bounds(bounds)
        new_x = self.lco_step(
            x, order, rng, e, ctx.epochs, float(self.r1), prob, low, high, bounds.ndim
        )
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

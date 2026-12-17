"""Sparrow search algorithm (SSA) family.

Implements the sparrow search algorithm of Xue & Shen (2020). A sparrow
flock splits into producers that lead foraging and scroungers that follow;
an alarm draw above the safety threshold ``ST`` makes the flock scatter
away from the worst position. Scout sparrows (fraction ``SD``) receive a
Gaussian jitter, which is the exploration component. The balance is
producer attraction to the best versus alarm-driven scattering.

Operator inventory:

* `forage`
  — producer/scrounger
  update, with an alarm-scatter branch (``@cm.vectorize``).
*``uniform``/``bounds``/``clip``/``greedy``— inherited seeding,
  bound expansion, bound repair and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Xue, J., & Shen, B. (2020). A novel swarm intelligence
optimization approach: sparrow search algorithm. *Systems Science & Control
Engineering*, 8(1), 22-34."""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.swarm.ssa.basessa import (
    DevelopedSparrowSearchAlgorithm,
)
from menzoo.algorithms.swarm.ssa.operators import (
    SparrowSearchAlgorithmOperatorMixin,
)

__all__ = [
    "DevelopedSparrowSearchAlgorithm",
    "SparrowSearchAlgorithm",
    "SparrowSearchAlgorithmOperatorMixin",
]


@cm.template
class SparrowSearchAlgorithm(SparrowSearchAlgorithmOperatorMixin):
    """Sparrow search algorithm.

    Xue, J., & Shen, B. (2020). A novel swarm intelligence optimization
    approach: sparrow search algorithm. *Systems Science & Control
    Engineering*, 8(1), 22-34.

    The reference variant: producers/scroungers update through
    `forage`, and ``SD`` of the flock receive a Gaussian scout
    jitter scaled by the box span.

    Attributes:
        ST: safety threshold for alarm scattering.
        PD: producer discovery fraction (retained for parity).
        SD: scout fraction receiving the jitter."""

    ST: cm.Argument[float, (0.0, 1.0), 0.8]
    PD: cm.Argument[float, (0.0, 1.0), 0.2]
    SD: cm.Argument[float, (0.0, 1.0), 0.1]

    def initialize(self, ctx: Context) -> None:
        """Seed the flock uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one sparrow generation.

                Draws one alarm value, updates producers/scroungers through
        `forage`, then scatters ``SD`` of the flock with Gaussian
                jitter before clipping and selecting with ``greedy``.

                Args:
                    e: current epoch index.
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best, worst = x[order[0]], x[order[-1]]
        alarm = float(rng.random())
        low, high = self.bounds(bounds)
        new_x = self.forage(
            x, best, worst, rng.random((n, ndim)), alarm, float(self.ST)
        )
        n_scout = max(1, int(n * float(self.SD)))
        scouts = rng.choice(n, size=n_scout, replace=False)
        new_x[scouts] = x[scouts] + rng.standard_normal(
            (n_scout, ndim)
        ) * self.SCOUT_SCALE * (high - low)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

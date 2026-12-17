"""Hill climbing (HC) family.

Implements the single-solution hill climber of Mitchell et al. (1993)
and a swarm-based variant. The classic climber samples
``neighbour_size`` neighbours of the best agent with an exponentially
decaying uniform step; the swarm variant lets every agent climb from its
own position with a rank-scaled Gaussian step (lower-ranked agents step
further), keeping each agent's best neighbour.

Operator inventory (all vectorized):

* `offset`
  — add per-gene offsets to a
  block of positions (``@cm.vectorize``).
* `evaluate`
  — chunked fitness scoring
  through the snapshot buffer (``@staticmethod``).
* `select`
  — keep the best ``pop``
  candidates when more than a population was scored (``@staticmethod``).
*``clip``/``greedy``— inherited bound repair and elitist selection
  from [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.mathematics.hc.operators import (
    HillClimbingOperatorMixin,
)
from menzoo.algorithms.mathematics.hc.swarmhc import SwarmHillClimbing

__all__ = [
    "HillClimbing",
    "HillClimbingOperatorMixin",
    "SwarmHillClimbing",
]


@cm.template
class HillClimbing(HillClimbingOperatorMixin):
    """Hill climbing.

    Mitchell, M., Holland, J., & Forrest, S. (1993). When will a genetic
    algorithm outperform hill climbing. *Advances in Neural Information
    Processing Systems*, 6.

    Neighbours of the best agent are sampled with an exponentially
    decaying uniform step; the winners replace the population.

    Attributes:
        neighbour_size: number of neighbours sampled per epoch."""

    neighbour_size: cm.Argument[int, (2, 1000), 50]

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one hill-climbing generation from the best agent.

        Args:
            e: current epoch index (drives the decaying step).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = x[order[0]]
        low, high = self.bounds(bounds)

        step = float(np.exp(-self.STEP_DECAY * e / ctx.epochs))
        m = int(self.neighbour_size)
        centre = np.broadcast_to(gbest, (m, bounds.ndim)).copy()
        span = rng.uniform(low, high, (m, bounds.ndim)) * step
        cand = self.offset(centre, span)
        self.select(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

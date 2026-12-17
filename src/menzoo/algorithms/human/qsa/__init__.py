"""Queuing search algorithm (QSA).

Implements the queuing search algorithm of Zhang et al. (2018) and four
variants. The population is split into three queues by the fitness of
the three best agents; each epoch runs three service "businesses":
business-1 assimilates agents toward their queue leader with
exponential service perturbations, business-2 performs exponential
crossover with queue leaders (or restarts uniformly), and business-3
mixes peer crossover toward the global best. The opposition-based,
Levy-flight and improved variants add an opposition stage, replace the
business-2 step with Levy jumps, or combine both. Queue leadership is
the exploitation engine; exponential crossover, Levy jumps, restarts
and opposition drive exploration.

Operator inventory:

* `business_one`
  — the
  business-1 queue update (``@cm.vectorize``, pure elementwise math).
* `queue_lengths`
  — split the
  population into three queues (``@staticmethod``).
* `business1`
  /
``business2``/``business3_orig``/``business3_dev``— the service
  businesses and crossover variants (``@staticmethod``, need
``ctx.rng``).
* `run_epoch`
  — the
  business-1 → business-2 → business-3 pipeline (``@staticmethod``).
*``greedy``/``clip``/``bounds``/``oppose``/``levy``/
``uniform``— inherited operators from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
---------
Zhang, J., Xiao, M., Gao, L., & Pan, Q. (2018). Queuing search
algorithm: a novel metaheuristic algorithm for solving engineering
optimization problems. *Applied Mathematical Modelling*, 63, 464-490."""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.human.qsa.baseqsa import (
    DevelopedQueuingSearchAlgorithm,
)
from menzoo.algorithms.human.qsa.improvedqsa import (
    ImprovedQueuingSearchAlgorithm,
)
from menzoo.algorithms.human.qsa.levyqsa import (
    LevyFlightQueuingSearchAlgorithm,
)
from menzoo.algorithms.human.qsa.operators import (
    QueuingSearchAlgorithmOperatorMixin,
)
from menzoo.algorithms.human.qsa.oppoqsa import (
    OppositionBasedQueuingSearchAlgorithm,
)

__all__ = [
    "DevelopedQueuingSearchAlgorithm",
    "ImprovedQueuingSearchAlgorithm",
    "LevyFlightQueuingSearchAlgorithm",
    "OppositionBasedQueuingSearchAlgorithm",
    "QueuingSearchAlgorithm",
    "QueuingSearchAlgorithmOperatorMixin",
]


@cm.template
class QueuingSearchAlgorithm(QueuingSearchAlgorithmOperatorMixin):
    """Queuing search algorithm.

    Zhang, J., Xiao, M., Gao, L., & Pan, Q. (2018). Queuing search
    algorithm: a novel metaheuristic algorithm for solving engineering
    optimization problems. *Applied Mathematical Modelling*, 63,
    464-490.

    Three service businesses with per-dimension peer crossover."""

    def initialize(self, ctx: Context) -> None:
        """Seed the agents uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one queuing-search epoch (original business-3).

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        low, high = self.bounds(ctx.bounds)
        self.run_epoch(
            pop,
            ctx.rng,
            e,
            ctx.epochs,
            ctx.bounds.ndim,
            low,
            high,
            ctx.sense,
            ctx.buff,
            True,
            False,
            False,
        )

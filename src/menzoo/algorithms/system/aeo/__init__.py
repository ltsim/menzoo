"""Artificial ecosystem-based optimization (AEO) family.

Implements the artificial ecosystem-based optimization of Zhao et al.
(2020) and its improved, enhanced, modified and augmented variants. The
metaphor is a three-level ecosystem: every epoch the producer refreshes
the worst individual (production), the consumers eat either the
producer (herbivore), another consumer (carnivore) or both (omnivore)
(consumption), and the whole population decomposes around the best
solution (decomposition). The balance is the consumption factor
$C = 0.5 v1 / |v2|$, which lets consumers wander far early (exploration)
and tighten onto the best as the run advances (exploitation).

Operator inventory (all vectorized):

* `consume`
  — the
  herbivore/carnivore/omnivore move of Eqs. 4-6 (``@cm.reduce``).
* `decompose`
  —
  the decomposition move of Eqs. 10-12 (``@cm.vectorize``).
* `production`
  /
``consumption_inputs``/``decompose_inputs``— the RNG-driven input
  samplers (``@staticmethod``: they need ``ctx.rng``).
*``greedy``/``clip``/``bounds``/``uniform``/``levy``— inherited
  elitist selection, bound repair, bound expansion, seeding and Levy
  flights from [`OperatorMixin`][menzoo.operators.OperatorMixin].

References:
Zhao, W., Wang, L., & Zhang, Z. (2020). Artificial ecosystem-based
optimization: a novel nature-inspired meta-heuristic algorithm. *Neural
Computing and Applications*, 32(13), 9383-9425."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.system.aeo.augmentedaeo import (
    AugmentedArtificialEcosystemBasedOptimization,
)
from menzoo.algorithms.system.aeo.enhancedaeo import (
    EnhancedArtificialEcosystemBasedOptimization,
)
from menzoo.algorithms.system.aeo.improvedaeo import (
    ImprovedArtificialEcosystemBasedOptimization,
)
from menzoo.algorithms.system.aeo.modifiedaeo import (
    ModifiedArtificialEcosystemBasedOptimization,
)
from menzoo.algorithms.system.aeo.operators import (
    ArtificialEcosystemBasedOptimizationOperatorMixin,
)

__all__ = [
    "ArtificialEcosystemBasedOptimization",
    "ArtificialEcosystemBasedOptimizationOperatorMixin",
    "AugmentedArtificialEcosystemBasedOptimization",
    "EnhancedArtificialEcosystemBasedOptimization",
    "ImprovedArtificialEcosystemBasedOptimization",
    "ModifiedArtificialEcosystemBasedOptimization",
]


@cm.template
class ArtificialEcosystemBasedOptimization(
    ArtificialEcosystemBasedOptimizationOperatorMixin
):
    """Artificial ecosystem-based optimization (AEO).

    Zhao, W., Wang, L., & Zhang, Z. (2020). Artificial ecosystem-based
    optimization: a novel nature-inspired meta-heuristic algorithm.
    *Neural Computing and Applications*, 32(13), 9383-9425.

    The reference variant: production refreshes the worst individual,
    consumption moves every other individual toward the best or a mate,
    and decomposition drifts the population around the best."""

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one AEO epoch: produce, consume, decompose.

        Pipeline: refresh the worst individual (production), build one
        mate per consumer from the better-ranked predecessors, take the
        consumption step, take the decomposition step, then greedily
        accept the production/consumption stage followed by the
        decomposition stage.

        Args:
            e: current epoch index (drives the production rate ``a``).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        t = e / ctx.epochs
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        best, worst = x[order[0]], x[int(cm.worst_index(f, ctx.sense))]

        low, high = self.bounds(bounds)
        prod = self.production(rng, worst, low, high, t)

        mates = np.empty_like(x)
        for i in range(n):
            j = 1 if i == 0 else int(rng.integers(0, i))
            mates[i] = x[order[j]] if i > 0 else x[order[1]]
        c_vec, r2_vec, kinds = self.consumption_inputs(rng, n)
        cons = self.consume(
            x,
            best,
            mates,
            np.broadcast_to(c_vec[:, None], (n, bounds.ndim)),
            np.broadcast_to(r2_vec[:, None], (n, bounds.ndim)),
            np.broadcast_to(kinds[:, None].astype(float), (n, bounds.ndim)),
        )

        d_vec, e_vec, h_vec = self.decompose_inputs(rng, n)
        dec = self.decompose(
            x,
            np.broadcast_to(best, (n, bounds.ndim)),
            np.broadcast_to(d_vec[:, None], (n, bounds.ndim)),
            np.broadcast_to(e_vec[:, None], (n, bounds.ndim)),
            np.broadcast_to(h_vec[:, None], (n, bounds.ndim)),
        )

        worst_idx = int(cm.worst_index(f, ctx.sense))
        stage = cons.copy()
        stage[worst_idx] = prod
        self.greedy(ctx.buff, pop, self.clip(stage, low, high), ctx.sense)
        self.greedy(ctx.buff, pop, self.clip(dec, low, high), ctx.sense)

"""Bacterial foraging optimization (BFO) family.

Models the chemotaxis of *E. coli*: a bacterium tumbles in a random
direction, then swims along it while nutrients keep improving, accumulating a
"health" score; poor foragers are eliminated and successful ones reproduce
(or split). The metaphor is bacterial chemotaxis and evolution; the balance
is the tumble/swim alternation (exploitation along a good direction) against
the elimination-dispersal jumps (exploration).

Operator inventory (all vectorized):

* `bfo_tumble`
  -- the
  tumble/swim step along a normalised direction (``@cm.precompile``,
  parallel: it needs a within-row norm but rows stay independent).
* `abfo_swim`
  -- the guided
  chemotaxis step of the adaptive variant (``@cm.vectorize``).
*``greedy``/``clip``/``score``/``beats``/``uniform``/``bounds``--
  inherited elitist selection, bound repair, snapshot scoring, comparison,
  seeding and bound expansion from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

References:
Passino, K. M. (2002). Biomimicry of bacterial foraging for distributed
optimization and control. *IEEE Control Systems Magazine*, 22(3), 52-67.
Nguyen, T., Nguyen, B. M., & Nguyen, G. (2019). Building resource
auto-scaler with functional-link neural network and adaptive bacterial
foraging optimization. In *TAMC 2019* (pp. 501-517). Springer."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.bfo.abfo import (
    AdaptiveBacterialForagingOptimization,
)
from menzoo.algorithms.swarm.bfo.operators import (
    BacterialForagingOptimizationOperatorMixin,
)

__all__ = [
    "AdaptiveBacterialForagingOptimization",
    "BacterialForagingOptimization",
    "BacterialForagingOptimizationOperatorMixin",
]


@cm.template
class BacterialForagingOptimization(BacterialForagingOptimizationOperatorMixin):
    """Bacterial foraging optimization (BFO).

    Passino, K. M. (2002). Biomimicry of bacterial foraging for distributed
    optimization and control. *IEEE Control Systems Magazine*, 22(3), 52-67.
    Chemotaxis (tumble plus swim) with a health-based
    reproduction/elimination dispersal.

    Attributes:
        step_size: chemotactic run length ``C``.
        n_swim: number of swim steps per chemotactic tumble.
        health: running fitness total accumulated across chemotaxis and swims."""

    step_size: cm.Argument[float, (1e-4, 2.0), 0.1]
    n_swim: cm.Argument[int, (1, 20), 4]

    health: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the bacteria and reset the health counters.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.health = np.zeros(pop.size, dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one BFO epoch: tumble, swim, accumulate health.

        Pipeline: tumble every bacterium along a random direction, then take
        up to ``n_swim`` successive swims along that same direction while the
        fitness keeps improving, and add the current fitness to each
        bacterium's health score.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        low, high = self.bounds(bounds)
        direction = rng.uniform(-1.0, 1.0, (n, ndim))
        step = np.full(n, float(self.step_size))
        cand = self.bfo_tumble(x, direction, step)
        before = cm.cast(pop.F[:n], float).copy()
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)
        after = cm.cast(pop.F[:n], float)
        idx = cm.cast(cm.is_best((after, before), ctx.sense), int)
        improved = np.zeros(n, dtype=bool)
        improved[idx] = True
        cur = x.copy()
        for _ in range(max(int(self.n_swim) - 1, 0)):
            swim = self.bfo_tumble(cur, direction, step)
            b0 = cm.cast(pop.F[:n], float).copy()
            self.greedy(ctx.buff, pop, self.clip(swim, low, high), ctx.sense)
            b1 = cm.cast(pop.F[:n], float)
            idx1 = cm.cast(cm.is_best((b1, b0), ctx.sense), int)
            moved = np.zeros(n, dtype=bool)
            moved[idx1] = True
            cur = cm.cast(pop.X[:n], float)
            if not np.any(moved & improved):
                break
            improved = moved
        health = cm.cast(self.health, float)
        if health.shape != (n,):
            health = np.zeros(n, dtype=float)
        self.health = np.asarray(health + cm.cast(pop.F[:n], float))

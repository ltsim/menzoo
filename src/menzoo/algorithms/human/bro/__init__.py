"""Battle Royale Optimization (BRO) family.

Rahkar Farshi (2021) models a free-for-all melee: agents pair with their
nearest rival and the winner damages the loser. In the developed variant a
winner shoves toward the global best while a damaged loser evades around
``max(x, gbest)``; once a loser's accumulated ``damage`` crosses
``threshold`` it respawns inside a shrinking box. The original variant lets
the damaged agent evade directly and tracks a damage counter. Exploration
comes from respawns and random evasions, exploitation from the shove toward
``gbest`` and the shrinking box updated every ``delta`` epochs.

Operator inventory (all vectorized):

* `shove`
  — winner shove toward
``gbest`` (``@cm.precompile``, parallel).
* `evade`
  — loser evasion around
``max(x, gbest)`` (``@cm.precompile``, parallel).
* `nearest`
  — nearest-rival
  lookup (``@staticmethod``, deterministic).
*``uniform``/``bounds``/``clip``/``greedy``— inherited helpers from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Rahkar Farshi, T. (2021). Battle royale optimization algorithm.
*Neural Computing and Applications*, 33(4), 1139-1157."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.human.bro.basebro import (
    DevelopedBattleRoyaleOptimization,
)
from menzoo.algorithms.human.bro.operators import (
    BattleRoyaleOptimizationOperatorMixin,
)

__all__ = [
    "BattleRoyaleOptimization",
    "BattleRoyaleOptimizationOperatorMixin",
    "DevelopedBattleRoyaleOptimization",
]


@cm.template
class BattleRoyaleOptimization(BattleRoyaleOptimizationOperatorMixin):
    """Battle royale optimization, original variant.

    Rahkar Farshi, T. (2021). Battle royale optimization algorithm. *Neural
    Computing and Applications*, 33(4), 1139-1157.

    The loser (the damaged agent) evades around ``max(x, gbest)`` or
    respawns when its damage counter is saturated; the winner holds
    position. Differs from
    `DevelopedBattleRoyaleOptimization` in
    that the damaged agent updates itself instead of shoving.

    Attributes:
        threshold: damage needed before a loser respawns.
        damage: Accumulated damage of each agent before it respawns.
        lblow: Lower corner of the shrinking respawn box.
        ubhigh: Upper corner of the shrinking respawn box.
        delta: Epoch that triggers the next respawn-box shrink."""

    threshold: cm.Argument[float, (1.0, 10.0), 3.0]

    damage: cm.Variable[np.ndarray]
    lblow: cm.Variable[np.ndarray]
    ubhigh: cm.Variable[np.ndarray]
    delta: cm.Variable[float]

    def initialize(self, ctx: Context) -> None:
        """Seed the agents uniformly and reset damage/box state.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.damage = np.zeros(pop.size, dtype=float)
        self.lblow = np.array(ctx.bounds.lows)
        self.ubhigh = np.array(ctx.bounds.ups)
        self.delta = float(np.ceil(np.log10(ctx.epochs)))

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one original battle-royale generation.

        Pipeline: pair every agent with its nearest rival, let the winner
        damage the loser, then keep the winners and shrink the respawn box
        when ``delta`` epochs have passed.

        Args:
            e: current epoch index (drives the box schedule).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = cm.cast(x[order[0]], dtype=float)
        dmg = cm.cast(self.damage, float)
        new_x = x.copy()
        lb_u = cm.cast(self.lblow, float)
        ub_u = cm.cast(self.ubhigh, float)
        for idx in range(n):
            jdx = self.nearest(x, idx)
            dam, vic = (
                (jdx, idx)
                if int(cm.best_index([f[idx], f[jdx]], ctx.sense)) == 0
                else (idx, jdx)
            )
            if dmg[dam] < float(self.threshold):
                u = rng.random(ndim)
                mx = np.maximum(x[dam], gbest)
                mn = np.minimum(x[dam], gbest)
                new_x[dam] = u * (mx - mn) + mx
                dmg[dam] = dmg[dam] + 1.0
                dmg[vic] = 0.0
            else:
                new_x[dam] = rng.uniform(lb_u, ub_u)
                dmg[dam] = 0.0
        self.damage = dmg
        low, high = self.bounds(bounds)
        new_x = self.clip(new_x, low, high)
        self.greedy(ctx.buff, pop, new_x, ctx.sense)
        if e + 1 >= int(self.delta):
            xs = cm.cast(pop.X[:n], float)
            std = np.std(xs, axis=0)
            lb = np.clip(gbest - std, lb_u, ub_u)
            ub = np.clip(gbest + std, lb_u, ub_u)
            self.lblow = cm.cast(np.minimum(lb, ub))
            self.ubhigh = cm.cast(np.maximum(lb, ub))
            self.delta = float(int(self.delta) + round(int(self.delta) / 2))

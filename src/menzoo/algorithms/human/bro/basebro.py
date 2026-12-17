"""DevelopedBattleRoyaleOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.human.bro.operators import (
    BattleRoyaleOptimizationOperatorMixin,
)

__all__ = ["DevelopedBattleRoyaleOptimization"]


@cm.template
class DevelopedBattleRoyaleOptimization(BattleRoyaleOptimizationOperatorMixin):
    """Battle royale optimization, developed variant (mealpy DevBRO).

    Rahkar Farshi, T. (2021). Battle royale optimization algorithm. *Neural
    Computing and Applications*, 33(4), 1139-1157.

    Winners shove toward the global best through
    `shove`
      ; losers evade
    through `evade`
      or respawn
    inside a shrinking box when their damage saturates.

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
        """Run one developed battle-royale generation.

        Pipeline: precompute all shoves and evasions, pair every agent with
        its nearest rival, apply the winner/damage rule, then keep the
        winners and shrink the respawn box after ``delta`` epochs.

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
        gb_mat = np.tile(gbest, (n, 1))
        # Drawn for RNG-stream parity with the pre-refactor kernel, then
        # discarded: the shove rule does not consume the uniform block.
        rng.random((n, ndim))
        win = self.shove(x, gbest, rng.standard_normal(n))
        eva = self.evade(x, gb_mat, rng.random(n))
        low, high = self.bounds(bounds)
        lb_u = cm.cast(self.lblow, float)
        ub_u = cm.cast(self.ubhigh, float)
        for idx in range(n):
            jdx = self.nearest(x, idx)
            if int(cm.best_index([f[idx], f[jdx]], ctx.sense)) == 0:
                new_x[idx] = win[idx]
                dmg[idx] = dmg[idx] - 1.0
                if dmg[jdx] < float(self.threshold):
                    new_x[jdx] = eva[jdx]
                    dmg[jdx] = dmg[jdx] + 1.0
                else:
                    new_x[jdx] = rng.uniform(lb_u, ub_u)
                    dmg[jdx] = 0.0
            else:
                new_x[idx] = x[jdx]
                new_x[jdx] = x[jdx] + rng.random() * (gbest - x[jdx])
                dmg[jdx] = 0.0
        self.damage = dmg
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

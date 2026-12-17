"""Ali Baba and the Forty Thieves (AFT) optimizer family.

Braik et al. (2022) model a band of thieves robbing a cave: every thief
moves toward the best plan (``gbest``) using its personal best and a random
peer, occasionally breaks away to explore, or mirrors the bandit move.
Exploration and exploitation are balanced by two schedules that depend on
the run fraction $(e + 1) / epochs$: the step ``td`` decays from ``2`` to
``0`` so moves shrink over time, while ``pp`` slowly grows so a follow-best
step becomes more likely than a pure exploration jump.

Operator inventory (all vectorized):

* `thief_step`
  — follow-best,
  explore, or mirrored move (``@cm.precompile``, parallel).
* `choose_branches`
  — the
  per-thief branch lottery (``@staticmethod``, needs ``ctx.rng``).
*``uniform``/``score``/``bounds``/``clip``/``greedy``— inherited
  helpers from [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Braik, M., Ryalat, M. H., & Al-Zoubi, H. (2022). A novel
meta-heuristic algorithm for solving numerical optimization problems: Ali
Baba and the forty thieves. *Neural Computing and Applications*, 34(1),
409-455."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.human.aft.operators import (
    AliBabaAndTheFortyThievesOperatorMixin,
)

__all__ = [
    "AliBabaAndTheFortyThieves",
    "AliBabaAndTheFortyThievesOperatorMixin",
]


@cm.template
class AliBabaAndTheFortyThieves(AliBabaAndTheFortyThievesOperatorMixin):
    """Ali Baba and the Forty Thieves optimizer.

    Braik, M., Ryalat, M. H., & Al-Zoubi, H. (2022). A novel meta-heuristic
    algorithm for solving numerical optimization problems: Ali Baba and the
    forty thieves. *Neural Computing and Applications*, 34(1), 409-455.

    The reference variant: forty thieves each keep a personal best plan
    (Marjaneh's greedy memory) and blend follow-best and random moves
    through`thief_step`.

    Attributes:
        pbest: Best plan seen by each thief (Marjaneh's greedy memory)."""

    pbest: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the thieves uniformly and remember their starting plans.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.pbest = cm.cast(pop.X[: pop.size], float).copy()

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one Ali Baba generation.

        Pipeline: read the pack, compute the ``pp``/``td`` schedules, draw
        branches and directions, hunt with`thief_step`, then keep
        the winners and update each thief's personal-best plan.

        Args:
            e: current epoch index (drives the schedules).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = cm.cast(x[order[0]], dtype=float)
        pb = cm.cast(self.pbest, float)
        pp = self.FOLLOW_BEST_RATE * float(
            np.log(
                self.FOLLOW_BEST_SCALE
                * ((e + 1) / ctx.epochs) ** self.FOLLOW_BEST_EXPONENT
            )
        )
        td = float(
            self.STEP_AMPLITUDE
            * np.exp(-self.STEP_DECAY * ((e + 1) / ctx.epochs) ** self.STEP_POWER)
        )
        followers = rng.integers(0, n, n)
        branch = self.choose_branches(rng, n, pp)
        dirs = np.sign(rng.random(n) - 0.5)
        dirs[dirs == 0.0] = 1.0
        rmat = rng.random((n, bounds.ndim))
        low, high = self.bounds(bounds)
        explore = low + td * (high - low) * rng.random((n, bounds.ndim))
        new_x = self.thief_step(
            x, pb, pb[followers], gbest, rmat, dirs, td, branch, explore
        )

        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
        # Marjaneh's plans: track the best position seen per thief (greedy).
        cur_x = cm.cast(pop.X[:n], float)
        pf = self.score(ctx.buff, pb)
        cf = cm.cast(pop.F[:n], float)
        keep = np.zeros(n, dtype=bool)
        keep[cm.is_best((cf, pf), ctx.sense)] = True
        out = pb.copy()
        out[keep] = cur_x[keep]
        self.pbest = out

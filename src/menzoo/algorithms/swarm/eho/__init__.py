"""Elephant Herding Optimization (EHO) family.

Implements the elephant herding optimization of Wang et al. (2015). The
elephant metaphor: the herd splits into ``n_clans`` clans, each led by a
matriarch. Every elephant follows its clan matriarch scaled by ``alpha``,
matriarchs drift toward the clan centre scaled by ``beta``, and a
separating operator reinitializes the worst elephant of each clan — the
balance between clan exploitation and population-level exploration.

Operator inventory (all vectorized):

* `eho_update`
  — the clan
  update (matriarchs to the centre, others to the matriarch)
  (``@cm.precompile``, parallel).
*``greedy``/``clip``/``bounds``/``uniform``— inherited elitist
  selection, bound repair, box expansion and seeding from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Wang, G.-G., Deb, S., & Coelho, L. D. S. (2015). Elephant
herding optimization. In *3rd IEEE International Symposium on
Computational and Business Intelligence (ISCBI)*."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.eho.operators import (
    ElephantHerdingOptimizationOperatorMixin,
)

__all__ = [
    "ElephantHerdingOptimization",
    "ElephantHerdingOptimizationOperatorMixin",
]


@cm.template
class ElephantHerdingOptimization(ElephantHerdingOptimizationOperatorMixin):
    """Elephant Herding Optimization.

    Wang, G.-G., Deb, S., & Coelho, L. D. S. (2015). Elephant herding
    optimization. In *3rd IEEE International Symposium on Computational
    and Business Intelligence (ISCBI)* (pp. 1-5). IEEE.

    The reference variant: the population is split into ``n_clans`` clans;
    every elephant follows its clan matriarch (``alpha``) while matriarchs
    drift toward the clan centre (``beta``), and the worst elephant per
    clan is reinitialized.

    Attributes:
        alpha: follower scaling toward the matriarch.
        beta: matriarch drift scaling toward the clan centre.
        n_clans: number of clans."""

    alpha: cm.Argument[float, (0.0, 3.0), 0.5]
    beta: cm.Argument[float, (0.0, 1.0), 0.5]
    n_clans: cm.Argument[int, (2, 20), 5]

    def initialize(self, ctx: Context) -> None:
        """Seed the herd uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one elephant generation: clan update then separating operator.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        n_clans = max(min(int(self.n_clans), n), 1)
        per = n // n_clans
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        low, high = self.bounds(bounds)

        mat = np.empty_like(x)
        cen = np.empty_like(x)
        is_mat = np.zeros(n, dtype=float)
        clan_of = np.zeros(n, dtype=int)
        for c in range(n_clans):
            idx = np.arange(c * per, (c + 1) * per if c < n_clans - 1 else n)
            clan_of[idx] = c
            px, pf = x[idx], f[idx]
            best = int(cm.best_index(pf, ctx.sense))
            mat[idx] = px[best]
            cen[idx] = np.mean(px, axis=0)
            is_mat[idx[best]] = 1.0
        new_x = self.eho_update(
            x,
            mat,
            cen,
            np.full(n, float(self.alpha)),
            np.full(n, float(self.beta)),
            rng.random(n),
            is_mat,
        )
        new_x = self.clip(new_x, low, high)
        self.greedy(ctx.buff, pop, new_x, ctx.sense)

        # Separating operator: reinitialize the worst elephant per clan.
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        out = x.copy()
        for c in range(n_clans):
            idx = np.where(clan_of == c)[0]
            if idx.size == 0:
                continue
            worst = idx[int(cm.worst_index(f[idx], ctx.sense))]
            out[worst] = rng.uniform(low, high, ndim)
        self.greedy(ctx.buff, pop, self.clip(out, low, high), ctx.sense)

"""Coyote Optimization Algorithm (COA) family.

Implements the coyote optimization algorithm of Pierezan & Coelho (2018).
The pack metaphor: coyotes live in packs, each with an alpha leader and a
social tendency (pack mean). Every coyote is pulled toward its alpha and
toward the pack tendency while being pushed away from two random
companions, and the pack breeds one pup from two parents with scatter
noise. Occasionally two packs exchange one coyote, which is the
population-level balance between local pack exploitation and global
exploration.

Operator inventory (all vectorized):

* `coa_update`
  — the
  social-condition update toward alpha and the pack tendency
  (``@cm.precompile``, parallel).
*``greedy``/``clip``/``bounds``/``uniform``— inherited elitist
  selection, bound repair, box expansion and seeding from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Pierezan, J., & Coelho, L. D. S. (2018). Coyote optimization
algorithm. In *2018 IEEE Congress on Evolutionary Computation (CEC)*."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.coa.operators import (
    CoyoteOptimizationAlgorithmOperatorMixin,
)

__all__ = [
    "CoyoteOptimizationAlgorithm",
    "CoyoteOptimizationAlgorithmOperatorMixin",
]


@cm.template
class CoyoteOptimizationAlgorithm(CoyoteOptimizationAlgorithmOperatorMixin):
    """Coyote Optimization Algorithm.

    Pierezan, J., & Coelho, L. D. S. (2018). Coyote optimization
    algorithm: a new metaheuristic for global optimization problems. In
    *2018 IEEE Congress on Evolutionary Computation (CEC)* (pp. 1-8).
    IEEE.

    The reference variant: each pack updates its coyotes toward the pack
    alpha and the pack tendency with`coa_update`, breeds one pup
    from two random parents, and occasionally swaps coyotes between packs.

    Attributes:
        n_coyotes: coyotes per pack."""

    n_coyotes: cm.Argument[int, (2, 50), 5]

    def initialize(self, ctx: Context) -> None:
        """Seed the pack uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one coyote generation: social update, pup, inter-pack swap.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        n_coy = int(self.n_coyotes)
        n_packs = max(n // n_coy, 1)
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        low, high = self.bounds(bounds)

        new_x = x.copy()
        for p in range(n_packs):
            idx = np.arange(p * n_coy, min((p + 1) * n_coy, n))
            if idx.size == 0:
                continue
            px = x[idx]
            pf = f[idx]
            alpha_pos = px[int(cm.best_index(pf, ctx.sense))]
            tendency = np.mean(px, axis=0, keepdims=True)
            m = idx.size
            r1 = rng.random(m)
            r2 = rng.random(m)
            rc1 = np.array(
                [rng.choice([k for k in range(m) if k != i]) for i in range(m)]
            )
            rc2 = np.array(
                [rng.choice([k for k in range(m) if k != i]) for i in range(m)]
            )
            alpha_mat = np.repeat(alpha_pos[None, :], m, axis=0)
            tend_mat = np.repeat(tendency, m, axis=0)
            upd = self.coa_update(px, alpha_mat, tend_mat, px[rc1], px[rc2], r1, r2)
            new_x[idx] = self.clip(upd, low, high)
            # Pup from two random parents with scatter noise.
            dad, mom = rng.choice(m, 2, replace=False)
            ps = 1.0 / ndim
            pup = np.where(rng.random(ndim) < (1.0 - ps) / 2.0, px[dad], px[mom])
            pup = pup + rng.standard_normal(ndim) * self.SCATTER_NOISE * (high - low)
            pup = np.clip(pup, low, high)
            worst = idx[int(cm.worst_index(pf, ctx.sense))]
            new_x[worst] = pup
        self.greedy(ctx.buff, pop, new_x, ctx.sense)

        # Inter-pack exchange with probability 0.005 * n_coyotes^2.
        if n_packs > 1 and rng.random() < self.PACK_EXCHANGE_RATE * n_coy**2:
            p1, p2 = rng.choice(n_packs, 2, replace=False)
            i1 = rng.integers(p1 * n_coy, min((p1 + 1) * n_coy, n))
            i2 = rng.integers(p2 * n_coy, min((p2 + 1) * n_coy, n))
            xa = cm.cast(pop.X[i1], float).copy()
            xb = cm.cast(pop.X[i2], float).copy()
            arr = cm.cast(pop.X[:n], float).copy()
            arr[i1], arr[i2] = xb, xa
            self.greedy(ctx.buff, pop, self.clip(arr, low, high), ctx.sense)

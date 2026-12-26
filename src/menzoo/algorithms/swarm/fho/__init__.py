"""Fire Hawk Optimization (FHO) family.

Implements the fire hawk optimization of Azizi et al. (2022). The fire-hawk
metaphor: the best agents are fire hawks that hunt around the global best,
while the remaining preys gather inside hawk territories (nearest-hawk
assignment) and flee toward local and global safe places. The best ``n``
agents being hawks balances global attraction against territory-local
exploration.

Operator inventory (all vectorized):

* `fho_hawk`
  — the fire-hawk hunt
  step toward the global best and away from a peer
  (``@cm.precompile``, parallel).
* `fho_prey`
  — the prey update
  inside its territory plus escape toward safe places
  (``@cm.precompile``, parallel).
*``greedy``/``clip``/``bounds``/``uniform``— inherited elitist
  selection, bound repair, box expansion and seeding from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Azizi, M., et al. (2022). Fire hawk optimizer: a novel
bio-inspired algorithm. *Artificial Intelligence Review*, 56, 287-363."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.fho.operators import (
    FireHawkOptimizationOperatorMixin,
)

__all__ = [
    "FireHawkOptimization",
    "FireHawkOptimizationOperatorMixin",
]


@cm.template
class FireHawkOptimization(FireHawkOptimizationOperatorMixin):
    """Fire Hawk Optimization.

    Azizi, M., et al. (2022). Fire hawk optimizer: a novel bio-inspired
    algorithm. *Artificial Intelligence Review*, 56, 287-363.

    The reference variant: the best ``n`` agents are fire hawks hunting
    around the global best (`fho_hawk`); remaining preys gather in
    hawk territories and flee toward local and global safe places
    (`fho_prey`)."""

    def initialize(self, ctx: Context) -> None:
        """Seed the swarm uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one fire-hawk generation: hawk hunt then prey escape.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = x[order[0]]

        n_hawks = max(int(rng.integers(1, max(n // 5 + 1, 2))), 1)
        n_hawks = min(n_hawks, n - 1)
        fh = x[order[:n_hawks]]
        pr = x[order[n_hawks:]]
        m = pr.shape[0]

        # Territory: each prey belongs to its nearest hawk.
        dist = np.linalg.norm(fh[:, None, :] - pr[None, :, :], axis=2)
        territory = np.argmin(dist, axis=0)

        other_idx = np.array(
            [
                rng.choice([j for j in range(n_hawks) if j != i]) if n_hawks > 1 else i
                for i in range(n_hawks)
            ]
        )
        new_fh = self.fho_hawk(
            fh, gbest, fh[other_idx], rng.random(n_hawks), rng.random(n_hawks)
        )

        sp_global = np.mean(pr, axis=0)
        fh_of = fh[territory]
        sp_local = np.zeros_like(pr)
        for c in range(n_hawks):
            members = pr[territory == c]
            sp_local[territory == c] = (
                np.mean(members, axis=0) if len(members) else pr[territory == c]
            )
        new_pr = self.fho_prey(
            pr,
            fh_of,
            sp_local,
            sp_global,
            rng.random(m),
            rng.random(m),
            rng.random(m),
            rng.random(m),
        )
        low, high = self.bounds(bounds)
        # Reinsert in sorted order: hawks first, then preys.
        full = np.empty_like(x)
        full[order[:n_hawks]] = new_fh
        full[order[n_hawks:]] = new_pr
        self.greedy(ctx.buff, pop, self.clip(full, low, high), ctx.sense)

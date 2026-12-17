"""ImprovedBrainStormOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.human.bso.operators import (
    BrainStormOptimizationOperatorMixin,
)

__all__ = ["ImprovedBrainStormOptimization"]


@cm.template
class ImprovedBrainStormOptimization(BrainStormOptimizationOperatorMixin):
    """Improved brain storm optimization (mealpy ImprovedBSO).

    Shi, Y. (2011). Brain storm optimization algorithm. *Advances in Swarm
    Intelligence (ICSI 2011)*, 303-309.

    Cluster-best guided perturbations with Levy-flight inventions and a
    linearly shrinking step $eps = 1 - (e + 1) / epochs$. Differs from
    `BrainStormOptimization` in that the centres come from
    `refresh_centers`
      , ideas may
    be invented with a Levy flight, and ``p3`` always selects a centre.

    Attributes:
        m_clusters: number of idea clusters.
        p1: probability of resetting a random centre.
        p2: probability of a one-idea (versus two-idea) base.
        p3: probability of using a centre over a Levy invention.
        p4: probability of a two-centre blend over a two-idea blend.
        centers: Cluster centres rebuilt from each cluster's best.
        LEVY_SCALE: scale $0.001$ of the Levy-flight invention (paper)."""

    #: Scale 0.001 of the paper's Levy-flight invention.
    LEVY_SCALE: cm.Constant[float, 0.001]

    m_clusters: cm.Argument[int, (2, 20), 5]
    p1: cm.Argument[float, (0.0, 1.0), 0.25]
    p2: cm.Argument[float, (0.0, 1.0), 0.5]
    p3: cm.Argument[float, (0.0, 1.0), 0.75]
    p4: cm.Argument[float, (0.0, 1.0), 0.5]

    centers: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the idea pool uniformly and start from a single centre.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.centers = cm.cast(pop.X[: pop.size], float)[:1].copy()

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one improved brainstorm generation.

        Pipeline: rebuild cluster centres, optionally reset one, build each
        idea's base (centre or Levy invention), perturb all bases, keep the
        winners and refresh the centres from the updated pool.

        Args:
            e: current epoch index (drives the shrinking step).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        mc = int(self.m_clusters)
        m_sol = max(1, n // mc)
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        centers = self.refresh_centers(x, f, m_sol, mc, ctx.sense)
        eps = 1.0 - float(e + 1) / ctx.epochs
        if rng.random() < float(self.p1):
            centers[rng.integers(0, mc)] = bounds.sample(rng)
        base = np.empty_like(x)
        for idx in range(n):
            cid = min(idx // m_sol, mc - 1)
            if rng.random() < float(self.p2):
                if rng.random() < float(self.p3):
                    base[idx] = centers[cid]
                else:
                    base[idx] = (
                        x[idx] + self.levy(rng, (ndim,), beta=1.0) * self.LEVY_SCALE
                    )
            else:
                id1, id2 = rng.choice(mc, 2, replace=False)
                if rng.random() < float(self.p4):
                    base[idx] = self.BLEND_WEIGHT * (centers[id1] + centers[id2])
                else:
                    base[idx] = self.BLEND_WEIGHT * (
                        x[rng.integers(0, n)] + x[rng.integers(0, n)]
                    )
        gauss = rng.standard_normal((n, ndim))
        new_x = self.perturb(base, gauss, eps)
        low, high = self.bounds(bounds)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
        self.centers = self.refresh_centers(
            cm.cast(pop.X[:n], float),
            cm.cast(pop.F[:n], float),
            m_sol,
            mc,
            ctx.sense,
        )

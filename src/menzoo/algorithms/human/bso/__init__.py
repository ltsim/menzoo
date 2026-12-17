"""Brain Storm Optimization (BSO) family.

Shi (2011) models human brainstorming: ideas are clustered, and a new idea
is either a perturbed cluster centre, a perturbed old idea, a blend of two
centres, or a blend of two random ideas. Perturbation is Gaussian with a
step ``eps`` that shrinks over the run (exploitation), while the
``p1``-``p4`` probabilities inject random centre resets and Levy-flight
inventions (exploration). Cluster centres are recomputed from the
best member of each cluster after every generation.

Operator inventory (all vectorized):

* `perturb`
  — Gaussian brainstorm
  perturbation around a base idea (``@cm.vectorize``, pure elementwise).
* `refresh_centers` — cluster-best
  centre lookup (``@staticmethod``, deterministic).
*``uniform``/``levy``/``bounds``/``clip``/``greedy``— inherited
  helpers from [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Shi, Y. (2011). Brain storm optimization algorithm. *Advances in
Swarm Intelligence (ICSI 2011)*, 303-309."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.human.bso.improvedbso import (
    ImprovedBrainStormOptimization,
)
from menzoo.algorithms.human.bso.operators import (
    BrainStormOptimizationOperatorMixin,
)

__all__ = [
    "BrainStormOptimization",
    "BrainStormOptimizationOperatorMixin",
    "ImprovedBrainStormOptimization",
]


@cm.template
class BrainStormOptimization(BrainStormOptimizationOperatorMixin):
    """Brain storm optimization, original variant.

    Shi, Y. (2011). Brain storm optimization algorithm. *Advances in Swarm
    Intelligence (ICSI 2011)*, 303-309.

    Uses the paper's log-sigmoid step ``eps`` with cluster-centre and
    random-member ideas, and picks a centre within a cluster before
    deciding between a centre and a random idea. Differs from
    `ImprovedBrainStormOptimization`, which uses a shrinking linear
    step, cluster-best centres and Levy-flight inventions.

    Attributes:
        m_clusters: number of idea clusters.
        p1: probability of resetting a random centre.
        p2: probability of a one-idea (versus two-idea) base.
        p3: probability of picking a centre over a random idea.
        p4: probability of a two-centre blend over a two-idea blend.
        slope: log-sigmoid slope for the perturbation step.
        centers: Cluster centres rebuilt from each cluster's best.
        SIGMOID_CENTER: epoch midpoint $1/2$ of the log-sigmoid step
            (paper)."""

    #: Epoch midpoint 1/2 of the paper's log-sigmoid step.
    SIGMOID_CENTER: cm.Constant[float, 0.5]

    m_clusters: cm.Argument[int, (2, 20), 5]
    p1: cm.Argument[float, (0.0, 1.0), 0.2]
    p2: cm.Argument[float, (0.0, 1.0), 0.8]
    p3: cm.Argument[float, (0.0, 1.0), 0.4]
    p4: cm.Argument[float, (0.0, 1.0), 0.5]
    slope: cm.Argument[int, (10, 50), 20]

    centers: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the idea pool uniformly and start from a single centre.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.centers = cm.cast(pop.X[: pop.size], float)[:1].copy()

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one original brainstorm generation.

        Pipeline: rebuild cluster centres, optionally reset one, build each
        idea's base, perturb all bases, keep the winners and store the
        centres.

        Args:
            e: current epoch index (drives the log-sigmoid step).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        mc = int(self.m_clusters)
        m_sol = max(1, n // mc)
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        xx = self.SIGMOID_CENTER * ctx.epochs - (e + 1)
        eps = float(rng.random() * (1.0 / (1.0 + np.exp(-xx / float(self.slope)))))
        centers = np.empty((mc, ndim), dtype=float)
        for c in range(mc):
            members = list(range(n))[c::mc]
            bi = members[int(cm.best_index(f[cm.cast(members)], ctx.sense))]
            centers[c] = x[bi]
        if rng.random() < float(self.p1):
            centers[rng.integers(0, mc)] = bounds.sample(rng)
        base = np.empty_like(x)
        for idx in range(n):
            cid = min(idx // m_sol, mc - 1)
            if rng.random() < float(self.p2):
                if rng.random() < float(self.p3):
                    cid = int(rng.integers(0, mc))
                if rng.random() < float(self.p3):
                    base[idx] = centers[cid]
                else:
                    base[idx] = x[int(rng.integers(0, n))]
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
        self.centers = centers

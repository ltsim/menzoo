"""Forensic-Based Investigation Optimization (FBIO) family.

Chou & Nguyen (2020) model a criminal investigation. An investigation team
probes single-dimension leads between peer suspects, then either follows
the best lead with a probability proportional to fitness or restarts
randomly. A pursuit team blends each suspect with the best lead and chases
or flees a peer suspect depending on who is fitter. Exploration comes from
random restarts and single-dimension probes, exploitation from the
fitness-weighted follow and the directed chase.

Operator inventory (all vectorized):

* `suspect`
  —
  pursuit-team blend of suspect and best lead (``@cm.vectorize``, pure
  elementwise, Equation 6).
* `chase`
  —
  directed chase toward/away from a peer suspect (``@cm.precompile``,
  parallel, per-row branch, Equations 7-8).
*``uniform``/``bounds``/``clip``/``greedy``— inherited helpers from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Chou, J. S., & Nguyen, N. M. (2020). FBI inspired
meta-optimization. *Applied Soft Computing*, 93, 106339."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.human.fbio.basefbio import (
    DevelopedForensicBasedInvestigationOptimization,
)
from menzoo.algorithms.human.fbio.operators import (
    ForensicBasedInvestigationOptimizationOperatorMixin,
)

__all__ = [
    "DevelopedForensicBasedInvestigationOptimization",
    "ForensicBasedInvestigationOptimization",
    "ForensicBasedInvestigationOptimizationOperatorMixin",
]


@cm.template
class ForensicBasedInvestigationOptimization(
    ForensicBasedInvestigationOptimizationOperatorMixin
):
    """Forensic-based investigation optimization, original variant.

    Chou, J. S., & Nguyen, N. M. (2020). FBI inspired meta-optimization.
    *Applied Soft Computing*, 93, 106339.

    Same four phases as
    `DevelopedForensicBasedInvestigationOptimization` but with the
    paper's uniform A1 perturbation and per-dimension A2 crossover."""

    def initialize(self, ctx: Context) -> None:
        """Seed the suspects uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one original FBIO generation through its four phases.

        Pipeline: A1 uniform single-dimension probe, per-dimension A2
        crossover or restart, B1 pursuit blend, B2 directed chase; each
        phase selects its winners greedily.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        low, high = self.bounds(bounds)
        x = cm.cast(pop.X[:n], float)
        a1 = x.copy()
        for i in range(n):
            nb_idx = rng.choice([k for k in range(n) if k != i], 2, replace=False)
            nc = int(rng.integers(0, ndim))
            a1[i, nc] = x[i, nc] + (
                float(rng.random()) - self.PERTURBATION_CENTER
            ) * self.PERTURBATION_SPAN * (
                x[i, nc] - (x[int(nb_idx[0]), nc] + x[int(nb_idx[1]), nc]) / 2.0
            )
        self.greedy(ctx.buff, pop, self.clip(a1, low, high), ctx.sense)
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        value = self.cost(f, ctx.sense)
        mx, mn = float(np.max(value)), float(np.min(value))
        prob = (mx - value) / (mx - mn + 1e-12)
        order = cm.cast(pop.sort[:n])
        gbest = cm.cast(x[order[0]], dtype=float)
        a2 = np.empty_like(x)
        for i in range(n):
            if float(rng.random()) > float(prob[i]):
                r1, r2, r3 = rng.choice(
                    [k for k in range(n) if k != i], 3, replace=False
                )
                rnd = int(np.floor(float(rng.random()) * ndim))
                row = x[i].copy()
                for j in range(ndim):
                    if float(rng.random()) < float(rng.random()) or rnd == j:
                        row[j] = (
                            gbest[j]
                            + x[r1][j]
                            + float(rng.random()) * (x[r2][j] - x[r3][j])
                        )
                a2[i] = row
            else:
                a2[i] = rng.uniform(low, high)
        self.greedy(ctx.buff, pop, self.clip(a2, low, high), ctx.sense)
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = cm.cast(x[order[0]], dtype=float)
        b1 = self.suspect(x, gbest, rng.random((n, ndim)), rng.random((n, ndim)))

        self.greedy(ctx.buff, pop, self.clip(b1, low, high), ctx.sense)
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = cm.cast(x[order[0]], dtype=float)
        other = np.empty_like(x)
        better = np.empty(n, dtype=np.int64)
        for i in range(n):
            rr = int(rng.choice([k for k in range(n) if k != i]))
            other[i] = x[rr]
            better[i] = 1 if int(cm.best_index([f[i], f[rr]], ctx.sense)) == 0 else 0
        b2 = self.chase(x, other, gbest, rng.random((n, ndim)), rng.random(n), better)

        self.greedy(ctx.buff, pop, self.clip(b2, low, high), ctx.sense)

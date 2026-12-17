"""Memetic algorithm (MA) family.

A memetic algorithm is a genetic algorithm fused with a local-search phase:
after tournament-selected parents breed through arithmetic crossover and
Gaussian mutation, each child may hill-climb for a few generations with
probability ``p_local`` (its step shrinking by ``0.9`` each generation)
before the improved children replace their parents greedily. Mealpy encodes
the genes as bitstrings; here the equivalent operators act directly on
continuous genes.

Balance
    Exploration comes from crossover and the Gaussian mutation kick;
    exploitation comes from the per-child hill climbing, whose shrinking
    step performs a fine local descent around each promising child.

Operator inventory (all vectorized):

* `local_search`
  — per-agent hill
  climbing (``@staticmethod``, needs ``ctx.rng`` and a scorer).
*``arith_blend``/``perturb``— inherited arithmetic crossover and
  masked Gaussian mutation kernels.
*``clip``/``bounds``/``greedy``— inherited bound repair, bound
  expansion and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Moscato, P. (1989). On evolution, search, optimization, genetic
    algorithms and martial arts: Towards memetic algorithms. Caltech
    Concurrent Computation Program Report 826."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.evolutionary.ma.operators import (
    MemeticAlgorithmOperatorMixin,
)

__all__ = [
    "MemeticAlgorithm",
    "MemeticAlgorithmOperatorMixin",
]


@cm.template
class MemeticAlgorithm(MemeticAlgorithmOperatorMixin):
    """Memetic algorithm: GA plus per-agent hill climbing.

        Moscato, P. (1989). On evolution, search, optimization, genetic
        algorithms and martial arts: Towards memetic algorithms. Caltech
        Concurrent Computation Program Report 826.

        Tournament-selected parents breed via arithmetic crossover
        (`arith_blend`
          ) and masked Gaussian
        mutation (`perturb`
          ); each child
        then hill-climbs for ``max_local_gens`` steps with probability
    ``p_local`` (`local_search`
      ) before
        greedy replacement.

        Attributes:
            pc: crossover probability.
            pm: per-gene mutation probability.
            p_local: probability that a child hill-climbs.
            max_local_gens: maximum hill-climb generations per child.
            k_way: tournament size as a fraction of the population."""

    pc: cm.Argument[float, (0.0, 1.0), 0.85]
    pm: cm.Argument[float, (0.0, 1.0), 0.15]
    p_local: cm.Argument[float, (0.0, 1.0), 0.5]
    max_local_gens: cm.Argument[int, (2, 50), 10]
    k_way: cm.Argument[float, (0.0, 1.0), 0.2]

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one memetic generation.

                Pipeline in order: tournament-select parent pairs; blend the
                crossed pairs; apply masked Gaussian mutation; clip into the
                bounds; score the children; hill-climb each child with probability
        ``p_local``; re-score the refined children; keep the greedy
                winners.

                Args:
                    e: current epoch index.
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        low, high = self.bounds(bounds)
        span = high - low

        k = max(2, int(float(self.k_way) * n))
        pairs = np.empty((n, 2), dtype=np.int64)
        for c in range(n):
            for p in range(2):
                cand = rng.integers(0, n, k)
                pairs[c, p] = cand[int(cm.best_index(f[cand], ctx.sense))]
        kids = x[pairs[:, 0]].copy()
        cross = rng.random(n) < float(self.pc)
        alpha = rng.random((n, ndim))
        blended = self.arith_blend(x[pairs[:, 0]], x[pairs[:, 1]], alpha)
        kids[cross] = blended[cross]
        noise = rng.normal(0.0, 1.0, (n, ndim)) * (self.MUTATION_SCALE * span)
        gate = np.asarray(rng.random((n, ndim)) < float(self.pm))
        kids = self.perturb(kids, noise, gate)
        kids = self.clip(kids, low, high)

        n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
        n_pop.compute << kids
        kid_f = cm.cast(n_pop.F, float)
        kids, _ = self.local_search(
            rng,
            ctx.buff,
            kids,
            kid_f,
            ctx.sense,
            span,
            low,
            high,
            float(self.p_local),
            int(self.max_local_gens),
        )
        n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
        n_pop.compute << kids
        mask = cm.is_best((n_pop.F, pop.F), ctx.sense)
        if mask.size > 0:
            pop.assign[mask] << n_pop.access[mask]  # ty: ignore[invalid-argument-type]

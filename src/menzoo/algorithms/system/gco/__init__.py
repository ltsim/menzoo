"""Germinal center optimization (GCO) family.

Implements the germinal center optimization of Villasenor et al. (2018)
and the developed variant (mealpy ``DevGCO``). The metaphor is antibody
affinity maturation inside a germinal centre: the dark zone performs
hypermutation (donor mutants combined with the incumbent by binomial
crossover at rate ``cr``) while the light zone selects the best clones and
adapts the life signal. The balance shifts from the wide dark-zone
mutation (exploration) to the light-zone selection pressure
(exploitation) as the B-cell counters and life signals accumulate.

Operator inventory (all vectorized):

* `mutate`
  — the binomial
  crossover between donor mutants and the incumbent (``@cm.vectorize``).
* `dark_zone_donors`
  — the
  developed dark-zone donor builder (``@staticmethod``: the pair draws
  need ``ctx.rng``).
*``greedy``/``clip``/``bounds``/``uniform``— inherited elitist
  selection, bound repair, bound expansion and seeding from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

References:
Villasenor, C., Arana-Daniel, N., Alanis, A. Y., Lopez-Franco, C., &
Hernandez-Vargas, E. A. (2018). Germinal center optimization algorithm.
*International Journal of Computational Intelligence Systems*, 12(1), 13."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.system.gco.basegco import (
    DevelopedGerminalCenterOptimization,
)
from menzoo.algorithms.system.gco.operators import (
    GerminalCenterOptimizationOperatorMixin,
)

__all__ = [
    "DevelopedGerminalCenterOptimization",
    "GerminalCenterOptimization",
    "GerminalCenterOptimizationOperatorMixin",
]


@cm.template
class GerminalCenterOptimization(GerminalCenterOptimizationOperatorMixin):
    """Germinal center optimization (GCO).

    Villasenor, C., Arana-Daniel, N., Alanis, A. Y., Lopez-Franco, C., &
    Hernandez-Vargas, E. A. (2018). Germinal center optimization algorithm.
    *International Journal of Computational Intelligence Systems*, 12(1),
    13.

    The reference variant: donors follow $r1 + wf (r2 - r3)$ with
    counter-weighted selection, one B-cell is updated at a time, and the
    life signals adapt from normalized fitness.

    Attributes:
        cr: binomial crossover rate.
        wf: mutation weight scaling the difference vector.
        counter: per-cell affinity counter biasing donor selection.
        life: per-cell life signal; boosted on improvement, reset from fitness."""

    cr: cm.Argument[float, (0.0, 1.0), 0.7]
    wf: cm.Argument[float, (0.0, 3.0), 1.25]

    counter: cm.Variable[np.ndarray]
    life: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the B-cells and reset the counters and life signals.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.counter = np.ones(pop.size, dtype=float)
        self.life = np.full(pop.size, self.LIFE_INIT, dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one GCO epoch: counter update, dark zone, light zone.

        Pipeline: age each B-cell counter by its life signal, then for each
        cell draw a donor and a binomial crossover trial, greedily accept
        it and boost the life of improved cells, and finally reset the life
        signals from the normalized fitness.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        low, high = self.bounds(bounds)
        counter = cm.cast(self.counter, float)
        life = cm.cast(self.life, float)
        if counter.shape != (n,):
            counter = np.ones(n, dtype=float)
            life = np.full(n, self.LIFE_INIT, dtype=float)

        for i in range(n):
            if rng.uniform(0.0, self.LIFE_DRAW_MAX) < life[i]:
                counter[i] += 1.0
            elif counter[i] > 1.0:
                counter[i] -= 1.0
            total = float(np.sum(counter))
            probs = counter / total if total > 0.0 else np.full(n, 1.0 / n)
            r1, r2, r3 = rng.choice(n, 3, replace=False, p=probs)
            x = cm.cast(pop.X[:n], float)
            old_f = float(cm.cast(pop.F[:n], float)[i])
            donor = x[r1] + float(self.wf) * (x[r2] - x[r3])
            keep = rng.random(bounds.ndim) < float(self.cr)
            trial = np.where(keep, donor, x[i])
            cand = x.copy()
            cand[i] = trial
            self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)
            new_f = float(cm.cast(pop.F[:n], float)[i])
            better = cm.cast(
                cm.is_best((np.array([new_f]), np.array([old_f])), ctx.sense)
            )
            if len(better) > 0:
                life[i] += self.LIFE_BOOST

        f = cm.cast(pop.F[:n], float)
        fmax, fmin = float(np.max(f)), float(np.min(f))
        fit = (f - fmax) / (fmin - fmax + 1e-12)
        if ctx.sense != "min":
            fit = 1.0 - fit
        life = life - self.LIFE_BOOST + self.LIFE_BOOST * fit
        self.counter, self.life = counter, life

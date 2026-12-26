"""Differential evolution (DE) family.

Differential evolution mutates each target vector by adding a scaled
difference of other population members, then recombines the mutant with the
target through binomial crossover (one gene is always taken from the donor)
and keeps the trial only when it improves. The base implementation exposes
six classic schemes; the adaptive variants tune the control parameters from
the search history — JADE archives successful donors and adapts ``F``/``CR``,
SADE learns strategy probabilities, SHADE/SHADE variants sample ``F``/``CR``
from decaying memories, L-SHADE additionally shrinks the population
linearly, and SAP-DE gives every agent private rates and grows or shrinks
the population.

Balance
    Exploration comes from the scaled difference vectors and the
    distribution tails of ``F`` (Cauchy in the adaptive variants);
    exploitation comes from the greedy trial replacement and, in the
    adaptive variants, from concentrating ``F``/``CR`` around the values
    that recently produced improvements.

Operator inventory (all vectorized):

* `crossover`
  — binomial
  crossover gene choice (``@cm.vectorize``).
* `binomial_mask`
  — crossover
  coin flips plus the guaranteed donor dimension (``@staticmethod``,
  needs ``ctx.rng``).
* `distinct_indices`
  — distinct
  donor sampling (``@staticmethod``, needs ``ctx.rng``).
* `snapshot_score`
  — snapshot
  scoring (``@staticmethod``).
* `remove_row`
  — dense row
  removal for population resizing (``@staticmethod``).
* `shade_step`
  — one SHADE
  epoch (``@staticmethod``).
*``clip``/``bounds``/``greedy``— inherited bound repair, bound
  expansion and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Storn, R., & Price, K. (1997). Differential evolution - a simple and
    efficient heuristic for global optimization over continuous spaces.
    *Journal of Global Optimization*, 11, 341-359."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.evolutionary.de.jade import (
    AdaptiveDifferentialEvolution,
)
from menzoo.algorithms.evolutionary.de.l_shade import (
    LinearPopulationReductionSuccessHistoryAdaptiveDifferentialEvolution,
)
from menzoo.algorithms.evolutionary.de.operators import (
    DifferentialEvolutionOperatorMixin,
)
from menzoo.algorithms.evolutionary.de.sade import (
    SelfAdaptiveDifferentialEvolution,
)
from menzoo.algorithms.evolutionary.de.sap_de import (
    SelfAdaptivePopulationDifferentialEvolution,
)
from menzoo.algorithms.evolutionary.de.shade import (
    SuccessHistoryAdaptiveDifferentialEvolution,
)

__all__ = [
    "AdaptiveDifferentialEvolution",
    "DifferentialEvolution",
    "DifferentialEvolutionOperatorMixin",
    "LinearPopulationReductionSuccessHistoryAdaptiveDifferentialEvolution",
    "SelfAdaptiveDifferentialEvolution",
    "SelfAdaptivePopulationDifferentialEvolution",
    "SuccessHistoryAdaptiveDifferentialEvolution",
]


@cm.template
class DifferentialEvolution(DifferentialEvolutionOperatorMixin):
    """Differential evolution (DE/rand/1/bin and five more schemes).

    Storn, R., & Price, K. (1997). Differential evolution - a simple and
    efficient heuristic for global optimization over continuous spaces.
    *Journal of Global Optimization*, 11, 341-359.

    The base variant;``strategy`` selects DE/rand/1 (0), DE/best/1 (1),
    DE/best/2 (2), DE/rand/2 (3), DE/current-to-best/1 (4) or
    DE/current-to-rand/1 (5).

    Attributes:
        wf: difference-vector weight ``F``.
        cr: binomial crossover rate.
        strategy: mutation scheme selector in ``[0, 5]``."""

    wf: cm.Argument[float, (0.0, 2.0), 0.8]
    cr: cm.Argument[float, (0.0, 1.0), 0.9]
    strategy: cm.Argument[int, (0, 5), 0]

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one differential-evolution generation.

        Pipeline in order: build a mutant per target under ``strategy``;
        draw the crossover mask; recombine
        (`crossover`
          ); clip into
        the bounds; keep the greedy winners.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        best = x[int(cm.best_index(cm.cast(pop.F[:n]), ctx.sense))]
        mutants = np.empty_like(x)
        for i in range(n):
            s = int(self.strategy)
            if s == 0:
                a, b, c = x[self.distinct_indices(rng, n, i, 3)]
                mutants[i] = a + self.wf * (b - c)
            elif s == 1:
                a, b = x[self.distinct_indices(rng, n, i, 2)]
                mutants[i] = best + self.wf * (a - b)
            elif s == 2:
                idx = self.distinct_indices(rng, n, i, 4)
                mutants[i] = (
                    best
                    + self.wf * (x[idx[0]] - x[idx[1]])
                    + self.wf * (x[idx[2]] - x[idx[3]])
                )
            elif s == 3:
                idx = self.distinct_indices(rng, n, i, 5)
                mutants[i] = (
                    x[idx[0]]
                    + self.wf * (x[idx[1]] - x[idx[2]])
                    + self.wf * (x[idx[3]] - x[idx[4]])
                )
            elif s == 4:
                a, b = x[self.distinct_indices(rng, n, i, 2)]
                mutants[i] = x[i] + self.wf * (best - x[i]) + self.wf * (a - b)
            else:
                a, b, c = x[self.distinct_indices(rng, n, i, 3)]
                k = float(rng.random())
                mutants[i] = x[i] + k * (a - x[i]) + self.wf * (b - c)
        low, high = self.bounds(bounds)
        if int(self.strategy) == 5:
            # DE/current-to-rand/1 skips binomial crossover (rotational invariance).
            trial = mutants
        else:
            take = self.binomial_mask(rng, n, ndim, np.full(n, float(self.cr)))
            trial = self.crossover(x, mutants, take)
        clipped = self.clip(trial, low, high)
        n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
        n_pop.compute << clipped
        f_old = cm.cast(pop.F[:n], float)
        f_new = cm.cast(n_pop.F[:n], float)
        mask = np.flatnonzero(f_new <= f_old if ctx.sense == "min" else f_new >= f_old)
        if mask.size > 0:
            pop.assign[mask] << n_pop.access[mask]  # ty: ignore[invalid-argument-type]

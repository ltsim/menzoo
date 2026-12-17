"""SelfAdaptivePopulationDifferentialEvolution"""

from typing import Final

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.evolutionary.de.operators import (
    DifferentialEvolutionOperatorMixin,
)

_BRANCH_ABS: Final = "ABS"

__all__ = ["SelfAdaptivePopulationDifferentialEvolution"]


@cm.template
class SelfAdaptivePopulationDifferentialEvolution(DifferentialEvolutionOperatorMixin):
    """SAP-DE: self-adaptive-population DE with per-agent CR/MR and resizing.

    Teo, J. (2006). Exploring dynamic self-adaptive populations in
    differential evolution. *Soft Computing*, 10(8), 673-686.

    Each agent carries its own crossover/mutation rates; the population
    grows (inserting mutated best) or shrinks (removing worst) toward a
    sampled target size each epoch.

    Attributes:
        branch: scale sampler branch (``ABS`` or anything else).
        wf: difference-vector weight ``F``.
        SAP_DE_POP_FACTOR: population target as ``POP_FACTOR * ndim``
            before the sampled vote offset (Teo 2006).
        SAP_DE_MIN_POP: smallest population target and the growth offset
            (Teo 2006).
        SAP_DE_INSERT_SIGMA: standard deviation of the Gaussian jitter
            around the best when the population grows (Teo 2006).
        cr_rates: per-agent crossover rates, resized with the population.
        mr_rates: per-agent mutation rates, resized with the population."""

    #: Population target factor applied to the problem dimension
    #: (Teo 2006).
    SAP_DE_POP_FACTOR: cm.Constant[int, 10]
    #: Minimum population target and growth offset (Teo 2006).
    SAP_DE_MIN_POP: cm.Constant[int, 4]
    #: Standard deviation of the insertion jitter around the best
    #: (Teo 2006).
    SAP_DE_INSERT_SIGMA: cm.Constant[float, 0.1]

    branch: cm.Argument[str, _BRANCH_ABS]
    wf: cm.Argument[float, (-3.0, 3.0), 0.8]

    cr_rates: cm.Variable[np.ndarray]
    mr_rates: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the population and the per-agent crossover/mutation rates.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.cr_rates = ctx.rng.uniform(0.0, 1.0, pop.size)
        self.mr_rates = ctx.rng.uniform(0.0, 1.0, pop.size)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one SAP-DE generation and resize the population.

        Pipeline in order: draw (or refresh) the private rates; build
        rand/1 mutants weighted by the mutation rates; cross and clip;
        score; sample the target size; keep the greedy winners; then shrink
        from the worst or grow around the best to hit the target.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        cr = cm.cast(self.cr_rates, float)
        mr = cm.cast(self.mr_rates, float)
        if cr.shape[0] != n:
            cr = rng.uniform(0.0, 1.0, n)
            mr = rng.uniform(0.0, 1.0, n)
        x = cm.cast(pop.X[:n], float)
        mutants = np.empty_like(x)
        for i in range(n):
            a, b, c = x[self.distinct_indices(rng, n, i, 3)]
            mutants[i] = a + float(mr[i]) * float(self.wf) * (b - c)
        take = self.binomial_mask(rng, n, ndim, cr)
        low, high = self.bounds(bounds)
        trial = self.crossover(x, mutants, take)
        trial = self.clip(trial, low, high)
        n_pop, new_f = self.snapshot_score(ctx.buff, trial)
        f_old = cm.cast(pop.F[:n], float)
        mask = cm.is_best((new_f, f_old), ctx.sense)
        if str(self.branch) == "ABS":
            votes = rng.normal(0.0, 1.0, n)
        else:
            votes = rng.uniform(-0.5, 0.5, n)
        target = int(
            np.clip(
                round(self.SAP_DE_POP_FACTOR * ndim + votes.mean()),
                self.SAP_DE_MIN_POP,
                n + self.SAP_DE_MIN_POP,
            )
        )
        if mask.size > 0:
            pop.assign[mask] << n_pop.access[mask]  # ty: ignore[invalid-argument-type]
        f = cm.cast(pop.F[: pop.size], float)
        if target < n:
            crr = list(cr)
            mrr = list(mr)
            for _ in range(n - target):
                ff = cm.cast(pop.F[: pop.size], float)
                w = int(cm.worst_index(ff, ctx.sense))
                last = pop.size - 1
                if w != last:
                    crr[w], mrr[w] = crr[last], mrr[last]
                self.remove_row(pop, w)
                crr.pop()
                mrr.pop()
            self.cr_rates = cm.cast(crr, float)
            self.mr_rates = cm.cast(mrr, float)
        else:
            self.cr_rates, self.mr_rates = cr, mr
            best = x[int(cm.best_index(f, ctx.sense))]
            for _ in range(target - n):
                if not pop.free_space:
                    break
                span = high - low
                pop.insert(
                    np.clip(
                        best + rng.normal(0.0, self.SAP_DE_INSERT_SIGMA, ndim) * span,
                        low,
                        high,
                    )
                )
                self.cr_rates = np.append(self.cr_rates, float(rng.random()))
                self.mr_rates = np.append(self.mr_rates, float(rng.random()))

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
    """SAP-DE (DESAP): self-adaptive-population DE with encoded CR/MR/pop.

    Teo, J. (2006). Exploring dynamic self-adaptive populations in
    differential evolution. *Soft Computing*, 10(8), 673-686.

    Each individual encodes its own crossover rate (``cr_rates``),
    mutation factor (``mr_rates``), and population-size gene
    (``pop_genes``). All three evolve differentially with the trial vector
    and are inherited on selection. In the ``ABS`` branch the target size
    is ``round(mean(pop_genes))``; otherwise (``REL``) it is
    ``round(n + n * mean(pop_genes))``.

    Note:
        Because ``cmenpy``'s ``KernelBuffer`` has fixed capacity equal to
        the initial ``pop_size``, growth beyond the initial buffer size
        stops when ``pop.free_space`` reaches zero.

    Attributes:
        branch: resizing mode (``ABS`` for absolute, anything else for
            relative).
        SAP_DE_POP_FACTOR: initial population factor ``10 * ndim`` for
            ``ABS`` mode (Teo 2006).
        SAP_DE_MIN_POP: smallest population target (Teo 2006).
        SAP_DE_INSERT_SIGMA: standard deviation of the Gaussian jitter
            around the best when the population grows.
        cr_rates: per-agent evolving crossover rates.
        mr_rates: per-agent evolving mutation factors.
        pop_genes: per-agent evolving population-size genes."""

    #: Initial population factor applied to the problem dimension
    #: (Teo 2006).
    SAP_DE_POP_FACTOR: cm.Constant[int, 10]
    #: Minimum population target (Teo 2006).
    SAP_DE_MIN_POP: cm.Constant[int, 4]
    #: Standard deviation of the insertion jitter around the best.
    SAP_DE_INSERT_SIGMA: cm.Constant[float, 0.1]

    branch: cm.Argument[str, _BRANCH_ABS]

    cr_rates: cm.Variable[np.ndarray]
    mr_rates: cm.Variable[np.ndarray]
    pop_genes: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the population and per-agent encoded CR, MR, and pop genes.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        n = pop.size
        ndim = ctx.bounds.ndim
        self.cr_rates = ctx.rng.uniform(0.0, 1.0, n)
        self.mr_rates = ctx.rng.uniform(0.0, 1.0, n)
        if str(self.branch) == _BRANCH_ABS:
            self.pop_genes = np.maximum(
                float(self.SAP_DE_MIN_POP),
                float(self.SAP_DE_POP_FACTOR * ndim) + ctx.rng.normal(0.0, 1.0, n),
            )
        else:
            self.pop_genes = ctx.rng.uniform(-0.5, 0.5, n)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one DESAP generation and resize the population.

        Pipeline in order: mutate solution vectors and encoded
        ``(cr, mr, pop_gene)`` rates with DE/rand/1 using each parent's
        ``mr_i``; cross and clip; score; replace parents non-strictly
        (inheriting winning rates and ``pop_gene``); resize to the
        branch-specific target from the evolved ``pop_genes``.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        is_abs = str(self.branch) == _BRANCH_ABS
        cr = cm.cast(self.cr_rates, float)
        mr = cm.cast(self.mr_rates, float)
        pi = cm.cast(self.pop_genes, float)
        if cr.shape[0] != n or mr.shape[0] != n or pi.shape[0] != n:
            cr = rng.uniform(0.0, 1.0, n)
            mr = rng.uniform(0.0, 1.0, n)
            if is_abs:
                pi = np.maximum(
                    float(self.SAP_DE_MIN_POP),
                    float(self.SAP_DE_POP_FACTOR * ndim) + rng.normal(0.0, 1.0, n),
                )
            else:
                pi = rng.uniform(-0.5, 0.5, n)
        x = cm.cast(pop.X[:n], float)
        mutants = np.empty_like(x)
        cr_trial = np.empty(n, dtype=float)
        mr_trial = np.empty(n, dtype=float)
        pi_trial = np.empty(n, dtype=float)
        for i in range(n):
            a_i, b_i, c_i = self.distinct_indices(rng, n, i, 3)
            f_i = float(mr[i])
            mutants[i] = x[a_i] + f_i * (x[b_i] - x[c_i])
            cr_trial[i] = float(np.clip(cr[a_i] + f_i * (cr[b_i] - cr[c_i]), 0.0, 1.0))
            mr_trial[i] = float(np.clip(mr[a_i] + f_i * (mr[b_i] - mr[c_i]), 0.0, 1.0))
            raw_pi = float(pi[a_i] + f_i * (pi[b_i] - pi[c_i]))
            if is_abs:
                pi_trial[i] = max(float(self.SAP_DE_MIN_POP), raw_pi)
            else:
                pi_trial[i] = float(np.clip(raw_pi, -0.5, 0.5))
        take = self.binomial_mask(rng, n, ndim, cr)
        low, high = self.bounds(bounds)
        trial = self.crossover(x, mutants, take)
        trial = self.clip(trial, low, high)
        n_pop, new_f = self.snapshot_score(ctx.buff, trial)
        f_old = cm.cast(pop.F[:n], float)
        replace_mask = np.flatnonzero(
            new_f <= f_old if ctx.sense == "min" else new_f >= f_old
        )
        if replace_mask.size > 0:
            pop.assign[replace_mask] << n_pop.access[replace_mask]  # ty: ignore[invalid-argument-type]
            cr[replace_mask] = cr_trial[replace_mask]
            mr[replace_mask] = mr_trial[replace_mask]
            pi[replace_mask] = pi_trial[replace_mask]
        if is_abs:
            target = round(float(np.mean(pi)))
        else:
            target = round(n + n * float(np.mean(pi)))
        target = max(self.SAP_DE_MIN_POP, target)
        f = cm.cast(pop.F[: pop.size], float)
        if target < n:
            crr = list(cr)
            mrr = list(mr)
            pir = list(pi)
            for _ in range(n - target):
                ff = cm.cast(pop.F[: pop.size], float)
                w = int(cm.worst_index(ff, ctx.sense))
                last = pop.size - 1
                if w != last:
                    crr[w], mrr[w], pir[w] = crr[last], mrr[last], pir[last]
                self.remove_row(pop, w)
                crr.pop()
                mrr.pop()
                pir.pop()
            self.cr_rates = cm.cast(crr, float)
            self.mr_rates = cm.cast(mrr, float)
            self.pop_genes = cm.cast(pir, float)
        else:
            self.cr_rates = cr
            self.mr_rates = mr
            self.pop_genes = pi
            best_idx = int(cm.best_index(f, ctx.sense))
            # Read fresh coordinates from pop after selection (not stale x)
            best = cm.cast(pop.X[best_idx], float)
            best_cr = float(cr[best_idx])
            best_mr = float(mr[best_idx])
            best_pi = float(pi[best_idx])
            span = high - low
            for _ in range(target - n):
                if not pop.free_space:
                    break
                pop.insert(
                    np.clip(
                        best + rng.normal(0.0, self.SAP_DE_INSERT_SIGMA, ndim) * span,
                        low,
                        high,
                    )
                )
                self.cr_rates = np.append(self.cr_rates, best_cr)
                self.mr_rates = np.append(self.mr_rates, best_mr)
                self.pop_genes = np.append(self.pop_genes, best_pi)

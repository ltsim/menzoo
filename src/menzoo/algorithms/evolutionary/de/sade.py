"""SelfAdaptiveDifferentialEvolution"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.evolutionary.de.operators import (
    DifferentialEvolutionOperatorMixin,
)

__all__ = ["SelfAdaptiveDifferentialEvolution"]


@cm.template
class SelfAdaptiveDifferentialEvolution(DifferentialEvolutionOperatorMixin):
    """SaDE: self-adaptive DE with strategy-probability and CR learning.

    Qin, A. K., Huang, V. L., & Suganthan, P. N. (2009). Differential
    evolution algorithm with strategy adaptation for global numerical
    optimization. *IEEE Transactions on Evolutionary Computation*, 13(2),
    398-417.

    Four mutation strategies (rand/1, rand-to-best/2, rand/2,
    current-to-rand/1) compete via a sliding window of ``lp`` epochs;
    per-strategy ``CR`` medians adapt from the successful trials recorded
    in the same window, and ``current-to-rand/1`` skips binomial crossover
    to preserve rotational invariance.

    Attributes:
        lp: learning period (sliding window length) in epochs.
        SADE_F_MEAN: mean of the normal ``F`` draw.
        SADE_F_SIGMA: standard deviation of the normal ``F`` draw.
        SADE_CR_INIT: initial ``CR`` median for each strategy.
        SADE_CR_SIGMA: standard deviation of the normal ``CR`` draw.
        SADE_EPS: smoothing constant ``epsilon`` in the success-rate formula.
        strat_probs: selection probability of each of the four strategies.
        cr_medians: adaptive ``CR`` median for each strategy.
        ns_mem: sliding-window success counts ``(lp, 4)``.
        nf_mem: sliding-window failure counts ``(lp, 4)``.
        cr_mem: sliding-window successful ``CR`` log ``(m, 3)`` storing
            ``[epoch, strategy, cr]``."""

    #: Mean of the normal ``F`` draw (Qin, Huang & Suganthan 2009).
    SADE_F_MEAN: cm.Constant[float, 0.5]
    #: Standard deviation of the normal ``F`` draw (Qin, Huang & Suganthan 2009).
    SADE_F_SIGMA: cm.Constant[float, 0.3]
    #: Initial ``CR`` median for each strategy (Qin, Huang & Suganthan 2009).
    SADE_CR_INIT: cm.Constant[float, 0.5]
    #: Standard deviation of the normal ``CR`` draw (Qin, Huang & Suganthan 2009).
    SADE_CR_SIGMA: cm.Constant[float, 0.1]
    #: Smoothing constant ``epsilon`` (Qin, Huang & Suganthan 2009, Eq. 13).
    SADE_EPS: cm.Constant[float, 0.01]

    lp: cm.Argument[int, (10, 200), 50]

    strat_probs: cm.Variable[np.ndarray]
    cr_medians: cm.Variable[np.ndarray]
    ns_mem: cm.Variable[np.ndarray]
    nf_mem: cm.Variable[np.ndarray]
    cr_mem: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the population and the sliding-window adaptation state.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        lp = int(self.lp)
        self.strat_probs = np.full(4, 0.25, dtype=float)
        self.cr_medians = np.full(4, self.SADE_CR_INIT, dtype=float)
        self.ns_mem = np.zeros((lp, 4), dtype=float)
        self.nf_mem = np.zeros((lp, 4), dtype=float)
        self.cr_mem = np.empty((0, 3), dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one SaDE generation.

        Pipeline in order: assign strategies via stochastic universal
        sampling; sample ``F ~ N(0.5, 0.3)`` and resample
        ``CR ~ N(CRm_k, 0.1)`` until inside ``[0, 1]``; build mutants;
        apply binomial crossover except for ``current-to-rand/1``; clip and
        score; replace with non-strict selection while recording strict
        wins/losses and successful ``CR`` values in the ``lp``-epoch
        sliding window; update probabilities and ``CR`` medians every
        epoch once ``e >= lp``.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        lp = int(self.lp)
        x = cm.cast(pop.X[:n], float)
        f_old = cm.cast(pop.F[:n], float)
        best = x[int(cm.best_index(f_old, ctx.sense))]
        probs = cm.cast(self.strat_probs, float)
        probs = probs / probs.sum()
        # Stochastic Universal Sampling (SUS)
        cdf = np.cumsum(probs)
        cdf[-1] = 1.0
        start = float(rng.random()) / n
        points = start + np.arange(n, dtype=float) / n
        picks = np.searchsorted(cdf, points, side="right")
        picks = np.clip(picks, 0, 3)
        rng.shuffle(picks)
        # F ~ N(0.5, 0.3) without clipping to zero
        f_vals = rng.normal(self.SADE_F_MEAN, self.SADE_F_SIGMA, n)
        cr_medians = cm.cast(self.cr_medians, float)
        crs = np.empty(n, dtype=float)
        for i in range(n):
            mu_cr = float(cr_medians[int(picks[i])])
            while True:
                cand = float(rng.normal(mu_cr, self.SADE_CR_SIGMA))
                if 0.0 <= cand <= 1.0:
                    crs[i] = cand
                    break
        mutants = np.empty_like(x)
        for i in range(n):
            s = int(picks[i])
            if s == 0:  # DE/rand/1
                a, b, c = x[self.distinct_indices(rng, n, i, 3)]
                mutants[i] = a + f_vals[i] * (b - c)
            elif s == 1:  # DE/rand-to-best/2
                idx = self.distinct_indices(rng, n, i, 4)
                mutants[i] = (
                    x[i]
                    + f_vals[i] * (best - x[i])
                    + f_vals[i] * (x[idx[0]] - x[idx[1]])
                    + f_vals[i] * (x[idx[2]] - x[idx[3]])
                )
            elif s == 2:  # DE/rand/2
                idx = self.distinct_indices(rng, n, i, 5)
                mutants[i] = (
                    x[idx[0]]
                    + f_vals[i] * (x[idx[1]] - x[idx[2]])
                    + f_vals[i] * (x[idx[3]] - x[idx[4]])
                )
            else:  # DE/current-to-rand/1 (no binomial crossover)
                a, b, c = x[self.distinct_indices(rng, n, i, 3)]
                k = float(rng.random())
                mutants[i] = x[i] + k * (a - x[i]) + f_vals[i] * (b - c)
        take = self.binomial_mask(rng, n, ndim, crs)
        low, high = self.bounds(bounds)
        trial = np.asarray(self.crossover(x, mutants, take), dtype=float)
        # Preserve rotational invariance for DE/current-to-rand/1
        arith = picks == 3
        if np.any(arith):
            trial[arith] = mutants[arith]
        trial = self.clip(trial, low, high)
        n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
        n_pop.compute << trial
        f_new = cm.cast(n_pop.F[:n], float)
        strict_mask = cm.is_best((f_new, f_old), ctx.sense)
        replace_mask = np.flatnonzero(
            f_new <= f_old if ctx.sense == "min" else f_new >= f_old
        )
        ns_mem = cm.cast(self.ns_mem, float)
        nf_mem = cm.cast(self.nf_mem, float)
        slot = e % lp
        ns_row = np.zeros(4, dtype=float)
        nf_row = np.zeros(4, dtype=float)
        for s in range(4):
            s_idx = np.nonzero(picks == s)[0]
            won = int(np.isin(strict_mask, s_idx).sum())
            ns_row[s] = won
            nf_row[s] = s_idx.size - won
        ns_mem[slot] = ns_row
        nf_mem[slot] = nf_row
        self.ns_mem = ns_mem
        self.nf_mem = nf_mem
        cr_mem = cm.cast(self.cr_mem, float)
        if cr_mem.size > 0:
            cr_mem = cr_mem[cr_mem[:, 0] > e - lp]
        if strict_mask.size > 0:
            new_rows = np.column_stack(
                [
                    np.full(strict_mask.size, float(e), dtype=float),
                    picks[strict_mask].astype(float),
                    crs[strict_mask],
                ]
            )
            cr_mem = np.vstack([cr_mem, new_rows]) if cr_mem.size > 0 else new_rows
        self.cr_mem = cr_mem
        if e >= lp:
            ns_sum = ns_mem.sum(axis=0)
            nf_sum = nf_mem.sum(axis=0)
            denom = ns_sum + nf_sum
            s_rates = np.where(denom > 0.0, ns_sum / np.maximum(denom, 1.0), 0.0)
            s_rates = s_rates + self.SADE_EPS
            self.strat_probs = s_rates / s_rates.sum()
            for s in range(4):
                if cr_mem.size > 0:
                    vals = cr_mem[cr_mem[:, 1] == s, 2]
                    if vals.size > 0:
                        cr_medians[s] = float(np.median(vals))
            self.cr_medians = cr_medians
        if replace_mask.size > 0:
            pop.assign[replace_mask] << n_pop.access[replace_mask]  # ty: ignore[invalid-argument-type]

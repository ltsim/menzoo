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
    """SADE: self-adaptive DE with strategy-probability learning.

    Qin, A. K., & Suganthan, P. N. (2005). Self-adaptive differential
    evolution algorithm for numerical optimization. *Proc. IEEE CEC*,
    1785-1791.

    Four mutation strategies (rand/1, rand-to-best/2, rand/2,
    current-to-rand/1) compete; their selection probabilities are refreshed
    every ``lp`` epochs from the running success rates.

    Attributes:
        lp: learning period in epochs.
        SADE_F_MEAN: mean of the normal ``F`` draw.
        SADE_F_SIGMA: standard deviation of the normal ``F`` draw.
        SADE_CR_MEANS: per-strategy mean of the normal ``CR`` draw.
        SADE_CR_SIGMA: standard deviation of the normal ``CR`` draw
            (Qin & Suganthan 2005).
        strat_probs: selection probability of each of the four strategies.
        succ: success count of each strategy since the last refresh.
        fail: failure count of each strategy since the last refresh."""

    #: Mean of the normal ``F`` draw (Qin & Suganthan 2005).
    SADE_F_MEAN: cm.Constant[float, 0.5]
    #: Standard deviation of the normal ``F`` draw (Qin & Suganthan 2005).
    SADE_F_SIGMA: cm.Constant[float, 0.3]
    #: Per-strategy mean of the normal ``CR`` draw (Qin & Suganthan 2005).
    SADE_CR_MEANS: cm.Constant[tuple[float, ...], (0.1, 0.9, 0.9, 0.9)]
    #: Standard deviation of the normal ``CR`` draw (Qin & Suganthan 2005).
    SADE_CR_SIGMA: cm.Constant[float, 0.1]

    lp: cm.Argument[int, (10, 200), 50]

    strat_probs: cm.Variable[np.ndarray]
    succ: cm.Variable[np.ndarray]
    fail: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the population and the uniform strategy bookkeeping.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.strat_probs = np.full(4, 0.25, dtype=float)
        self.succ = np.zeros(4, dtype=float)
        self.fail = np.zeros(4, dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one SADE generation.

                Pipeline in order: draw strategy picks and per-individual ``F``/``CR``;
                build mutants under the picked strategies; cross and clip; score;
                credit wins and losses; refresh the strategy probabilities every
        ``lp`` epochs; keep the greedy winners.

                Args:
                    e: current epoch index.
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        best = x[int(cm.best_index(cm.cast(pop.F[:n]), ctx.sense))]
        probs = cm.cast(self.strat_probs, float)
        probs = probs / probs.sum()
        picks = rng.choice(4, n, p=probs)
        f_vals = np.clip(rng.normal(self.SADE_F_MEAN, self.SADE_F_SIGMA, n), 0.0, 2.0)
        cr_means = np.array(self.SADE_CR_MEANS)
        crs = np.clip(rng.normal(cr_means[picks], self.SADE_CR_SIGMA), 0.0, 1.0)
        mutants = np.empty_like(x)
        for i in range(n):
            s = int(picks[i])
            if s == 0:  # rand/1
                a, b, c = x[self.distinct_indices(rng, n, i, 3)]
                mutants[i] = a + f_vals[i] * (b - c)
            elif s == 1:  # rand-to-best/2
                idx = self.distinct_indices(rng, n, i, 4)
                mutants[i] = (
                    x[i]
                    + f_vals[i] * (best - x[i])
                    + f_vals[i] * (x[idx[0]] - x[idx[1]])
                    + f_vals[i] * (x[idx[2]] - x[idx[3]])
                )
            elif s == 2:  # rand/2
                idx = self.distinct_indices(rng, n, i, 5)
                mutants[i] = (
                    x[idx[0]]
                    + f_vals[i] * (x[idx[1]] - x[idx[2]])
                    + f_vals[i] * (x[idx[3]] - x[idx[4]])
                )
            else:  # current-to-rand/1
                a, b, c = x[self.distinct_indices(rng, n, i, 3)]
                k = float(rng.random())
                mutants[i] = x[i] + k * (a - x[i]) + f_vals[i] * (b - c)
        take = self.binomial_mask(rng, n, ndim, crs)
        low, high = self.bounds(bounds)
        trial = self.crossover(x, mutants, take)
        trial = self.clip(trial, low, high)
        n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
        n_pop.compute << trial
        mask = cm.is_best((n_pop.F, pop.F), ctx.sense)
        succ = cm.cast(self.succ, float)
        fail = cm.cast(self.fail, float)
        for s in range(4):
            won = int(np.isin(mask, np.nonzero(picks == s)[0]).sum())
            tot = int(np.sum(picks == s))
            succ[s] += won
            fail[s] += tot - won
        self.succ, self.fail = succ, fail
        if (e + 1) % int(self.lp) == 0:
            rates = succ / np.maximum(succ + fail, 1.0)
            if rates.sum() <= 0.0:
                rates = np.full(4, 0.25)
            else:
                rates = 0.1 + 0.9 * rates / rates.sum()
                rates = rates / rates.sum()
            self.strat_probs = rates
            self.succ = np.zeros(4, dtype=float)
            self.fail = np.zeros(4, dtype=float)
        if mask.size > 0:
            pop.assign[mask] << n_pop.access[mask]  # ty: ignore[invalid-argument-type]

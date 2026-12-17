"""Imperialist competitive algorithm (ICA).

Implements the imperialist competitive algorithm of Atashpaz-Gargari &
Lucas (2007). A population is partitioned into empires, each headed by an
imperialist (the fittest member assigned to it). Colonies assimilate
toward their imperialist, some undergo a random revolution, and empires
compete every epoch for the weakest colony of the weakest empire. Stronger
empires (lower total cost) win more colonies, so the search balances
colonial exploitation of a few guides with the exploration of revolutions
and inter-empire competition.

Operator inventory:

* `assimilate`
  —
  colonial assimilation step (``@cm.vectorize``, pure elementwise math).
*``greedy``/``clip``/``bounds``/``uniform``— inherited elitist
  selection, bound repair, bound expansion, and uniform seeding from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
---------
Atashpaz-Gargari, E., & Lucas, C. (2007). Imperialist competitive
algorithm: an algorithm for optimization inspired by imperialistic
competition. *2007 IEEE Congress on Evolutionary Computation*, 4661-4667."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.human.ica.operators import (
    ImperialistCompetitiveAlgorithmOperatorMixin,
)

__all__ = [
    "ImperialistCompetitiveAlgorithm",
    "ImperialistCompetitiveAlgorithmOperatorMixin",
]


@cm.template
class ImperialistCompetitiveAlgorithm(ImperialistCompetitiveAlgorithmOperatorMixin):
    """Imperialist competitive algorithm.

    Atashpaz-Gargari, E., & Lucas, C. (2007). Imperialist competitive
    algorithm: an algorithm for optimization inspired by imperialistic
    competition. *2007 IEEE Congress on Evolutionary Computation*,
    4661-4667.

    Colonies assimilate toward their imperialist, undergo revolution,
    then empires compete for the weakest colony.

    Attributes:
        empire_count: number of empires (imperialists).
        assimilation_coeff: scale of the colonial assimilation step.
        revolution_prob: per-colony revolution probability.
        revolution_rate: fraction of dimensions perturbed in a revolution.
        revolution_step_size: Gaussian revolution step scale.
        zeta: weight of the empire mean cost in the total cost.
        assign: Empire index assigned to each colony."""

    empire_count: cm.Argument[int, (2, 50), 5]
    assimilation_coeff: cm.Argument[float, (1.0, 3.0), 1.5]
    revolution_prob: cm.Argument[float, (0.0, 1.0), 0.05]
    revolution_rate: cm.Argument[float, (0.0, 1.0), 0.1]
    revolution_step_size: cm.Argument[float, (0.0, 1.0), 0.1]
    zeta: cm.Argument[float, (0.0, 1.0), 0.1]

    assign: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the population and partition it into empires.

        Fitness-proportionally assigns every non-imperialist colony to an
        empire based on the imperialists' power.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        n = pop.size
        n_emp = min(int(self.empire_count), n - 1)
        f = cm.cast(pop.F[:n], float)
        order = np.argsort(f) if ctx.sense == "min" else np.argsort(-f)
        imp = order[:n_emp]
        rest = order[n_emp:]
        # fitness-proportional colony assignment to empires
        imp_f = self.cost(f[imp], ctx.sense)
        w = np.abs(imp_f - (np.max(imp_f) + np.min(imp_f)))
        s = w.sum()
        probs = w / s if s > 0 else np.full(n_emp, 1.0 / n_emp)
        counts = (probs * len(rest)).astype(int)
        while counts.sum() < len(rest):
            counts[int(np.argmax(probs))] += 1
        a = np.zeros(n, dtype=int)
        a[imp] = np.arange(n_emp)
        pos = 0
        for k in range(n_emp):
            a[rest[pos : pos + counts[k]]] = k
            pos += counts[k]
        if pos < len(rest):
            a[rest[pos:]] = n_emp - 1
        self.assign = a

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one imperialist-competitive generation.

        Pipeline: locate each empire's imperialist, assimilate colonies,
        apply revolutions, greedy-select, recompute imperialist indices,
        evaluate empire total costs, then move the weakest empire's
        weakest colony to the winner of the competition.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        n_emp = min(int(self.empire_count), n - 1)
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        a = cm.cast(self.assign)
        if a.shape[0] != n:
            a = np.zeros(n, dtype=int)
        # imperialists = best of each empire
        imp_idx = np.zeros(n_emp, dtype=int)
        for k in range(n_emp):
            members = np.where(a == k)[0]
            if len(members) == 0:
                imp_idx[k] = int(cm.best_index(f, ctx.sense))
            else:
                m = members[int(cm.best_index(f[members], ctx.sense))]
                imp_idx[k] = int(m)
        guides = x[imp_idx[a]]
        beta = self.assimilation_coeff * rng.uniform(0.0, 1.0, (n, ndim))
        new_x = self.assimilate(x, guides, beta)
        # revolution on random subset of dims
        n_rev = max(1, round(self.revolution_rate * ndim))
        rev_mask = rng.random(n) < self.revolution_prob
        rev_mask[imp_idx] = True
        noise = rng.standard_normal((n, ndim)) * self.revolution_step_size
        cols = np.argsort(rng.random((n, ndim)), axis=1)[:, :n_rev]
        upd = new_x.copy()
        for i in np.where(rev_mask)[0]:
            upd[i, cols[i]] = new_x[i, cols[i]] + noise[i, cols[i]]
        low, high = self.bounds(bounds)
        self.greedy(ctx.buff, pop, self.clip(upd, low, high), ctx.sense)
        # refresh imperialists after greedy update
        f2 = cm.cast(pop.F[:n], float)
        for k in range(n_emp):
            members = np.where(a == k)[0]
            if len(members):
                imp_idx[k] = int(members[int(cm.best_index(f2[members], ctx.sense))])
        # empire total costs + competition for weakest colony
        costs = np.zeros(n_emp)
        for k in range(n_emp):
            members = np.where(a == k)[0]
            col = [j for j in members if j != imp_idx[k]]
            values = self.cost(f2, ctx.sense)
            mean_c = float(np.mean(values[col])) if col else 0.0
            costs[k] = float(values[imp_idx[k]]) + self.zeta * mean_c
        norm = costs - (np.max(costs) + np.min(costs))
        s = np.sum(np.abs(norm))
        probs = np.abs(norm) / s if s > 0 else np.full(n_emp, 1.0 / n_emp)
        winner = int(np.argmax(probs - rng.uniform(0.0, 1.0, n_emp)))
        weakest = int(np.argmax(costs))
        if weakest != winner:
            cands = [j for j in np.where(a == weakest)[0] if j != imp_idx[weakest]]
            if cands:
                worst = int(cands[int(cm.worst_index(f2[cands], ctx.sense))])
                a[worst] = winner
        self.assign = a

"""Improved multi-operator differential evolution (IMODE) family.

Implements the improved multi-operator differential evolution of Sallam
et al. (2020). Three mutation operators — $current-to-pbest/1/bin$ with
the external archive, $current-to-pbest/1/bin$ on the live population,
and $rand-to-pbest/2$ — compete with adaptive selection probabilities.
The scale factor ``F`` and crossover rate ``CR`` are sampled from
success-history memories refreshed with the weighted Lehmer mean of the
successful parameters, and the archive of replaced parents bounds the
memory of the search.

Model/metaphor
    A portfolio of mutation strategies is treated as a bandit: the
    operators that recently produced the largest relative fitness gains
    are sampled more often, while the success-history memories adapt
``F``/``CR`` toward the values that worked.

Balance
    The ``p``-best anchor and the memory-based ``F``/``CR`` centre the
    search on the incumbent (exploitation), while the archive, the heavy
``F`` tail and the tournament between competing operators keep
    exploring.

Operator inventory (family-specific):

*``mutate``— the three competing mutation operators selected per row
  (``@cm.precompile``).
*``repair``— the three bound-repair strategies (``@cm.reduce``).
*``binomial_xover``/``lehmer_mean``/``keep_winners``— trial recombination,
  the memory update and snapshot selection, inherited from the global
  vocabulary (see [`OperatorMixin`][menzoo.operators.OperatorMixin]).
*``uniform``/``clip``/``bounds``— inherited seeding, bound repair
  and bound expansion from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Sallam, K. M., Elsayed, S. M., Chakrabortty, R. K., & Ryan, M. J.
    (2020). Improved multi-operator differential evolution algorithm for
    solving unconstrained problems. In *2020 IEEE Congress on Evolutionary
    Computation (CEC)* (pp. 1-8). IEEE."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.sota.imode.operators import (
    ImprovedMultiOperatorDifferentialEvolutionOperatorMixin,
)

__all__ = [
    "ImprovedMultiOperatorDifferentialEvolution",
    "ImprovedMultiOperatorDifferentialEvolutionOperatorMixin",
]


@cm.template
class ImprovedMultiOperatorDifferentialEvolution(
    ImprovedMultiOperatorDifferentialEvolutionOperatorMixin
):
    """Improved multi-operator differential evolution.

    Sallam, K. M., Elsayed, S. M., Chakrabortty, R. K., & Ryan, M. J.
    (2020). Improved multi-operator differential evolution algorithm for
    solving unconstrained problems. In *2020 IEEE Congress on Evolutionary
    Computation (CEC)* (pp. 1-8). IEEE.

    The reference variant: three mutation operators compete with adaptive
    selection probabilities,``F``/``CR`` are sampled from the
    success-history memories, and the external archive feeds the
    $current-to-pbest/1/bin-archive$ operator.

    Attributes:
        memory_size: success-history memory length.
        archive_size: maximum external-archive size.
        memory_f: success-history memory of ``F`` values (``memory_size`` slots).
        memory_cr: success-history memory of ``CR`` values (``memory_size`` slots).
        mem_pos: cursor of the next memory slot to overwrite.
        op_probs: selection probability of each of the three operators.
        archive: external archive of accepted vectors for donor sampling.
        archive_len: number of valid rows in ``archive``."""

    memory_size: cm.Argument[int, (2, 100), 5]
    archive_size: cm.Argument[int, (5, 100), 20]

    memory_f: cm.Variable[np.ndarray]
    memory_cr: cm.Variable[np.ndarray]
    mem_pos: cm.Variable[int]
    op_probs: cm.Variable[np.ndarray]
    archive: cm.Variable[np.ndarray]
    archive_len: cm.Variable[int]

    def initialize(self, ctx: Context) -> None:
        """Seed the population and reset the memories and archive.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.memory_f = np.full(int(self.memory_size), self.MEMORY_INIT, dtype=float)
        self.memory_cr = np.full(int(self.memory_size), self.MEMORY_INIT, dtype=float)
        self.mem_pos = 0
        self.op_probs = np.full(3, 1.0 / 3.0, dtype=float)
        self.archive = cm.cast(pop.X[: pop.size], float).copy()
        self.archive_len = pop.size

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one IMODE generation: mutate, repair, cross, select, adapt.

        Pipeline: sample ``F``/``CR`` from the memories, draw the operator
        per row from the selection probabilities, build the archive-
        augmented pool, gather the random indices and ``p``-best anchors,
        mutate, repair out-of-bounds genes, recombine, greedily accept,
        then refresh the memories, archive and operator probabilities from
        the successful parameters.

        Args:
            e: current epoch index (IMODE is epoch-independent).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        h = int(self.memory_size)
        mem_f = cm.cast(self.memory_f, float)
        mem_cr = cm.cast(self.memory_cr, float)
        if mem_f.shape != (h,):
            mem_f = np.full(h, self.MEMORY_INIT, dtype=float)
            mem_cr = np.full(h, self.MEMORY_INIT, dtype=float)
        probs = cm.cast(self.op_probs, float)
        if probs.shape != (3,):
            probs = np.full(3, 1.0 / 3.0, dtype=float)

        x = cm.cast(pop.X[:n], float)
        f_old = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        xs = x[order]

        mem_idx = rng.integers(0, h, n)
        mu_f, mu_cr = mem_f[mem_idx], mem_cr[mem_idx]
        cr = np.clip(rng.normal(mu_cr, self.MEMORY_SIGMA), 0.0, 1.0)
        cr[mu_cr < 0.0] = 0.0
        fv = mu_f + self.MEMORY_SIGMA * np.tan(np.pi * (rng.random(n) - 0.5))
        neg = fv <= 0.0
        while bool(np.any(neg)):
            fv[neg] = mu_f[neg] + self.MEMORY_SIGMA * np.tan(
                np.pi * (rng.random(int(np.sum(neg))) - 0.5)
            )
            neg = fv <= 0.0
        fv = np.clip(fv, 0.0, 1.0)
        cr_sorted = np.sort(cr)

        cum = np.cumsum(probs / np.sum(probs))
        rv = rng.random(n)
        op = np.where(rv <= cum[0], 0, np.where(rv <= cum[1], 1, 2))

        arch = cm.cast(self.archive, float)
        na = int(self.archive_len)
        if arch.shape != (max(na, 1), ndim):
            arch = x.copy()
            na = n
        combined = np.vstack([x, arch[:na]])

        r1 = np.empty(n, dtype=np.int64)
        r3 = np.empty(n, dtype=np.int64)
        for i in range(n):
            pool = [k for k in range(n) if k != i]
            r1[i], r3[i] = rng.choice(pool, 2, replace=False)
        r2 = np.array(
            [
                int(
                    rng.choice([k for k in range(n + na) if k not in (i, r1[i], r3[i])])
                )
                for i in range(n)
            ]
        )
        pbest1 = xs[rng.integers(0, max(int(self.PBEST_NARROW * n), 1), n)]
        pbest2 = xs[rng.integers(0, max(int(self.PBEST_WIDE * n), 2), n)]
        mutant = self.mutate(x, pbest1, pbest2, x[r1], x[r3], combined[r2], fv, op)

        low, high = self.bounds(bounds)
        strategy = int(rng.integers(1, 4))
        rand = (
            rng.uniform(low, high, (n, ndim)) if strategy == 3 else np.zeros((n, ndim))
        )
        mutant = self.repair(mutant, low, high, rand, strategy)
        mutant = self.clip(mutant, low, high)

        if rng.random() < self.XOVER_SWITCH:
            take = rng.random((n, ndim)) <= cr_sorted[:, None]
            for i in range(n):
                if not bool(np.any(take[i])):
                    take[i, int(rng.integers(0, ndim))] = True
            trial = self.binomial_xover(x, mutant, take)
        else:
            trial = x.copy()
            starts = rng.integers(0, ndim, n)
            for i in range(n):
                j = int(starts[i])
                while j < ndim and rng.random() < cr_sorted[i]:
                    trial[i, j] = mutant[i, j]
                    j += 1

        improved = self.keep_winners(ctx.buff, pop, trial, ctx.sense)
        f_new = cm.cast(pop.F[:n], float)
        gap = np.abs(f_old - f_new)
        denom = np.abs(f_old) + 1e-12
        rel = np.where(improved, np.maximum(0.0, (f_old - f_new) / denom), 0.0)
        if ctx.sense != "min":
            rel = np.where(improved, np.maximum(0.0, (f_new - f_old) / denom), 0.0)

        if bool(np.any(improved)):
            w = gap[improved] / (np.sum(gap[improved]) + 1e-12)
            pos = int(self.mem_pos) % h
            mem_f[pos] = float(self.lehmer_mean(fv[improved], w))
            if float(np.max(cr_sorted[improved])) == 0.0:
                mem_cr[pos] = -1.0
            else:
                mem_cr[pos] = float(self.lehmer_mean(cr_sorted[improved], w))
            self.mem_pos = (pos + 1) % h
            self.memory_f, self.memory_cr = mem_f, mem_cr

            kept = cm.cast(pop.X[:n], float)[improved]
            room = max(int(self.archive_size), n) - na
            add = kept[: max(room, 0)] if room > 0 else kept[:0]
            arch = np.vstack([arch[:na], add]) if len(add) else arch[:na]
            if len(arch) > max(int(self.archive_size), n):
                drop = rng.choice(
                    len(arch), len(arch) - max(int(self.archive_size), n), replace=False
                )
                arch = np.delete(arch, drop, axis=0)
            self.archive, self.archive_len = arch, len(arch)

        gains = np.array(
            [
                float(np.mean(rel[op == k])) if bool(np.any(op == k)) else 0.0
                for k in range(3)
            ]
        )
        total = float(np.sum(gains))
        if total > 0.0:
            q = np.clip(gains / total, self.PROB_FLOOR, self.PROB_CAP)
            self.op_probs = q / np.sum(q)
        else:
            self.op_probs = np.full(3, 1.0 / 3.0, dtype=float)

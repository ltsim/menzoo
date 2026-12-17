"""Ensemble sinusoidal differential covariance matrix adaptation (LSHADE-cnEpSin).

Implements the ensemble sinusoidal differential covariance matrix
adaptation with Euclidean neighborhood of Awad et al. (2017), the
LSHADE-cnEpSin lineage. Success-history memories adapt the scale factor
``F`` and crossover rate ``CR``;``F`` follows an ensemble of sinusoidal
configurations that compete through their success records for the first
half of the run and Cauchy memory sampling in the second half; trial
vectors come from binomial recombination or an eigenvector crossover
built from the Euclidean neighborhood of the best; and an external
archive stores replaced parents.

Model/metaphor
    A differential-evolution engine whose two ``F`` configurations are
    an ensemble of experts voted up or down by their recent successes,
    while covariance learning rotates the trial step along the principal
    axes of the local neighborhood.

Balance
    The current-to-``p``-best mutation and the collapsing
    linear-population-reduction select the best region (exploitation);
    the Cauchy ``F`` tail, the archive and the sinusoidal oscillations
    sustain exploration, and the eigenvector crossover adapts the search
    geometry to the landscape.

Operator inventory (family-specific):

*``mutate``— current-to-``p``-best/1 mutation (``@cm.vectorize``).
*``binomial_xover``/``lehmer_mean``/``keep_winners``— trial recombination,
  the memory update and snapshot selection, inherited from the global
  vocabulary (see [`OperatorMixin`][menzoo.operators.OperatorMixin]).
*``uniform``/``clip``/``bounds``— inherited seeding, bound repair
  and bound expansion from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Awad, N. H., Ali, M. Z., & Suganthan, P. N. (2017). Ensemble
    sinusoidal differential covariance matrix adaptation with Euclidean
    neighborhood for solving CEC2017 benchmark problems. In *2017 IEEE
    Congress on Evolutionary Computation (CEC)* (pp. 372-379). IEEE."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.sota.lshadecnepsin.operators import (
    EnsembleSinusoidalDifferentialCovarianceMatrixAdaptationOperatorMixin,
)

__all__ = [
    "EnsembleSinusoidalDifferentialCovarianceMatrixAdaptation",
    "EnsembleSinusoidalDifferentialCovarianceMatrixAdaptationOperatorMixin",
]


@cm.template
class EnsembleSinusoidalDifferentialCovarianceMatrixAdaptation(
    EnsembleSinusoidalDifferentialCovarianceMatrixAdaptationOperatorMixin
):
    """Ensemble sinusoidal differential covariance matrix adaptation.

    Awad, N. H., Ali, M. Z., & Suganthan, P. N. (2017). Ensemble
    sinusoidal differential covariance matrix adaptation with Euclidean
    neighborhood for solving CEC2017 benchmark problems. In *2017 IEEE
    Congress on Evolutionary Computation (CEC)* (pp. 372-379). IEEE.

    The reference variant: success-history memories for ``F``/``CR``,
    sinusoidal ``F`` adaptation with two competing configurations in the
    first half of the run, Cauchy/Gaussian memory sampling in the second
    half, binomial or covariance-eigen crossover, and an external archive.

    Attributes:
        miu_f: initial memory scale factor.
        miu_cr: initial memory crossover rate.
        freq: base frequency of the sinusoidal ``F`` oscillations.
        memory_size: success-history memory length.
        ps: neighborhood fraction for the covariance estimate.
        pc: probability of the covariance-eigen crossover.
        mem_f: success-history memory of ``F`` values (``memory_size`` slots).
        mem_cr: success-history memory of ``CR`` values (``memory_size`` slots).
        mem_pos: cursor of the next memory slot to overwrite.
        archive: external archive of replaced parents for donor sampling.
        archive_len: number of valid rows in ``archive``.
        ns1: successful trials of the first sinusoidal ``F`` configuration.
        ns2: successful trials of the second sinusoidal ``F`` configuration.
        nf1: failed trials of the first sinusoidal ``F`` configuration.
        nf2: failed trials of the second sinusoidal ``F`` configuration."""

    miu_f: cm.Argument[float, (0.1, 1.0), 0.5]
    miu_cr: cm.Argument[float, (0.1, 1.0), 0.5]
    freq: cm.Argument[float, (0.1, 2.0), 0.5]
    memory_size: cm.Argument[int, (1, 100), 5]
    ps: cm.Argument[float, (0.1, 1.0), 0.5]
    pc: cm.Argument[float, (0.1, 1.0), 0.4]

    mem_f: cm.Variable[np.ndarray]
    mem_cr: cm.Variable[np.ndarray]
    mem_pos: cm.Variable[int]
    archive: cm.Variable[np.ndarray]
    archive_len: cm.Variable[int]
    ns1: cm.Variable[int]
    ns2: cm.Variable[int]
    nf1: cm.Variable[int]
    nf2: cm.Variable[int]

    def initialize(self, ctx: Context) -> None:
        """Seed the population and reset the memories, archive and counters.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        h = int(self.memory_size)
        self.mem_f = np.full(h, float(self.miu_f), dtype=float)
        self.mem_cr = np.full(h, float(self.miu_cr), dtype=float)
        self.mem_pos = 0
        self.archive = cm.cast(pop.X[: pop.size], float).copy()
        self.archive_len = pop.size
        self.ns1, self.ns2, self.nf1, self.nf2 = 0, 0, 0, 0

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one LSHADE-cnEpSin generation.

                Pipeline: update the ensemble success ratio, draw ``F`` per row
                (sinusoidal in the first half, Cauchy around the memory in the
                second), draw ``CR`` around the memory, mutate with current-to-
        ``p``-best/1, repair bounds, recombine per row (eigenvector
                crossover with probability ``pc``, else binomial), greedily accept,
                then refresh the memories, success counters and archive.

                Args:
                    e: current epoch index (splits the two ``F`` regimes).
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        h = int(self.memory_size)
        mem_f = cm.cast(self.mem_f, float)
        mem_cr = cm.cast(self.mem_cr, float)
        if mem_f.shape != (h,):
            mem_f = np.full(h, float(self.miu_f), dtype=float)
            mem_cr = np.full(h, float(self.miu_cr), dtype=float)

        x = cm.cast(pop.X[:n], float)
        f_old = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        xs = x[order]
        arch = cm.cast(self.archive, float)
        na = int(self.archive_len)
        if arch.shape != (max(na, 1), ndim):
            arch = x.copy()
            na = n
        combined = np.vstack([x, arch[:na]])
        low, high = self.bounds(bounds)
        first_half = e <= ctx.epochs // 2

        eps = self.SUCCESS_EPS
        s1 = (int(self.ns1) + eps) / (int(self.ns1) + int(self.nf1) + 2 * eps)
        s2 = (int(self.ns2) + eps) / (int(self.ns2) + int(self.nf2) + 2 * eps)
        p1 = s1 / (s1 + s2)

        r_idx = rng.integers(0, h, n)
        f_vec = np.empty(n, dtype=float)
        cfg = np.zeros(n, dtype=np.int64)
        freq_mem = float(self.freq)
        for i in range(n):
            if first_half:
                if rng.random() < p1:
                    f_vec[i] = (
                        self.SIN_OFFSET
                        * np.sin(
                            self.SIN_PERIOD
                            * np.pi
                            * freq_mem
                            * (ctx.epochs - e)
                            / ctx.epochs
                        )
                        + self.SIN_OFFSET
                    )
                    cfg[i] = 1
                else:
                    fq = float(
                        np.clip(
                            rng.standard_cauchy() * self.CAUCHY_SCALE + freq_mem,
                            self.CAUCHY_SCALE,
                            self.FREQ_MAX,
                        )
                    )
                    f_vec[i] = (
                        self.SIN_OFFSET
                        * np.sin(self.SIN_PERIOD * np.pi * fq * e / ctx.epochs)
                        + self.SIN_OFFSET
                    )
                    cfg[i] = 2
            else:
                f_vec[i] = float(
                    rng.standard_cauchy() * self.CAUCHY_SCALE + mem_f[r_idx[i]]
                )
        f_vec = np.clip(f_vec, self.F_MIN, 1.0)
        cr_vec = np.clip(rng.normal(mem_cr[r_idx], self.CAUCHY_SCALE), 0.0, 1.0)

        psize = max(1, int(self.PBEST_FRACTION * n))
        pb = xs[rng.integers(0, psize, n)]
        r1x = np.empty_like(x)
        r2x = np.empty_like(x)
        for i in range(n):
            pool1 = [k for k in range(n) if k != i]
            a = int(rng.choice(pool1))
            pool2 = [k for k in range(n + na) if k not in (i, a)]
            b = int(rng.choice(pool2))
            r1x[i] = x[a]
            r2x[i] = combined[b]
        f_mat = np.broadcast_to(f_vec[:, None], (n, ndim))
        mutant = self.mutate(x, pb, r1x, r2x, f_mat)
        mutant = self.clip(mutant, low, high)

        trial = np.empty_like(x)
        for i in range(n):
            if rng.random() < float(self.pc):
                dist = np.linalg.norm(x - x[order[0]], axis=1)
                nb = max(2, int(float(self.ps) * n))
                hood = x[np.argsort(dist)[:nb]]
                cov = np.cov(hood.T) + np.eye(ndim) * 1e-8
                try:
                    _, vecs = np.linalg.eigh(cov)
                    tp, mp = vecs.T @ x[i], vecs.T @ mutant[i]
                    m = rng.random(ndim) <= cr_vec[i]
                    if not bool(np.any(m)):
                        m[int(rng.integers(0, ndim))] = True
                    trial[i] = vecs @ np.where(m, mp, tp)
                except np.linalg.LinAlgError:
                    m = rng.random(ndim) <= cr_vec[i]
                    if not bool(np.any(m)):
                        m[int(rng.integers(0, ndim))] = True
                    trial[i] = np.where(m, mutant[i], x[i])
            else:
                m = rng.random(ndim) <= cr_vec[i]
                if not bool(np.any(m)):
                    m[int(rng.integers(0, ndim))] = True
                trial[i] = np.where(m, mutant[i], x[i])
        trial = self.clip(trial, low, high)

        mask = self.keep_winners(ctx.buff, pop, trial, ctx.sense)

        if bool(np.any(mask)):
            delta = np.abs(f_old[mask] - cm.cast(pop.F[:n], float)[mask])
            delta = np.maximum(delta, 1e-10)
            w = delta / np.sum(delta)
            pos = int(self.mem_pos) % h
            mem_f[pos] = float(self.lehmer_mean(f_vec[mask], w))
            mem_cr[pos] = float(self.lehmer_mean(cr_vec[mask], w))
            self.mem_pos = (pos + 1) % h
            self.mem_f, self.mem_cr = mem_f, mem_cr
            if first_half:
                self.ns1 = int(self.ns1) + int(np.sum(mask & (cfg == 1)))
                self.ns2 = int(self.ns2) + int(np.sum(mask & (cfg == 2)))
                self.nf1 = int(self.nf1) + int(np.sum(~mask & (cfg == 1)))
                self.nf2 = int(self.nf2) + int(np.sum(~mask & (cfg == 2)))
            old = x[mask]
            arch = np.vstack([arch[:na], old]) if na else old
            if len(arch) > n:
                drop = rng.choice(len(arch), len(arch) - n, replace=False)
                arch = np.delete(arch, drop, axis=0)
            self.archive, self.archive_len = arch, len(arch)
        elif first_half:
            self.nf1 = int(self.nf1) + int(np.sum(~mask & (cfg == 1)))
            self.nf2 = int(self.nf2) + int(np.sum(~mask & (cfg == 2)))

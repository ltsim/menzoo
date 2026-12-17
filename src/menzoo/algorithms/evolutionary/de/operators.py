"""Differential evolution (DE) family operators.

Vectorized operators shared by every variant in this family."""

from typing import Annotated

import cmenpy as cm
import numpy as np
from cmenpy.context import Context
from numpy.typing import NDArray

from menzoo.operators import OperatorMixin
from menzoo.typing import ScalarFloat

__all__ = ["DifferentialEvolutionOperatorMixin"]


@cm.module
class DifferentialEvolutionOperatorMixin(OperatorMixin):
    """Vectorized operators shared by every differential-evolution variant.

        Inheriting this mixin gives a template class the crossover kernel
        (`crossover`) and the mutation/resizing helpers
        (`binomial_mask`,`distinct_indices`,`snapshot_score`,
    `remove_row`,`shade_step`), plus every global operator
        (``clip``,``bounds``,``greedy``, ...) from
        [`OperatorMixin`][menzoo.operators.OperatorMixin].

        Attributes:
            SHADE_CR_SIGMA: standard deviation of the normal ``CR`` sampling
                in the SHADE epoch (Tanabe & Fukunaga 2013).
            SHADE_CAUCHY_SCALE: scale of the Cauchy ``F`` sampling in the
                SHADE epoch (Tanabe & Fukunaga 2013)."""

    #: Standard deviation of the normal ``CR`` draw in ``shade_step``
    #: (Tanabe & Fukunaga 2013).
    SHADE_CR_SIGMA: cm.Constant[float, 0.1]
    #: Scale of the Cauchy ``F`` draw in ``shade_step``
    #: (Tanabe & Fukunaga 2013).
    SHADE_CAUCHY_SCALE: cm.Constant[float, 0.1]

    @cm.vectorize
    def crossover(
        x: ScalarFloat,
        mutant: ScalarFloat,
        take: Annotated[bool, cm.Scalar[bool]],
    ) -> ScalarFloat:
        """Binomial-crossover gene: donor gene when ``take``, else the target.

        Implements ``trial = (u_j <= CR or j == j_rand) ? mutant_j : x_j``
        elementwise. The coin flip and the guaranteed donor dimension are
        folded into ``take`` by`binomial_mask`. Pure elementwise
        arithmetic, so it is a ``@cm.vectorize``kernel.

        Args:
            x: target gene.
            mutant: donor (mutant) gene.
            take:`` True``when this gene takes the donor value.

        Returns:
            the trial gene."""
        return mutant if take else x

    @staticmethod
    def binomial_mask(
        rng: np.random.Generator,
        n: int,
        ndim: int,
        cr: NDArray[np.float64],
    ) -> NDArray[np.bool_]:
        """Draw the crossover mask, forcing one donor gene per row.

        $draws < CR$ chooses the donor genes; on top of that the random
        dimension `` j_rand`` is always taken from the donor, so no trial
        equals its target. The two parts are combined into one boolean
        matrix that`crossover`consumes. A plain helper because the
        draws need ``ctx.rng``.

        Args:
            rng: the run's random generator (``ctx.rng``).
            n: population size.
            ndim: problem dimensions.
            cr: crossover rates ``(n,)`` or ``(n, ndim)``.

        Returns:
            boolean mask ``(n, ndim)`` selecting the donor genes."""
        draws = rng.random((n, ndim))
        take = draws < cr[:, None] if cr.ndim == 1 else draws < cr
        j_rand = rng.integers(0, ndim, n)
        take[np.arange(n), j_rand] = True
        return np.asarray(take)

    @staticmethod
    def distinct_indices(
        rng: np.random.Generator, n: int, exclude: int, k: int
    ) -> NDArray[np.int64]:
        """Sample ``k`` distinct indices from ``range(n)`` excluding ``exclude``.

                The classic DE mutation donors must differ from the target and from
                each other. A plain helper because the draws need ``ctx.rng``.

                Args:
                    rng: the run's random generator (``ctx.rng``).
                    n: population size.
                    exclude: index to omit (usually the target ``i``).
                    k: number of donors to draw.

                Returns:
        ``k`` distinct indices, none equal to ``exclude``."""
        pool = np.delete(np.arange(n), exclude)
        return np.asarray(rng.choice(pool, k, replace=False))

    @staticmethod
    def snapshot_score(
        buff: cm.KernelBuffer, trial: NDArray[np.float64]
    ) -> tuple[cm.PopulationSwarm, NDArray[np.float64]]:
        """Score ``trial`` rows in a snapshot buffer, one evaluation per row.

                Dynamic variants (L-SHADE, SAP-DE) change ``pop.size`` while the
                snapshot buffer keeps its full capacity. A plain helper.

                Args:
                    buff: the live kernel buffer (``ctx.buff``).
                    trial: candidate matrix ``(m, ndim)``.

                Returns:
        ``(snapshot_population, fitness)`` for the ``m`` real rows."""
        s_pop = cm.PopulationSwarm(buff.snapshot)
        m = trial.shape[0]
        if m < s_pop.size:
            s_pop.compute[np.arange(m)] << trial
        else:
            s_pop.compute << trial
        return s_pop, cm.cast(s_pop.F[: trial.shape[0]], float)

    @staticmethod
    def remove_row(pop: cm.PopulationSwarm, idx: int) -> None:
        """Remove physical row ``idx`` keeping active rows densely packed.

                The last active row is raw-copied over ``idx`` (fitness included, no
                re-scoring) before deactivating the tail, so ``pop.X[:size]`` and
        ``pop.F[:size]`` never expose the NaN hole left by ``remove``. A
                plain helper.

                Args:
                    pop: swarm handle over the live buffer.
                    idx: physical row to drop."""
        last = pop.size - 1
        if idx != last:
            pop.assign[idx] << pop.access[last]
        pop.remove(last)

    @staticmethod
    def shade_step(
        _e: int,
        ctx: Context,
        memory_size: int,
        p_best: float,
        mem_f: NDArray[np.float64],
        mem_cr: NDArray[np.float64],
        mem_idx: int,
        archive: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], int, NDArray[np.float64]]:
        """Run one SHADE current-to-pbest/1 epoch; return the updated memories.

                Samples per-individual ``CR`` from the memory (Normal) and ``F`` from
                the memory (Cauchy, resampled until non-negative and capped at one),
                builds the current-to-pbest/1 mutants, crosses and clips them, scores
                them in the snapshot buffer, and updates the memory slots selected by
                the winners with the weighted Lehmer/arithmetic means. A plain helper
                because it drives ``ctx.rng`` and mutates the population.

                Args:
                    _e: current epoch index (kept for signature parity).
                    ctx: run context.
                    memory_size: number of memory slots ``H``.
                    p_best: top fraction treated as "pbest".
                    mem_f: memory of ``F`` values ``(H,)``.
                    mem_cr: memory of ``CR`` values ``(H,)``.
                    mem_idx: next memory slot to overwrite.
                    archive: external archive ``(m, ndim)`` of replaced vectors.

                Returns:
        ``(mem_f, mem_cr, mem_idx, archive)`` after the epoch."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        h = memory_size
        slots = rng.integers(0, h, n)
        crs = np.clip(
            rng.normal(
                mem_cr[slots], DifferentialEvolutionOperatorMixin.SHADE_CR_SIGMA
            ),
            0.0,
            1.0,
        )
        fs = np.empty(n, dtype=float)
        for i in range(n):
            while True:
                cand = float(
                    rng.standard_cauchy()
                    * DifferentialEvolutionOperatorMixin.SHADE_CAUCHY_SCALE
                    + mem_f[slots[i]]
                )
                if cand >= 0.0:
                    fs[i] = min(cand, 1.0)
                    break
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = np.argsort(f) if ctx.sense == "min" else np.argsort(-f)
        top = max(2, int(n * p_best))
        arch = archive
        union = x if arch.shape[0] == 0 else np.vstack([x, arch])
        mutants = np.empty_like(x)
        for i in range(n):
            xb = x[order[int(rng.integers(0, top))]]
            r1 = int(rng.integers(0, n))
            r2 = int(rng.integers(0, union.shape[0]))
            mutants[i] = x[i] + fs[i] * (xb - x[i]) + fs[i] * (x[r1] - union[r2])
        take = DifferentialEvolutionOperatorMixin.binomial_mask(rng, n, ndim, crs)
        low, high = DifferentialEvolutionOperatorMixin.bounds(bounds)
        trial = DifferentialEvolutionOperatorMixin.clip(
            DifferentialEvolutionOperatorMixin.crossover(x, mutants, take),
            low,
            high,
        )
        n_pop, new_f = DifferentialEvolutionOperatorMixin.snapshot_score(
            ctx.buff, trial
        )
        mask = cm.is_best((new_f, f), ctx.sense)
        if mask.size > 0:
            arch = archive
            arch = np.vstack([arch, x[mask]]) if arch.size else x[mask]
            if arch.shape[0] > n:
                arch = arch[np.sort(rng.choice(arch.shape[0], n, replace=False))]
            w = np.abs(f[mask] - new_f[mask])
            w = w / w.sum() if w.sum() > 0.0 else np.full(mask.size, 1.0 / mask.size)
            mf = float(np.sum(w * fs[mask] ** 2) / max(np.sum(w * fs[mask]), 1e-12))
            mcr = float(np.sum(w * crs[mask]))
            k = mem_idx % h
            mem_f[k], mem_cr[k] = mf, mcr
            mem_idx = (mem_idx + 1) % h
            pop.assign[mask] << n_pop.access[mask]  # ty: ignore[invalid-argument-type]
        return mem_f, mem_cr, mem_idx, arch

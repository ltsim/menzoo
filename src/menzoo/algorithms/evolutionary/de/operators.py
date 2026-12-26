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

        Implements ``trial = (u_j < CR or j == j_rand) ? mutant_j : x_j``
        elementwise. The coin flip and the guaranteed donor dimension are
        folded into ``take`` by `binomial_mask`. Pure elementwise
        arithmetic, so it is a ``@cm.vectorize`` kernel.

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

    @cm.vectorize
    def midpoint_repair(
        x: ScalarFloat,
        trial: ScalarFloat,
        low: ScalarFloat,
        high: ScalarFloat,
    ) -> ScalarFloat:
        """Repair out-of-bounds genes toward the midpoint with the parent.

        Implements JADE/SHADE/L-SHADE bound handling:
        ``(low + x) / 2`` if ``trial < low``, ``(high + x) / 2`` if
        ``trial > high``, else ``trial``.

        Args:
            x: target (parent) gene.
            trial: candidate trial gene.
            low: lower bound for this dimension.
            high: upper bound for this dimension.

        Returns:
            the repaired gene."""
        if trial < low:
            return 0.5 * (low + x)
        if trial > high:
            return 0.5 * (high + x)
        return trial

    @staticmethod
    def pbest_donors(
        rng: np.random.Generator, n: int, union_size: int, exclude: int
    ) -> tuple[int, int]:
        """Sample distinct donors ``r1`` in ``P`` and ``r2`` in ``P U A``.

        Enforces ``r1 != exclude``, ``r2 != exclude``, and ``r2 != r1`` as
        required by current-to-pbest/1 in JADE, SHADE, and L-SHADE.

        Args:
            rng: the run's random generator (``ctx.rng``).
            n: active population size.
            union_size: size of ``P U A`` (``n + len(archive)``).
            exclude: target individual index ``i``.

        Returns:
            pair ``(r1, r2)`` of distinct donor indices."""
        r1 = int(rng.integers(0, n - 1))
        if r1 >= exclude:
            r1 += 1
        a, b = (exclude, r1) if exclude < r1 else (r1, exclude)
        r2 = int(rng.integers(0, union_size - 2))
        if r2 >= a:
            r2 += 1
        if r2 >= b:
            r2 += 1
        return r1, r2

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
        *,
        arc_rate: float = 1.0,
        lshade: bool = False,
        p_min: float | None = None,
        p_max: float | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], int, NDArray[np.float64]]:
        """Run one SHADE/L-SHADE current-to-pbest/1 epoch; return updated state.

        Samples per-individual ``CR`` from the memory (Normal; fixed ``0.0``
        when ``lshade=True`` and the memory slot holds the terminal sentinel
        ``-1.0``) and ``F`` from the memory (Cauchy, resampled until strictly
        positive and capped at one), builds the current-to-pbest/1 mutants
        with distinct donors ``r1 != i``, ``r2 != i, r1``, crosses and
        applies midpoint bound repair, scores them in the snapshot buffer,
        replaces parents with non-strictly better trials, archives strictly
        worse parents trimmed to ``round(arc_rate * n)``, and updates the
        memory slot selected by ``mem_idx``.

        When ``lshade=True``, ``mem_cr`` uses the weighted Lehmer mean and
        locks slots at the terminal sentinel ``-1.0`` when
        ``max(S_CR) == 0`` (Tanabe & Fukunaga 2014). Otherwise ``mem_cr``
        uses the weighted arithmetic mean (Tanabe & Fukunaga 2013).

        Args:
            _e: current epoch index (kept for signature parity).
            ctx: run context.
            memory_size: number of memory slots ``H``.
            p_best: top fraction treated as "pbest".
            mem_f: memory of ``F`` values ``(H,)``.
            mem_cr: memory of ``CR`` values ``(H,)``.
            mem_idx: next memory slot to overwrite.
            archive: external archive ``(m, ndim)`` of replaced vectors.
            arc_rate: archive capacity multiplier ``r^arc`` relative to ``n``.
            lshade: enable L-SHADE 2014 Lehmer ``M_CR`` and terminal ``-1.0``.
            p_min: optional lower bound for per-individual ``p_i ~ U[p_min, p_max]``
                (SHADE 2013).
            p_max: optional upper bound for per-individual ``p_i ~ U[p_min, p_max]``
                (SHADE 2013).

        Returns:
            ``(mem_f, mem_cr, mem_idx, archive)`` after the epoch."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        h = memory_size
        slots = rng.integers(0, h, n)
        slot_cr = mem_cr[slots]
        crs = np.clip(
            rng.normal(
                np.where(slot_cr < 0.0, 0.0, slot_cr),
                DifferentialEvolutionOperatorMixin.SHADE_CR_SIGMA,
            ),
            0.0,
            1.0,
        )
        if lshade:
            crs[slot_cr < 0.0] = 0.0
        fs = np.empty(n, dtype=float)
        for i in range(n):
            while True:
                cand = float(
                    rng.standard_cauchy()
                    * DifferentialEvolutionOperatorMixin.SHADE_CAUCHY_SCALE
                    + mem_f[slots[i]]
                )
                if cand > 0.0:
                    fs[i] = min(cand, 1.0)
                    break
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = np.argsort(f) if ctx.sense == "min" else np.argsort(-f)
        arch = archive
        union = x if arch.shape[0] == 0 else np.vstack([x, arch])
        mutants = np.empty_like(x)
        use_rand_p = p_min is not None and p_max is not None and not lshade
        p_lo = min(float(p_min), float(p_max)) if use_rand_p else 0.0  # type: ignore[arg-type]
        p_hi = max(float(p_min), float(p_max)) if use_rand_p else 0.0  # type: ignore[arg-type]
        fixed_top = max(2, round(n * p_best) if lshade else int(n * p_best))
        for i in range(n):
            if use_rand_p:
                pi = float(rng.uniform(p_lo, p_hi)) if p_hi > p_lo else p_hi
                top = max(2, min(n, round(n * pi)))
            else:
                top = fixed_top
            xb = x[order[int(rng.integers(0, top))]]
            r1, r2 = DifferentialEvolutionOperatorMixin.pbest_donors(
                rng, n, union.shape[0], i
            )
            mutants[i] = x[i] + fs[i] * (xb - x[i]) + fs[i] * (x[r1] - union[r2])
        take = DifferentialEvolutionOperatorMixin.binomial_mask(rng, n, ndim, crs)
        low, high = DifferentialEvolutionOperatorMixin.bounds(bounds)
        crossed = DifferentialEvolutionOperatorMixin.crossover(x, mutants, take)
        trial = DifferentialEvolutionOperatorMixin.midpoint_repair(
            x, crossed, low, high
        )
        n_pop, new_f = DifferentialEvolutionOperatorMixin.snapshot_score(
            ctx.buff, trial
        )
        strict_mask = cm.is_best((new_f, f), ctx.sense)
        replace_mask = np.flatnonzero(new_f <= f if ctx.sense == "min" else new_f >= f)
        if strict_mask.size > 0:
            arch = np.vstack([arch, x[strict_mask]]) if arch.size else x[strict_mask]
            w = np.abs(f[strict_mask] - new_f[strict_mask])
            w = (
                w / w.sum()
                if w.sum() > 0.0
                else np.full(strict_mask.size, 1.0 / strict_mask.size)
            )
            mf = float(
                np.sum(w * fs[strict_mask] ** 2)
                / max(np.sum(w * fs[strict_mask]), 1e-12)
            )
            k = mem_idx % h
            if lshade:
                if mem_cr[k] < 0.0 or float(np.max(crs[strict_mask])) == 0.0:
                    mcr = -1.0
                else:
                    mcr = float(
                        np.sum(w * crs[strict_mask] ** 2)
                        / max(np.sum(w * crs[strict_mask]), 1e-12)
                    )
            else:
                mcr = float(np.sum(w * crs[strict_mask]))
            mem_f[k], mem_cr[k] = mf, mcr
            mem_idx = (mem_idx + 1) % h
        max_arch = max(0, round(arc_rate * n))
        if arch.shape[0] > max_arch:
            if max_arch == 0:
                arch = np.empty((0, ndim), dtype=float)
            else:
                arch = arch[np.sort(rng.choice(arch.shape[0], max_arch, replace=False))]
        if replace_mask.size > 0:
            pop.assign[replace_mask] << n_pop.access[replace_mask]  # ty: ignore[invalid-argument-type]
        return mem_f, mem_cr, mem_idx, arch

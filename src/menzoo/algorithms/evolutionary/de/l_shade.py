"""LinearPopulationReductionSuccessHistoryAdaptiveDifferentialEvolution"""

import math

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.evolutionary.de.operators import (
    DifferentialEvolutionOperatorMixin,
)

__all__ = ["LinearPopulationReductionSuccessHistoryAdaptiveDifferentialEvolution"]


@cm.template
class LinearPopulationReductionSuccessHistoryAdaptiveDifferentialEvolution(
    DifferentialEvolutionOperatorMixin
):
    """L-SHADE: SHADE with linear population-size reduction.

    Tanabe, R., & Fukunaga, A. (2014). Improving the search performance of
    SHADE using linear population size reduction. *Proc. IEEE CEC*,
    1658-1665.

    As `SuccessHistoryAdaptiveDifferentialEvolution` but the
    population shrinks linearly toward ``min_pop`` by removing the worst
    individuals each epoch.

    Attributes:
        miu_f: initial memory value for ``F``.
        miu_cr: initial memory value for ``CR``.
        memory_size: number of memory slots ``H`` (default ``6`` per CEC 2014).
        p_best: top fraction treated as "pbest" (default ``0.11``).
        min_pop: smallest population size reached by the end (default ``4``).
        arc_rate: archive capacity multiplier ``r^arc`` (default ``2.6``).
        mem_f: success-history memory of ``F`` values (``memory_size`` slots).
        mem_cr: success-history memory of ``CR`` values (``-1.0`` marks terminal).
        mem_idx: cursor of the next memory slot to overwrite.
        archive: external archive of replaced parents for donor sampling.
        init_pop: population size at the first epoch, reduced linearly."""

    miu_f: cm.Argument[float, (0.0, 1.0), 0.5]
    miu_cr: cm.Argument[float, (0.0, 1.0), 0.5]
    memory_size: cm.Argument[int, (2, 100), 6]
    p_best: cm.Argument[float, (0.0, 1.0), 0.11]
    min_pop: cm.Argument[int, (4, 100), 4]
    arc_rate: cm.Argument[float, (0.0, 10.0), 2.6]

    mem_f: cm.Variable[np.ndarray]
    mem_cr: cm.Variable[np.ndarray]
    mem_idx: cm.Variable[int]
    archive: cm.Variable[np.ndarray]
    init_pop: cm.Variable[int]

    def initialize(self, ctx: Context) -> None:
        """Seed the population, the memory, the cursor, archive and ``mu``.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        h = int(self.memory_size)
        self.mem_f = np.full(h, float(self.miu_f), dtype=float)
        self.mem_cr = np.full(h, float(self.miu_cr), dtype=float)
        self.mem_idx = 0
        self.archive = np.empty((0, ctx.bounds.ndim), dtype=float)
        self.init_pop = pop.size

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one L-SHADE generation and shrink the population.

        Pipeline in order: one L-SHADE epoch (`shade_step` with Lehmer
        ``M_CR``, terminal sentinel ``-1.0``, midpoint repair, and distinct
        donors); compute the linearly decaying target size from
        ``ctx.target.nfe / ctx.target.max`` when a finite evaluation budget
        is set (falling back to ``(e + 1) / ctx.epochs`` otherwise); drop
        the worst rows until the population matches it; trim the external
        archive to ``round(arc_rate * pop.size)``.

        Args:
            e: current epoch index.
            ctx: run context."""
        mem_f, mem_cr, mem_idx, arch = self.shade_step(
            e,
            ctx,
            int(self.memory_size),
            float(self.p_best),
            cm.cast(self.mem_f, float),
            cm.cast(self.mem_cr, float),
            int(self.mem_idx),
            cm.cast(self.archive),
            arc_rate=float(self.arc_rate),
            lshade=True,
        )
        self.mem_f, self.mem_cr = mem_f, mem_cr
        self.mem_idx = mem_idx
        pop = cm.PopulationSwarm(ctx.buff)
        n0 = int(self.init_pop)
        max_nfe = ctx.target.max
        if math.isfinite(max_nfe) and max_nfe > 0:
            progress = min(1.0, ctx.target.nfe / max_nfe)
        else:
            progress = (e + 1) / ctx.epochs
        target = round(n0 - progress * (n0 - int(self.min_pop)))
        target = max(int(self.min_pop), min(pop.size, target))
        while pop.size > target:
            f = cm.cast(pop.F[: pop.size], float)
            self.remove_row(pop, int(cm.worst_index(f, ctx.sense)))
        max_arch = max(0, round(float(self.arc_rate) * pop.size))
        if arch.shape[0] > max_arch:
            if max_arch == 0:
                arch = np.empty((0, ctx.bounds.ndim), dtype=float)
            else:
                keep = np.sort(ctx.rng.choice(arch.shape[0], max_arch, replace=False))
                arch = arch[keep]
        self.archive = arch

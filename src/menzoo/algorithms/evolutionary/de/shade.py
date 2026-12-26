"""SuccessHistoryAdaptiveDifferentialEvolution"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.evolutionary.de.operators import (
    DifferentialEvolutionOperatorMixin,
)

__all__ = ["SuccessHistoryAdaptiveDifferentialEvolution"]


@cm.template
class SuccessHistoryAdaptiveDifferentialEvolution(DifferentialEvolutionOperatorMixin):
    """SHADE: success-history adaptive DE (current-to-pbest/1).

    Tanabe, R., & Fukunaga, A. (2013). Success-history based parameter
    adaptation for differential evolution. *Proc. IEEE CEC*, 71-78.

    Per-individual ``F``/``CR`` are drawn from Cauchy/Normal distributions
    centred on memory entries; the memories update with the Lehmer and
    arithmetic means of the winners, and replaced vectors join an archive.

    Attributes:
        miu_f: initial memory value for ``F``.
        miu_cr: initial memory value for ``CR``.
        memory_size: number of memory slots ``H``.
        p_best: top fraction treated as "pbest".
        mem_f: success-history memory of ``F`` values (``memory_size`` slots).
        mem_cr: success-history memory of ``CR`` values (``memory_size`` slots).
        mem_idx: cursor of the next memory slot to overwrite.
        archive: external archive of replaced parents for donor sampling."""

    miu_f: cm.Argument[float, (0.0, 1.0), 0.5]
    miu_cr: cm.Argument[float, (0.0, 1.0), 0.5]
    memory_size: cm.Argument[int, (2, 100), 100]
    p_best: cm.Argument[float, (0.0, 1.0), 0.2]

    mem_f: cm.Variable[np.ndarray]
    mem_cr: cm.Variable[np.ndarray]
    mem_idx: cm.Variable[int]
    archive: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the population, the memory, the slot cursor and the archive.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        h = int(self.memory_size)
        self.mem_f = np.full(h, float(self.miu_f), dtype=float)
        self.mem_cr = np.full(h, float(self.miu_cr), dtype=float)
        self.mem_idx = 0
        self.archive = np.empty((0, ctx.bounds.ndim), dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one SHADE generation and store the updated memories.

        The whole epoch is delegated to
        `shade_step`
          ; its returned
        memories, slot cursor and archive are written back.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        n = pop.size
        mem_f, mem_cr, mem_idx, arch = self.shade_step(
            e,
            ctx,
            int(self.memory_size),
            float(self.p_best),
            cm.cast(self.mem_f, float),
            cm.cast(self.mem_cr, float),
            int(self.mem_idx),
            cm.cast(self.archive),
            p_min=2.0 / n,
            p_max=float(self.p_best),
        )
        self.mem_f, self.mem_cr = mem_f, mem_cr
        self.mem_idx = mem_idx
        self.archive = arch

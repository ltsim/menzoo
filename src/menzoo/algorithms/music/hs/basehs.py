"""DevelopedHarmonySearch"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.music.hs.operators import HarmonySearchOperatorMixin

__all__ = ["DevelopedHarmonySearch"]


@cm.template
class DevelopedHarmonySearch(HarmonySearchOperatorMixin):
    """Developed harmony search with fret-width damping.

    The developed version of
    `HarmonySearch`: memory consideration
    follows the global best instead of a random memory member, pitch
    adjustment uses a decaying fret width ($fw = 0.0001 * span$,
    $fw_damp = 0.9995$), and memory merges with the new harmonies before
    truncation.

    Attributes:
        c_r: harmony memory considering rate.
        pa_r: pitch adjusting rate.
        dyn_fw: current fret width, damped by ``0.9995`` each epoch."""

    c_r: cm.Argument[float, (0.0, 1.0), 0.95]
    pa_r: cm.Argument[float, (0.0, 1.0), 0.05]

    dyn_fw: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the memory uniformly and set the initial fret width.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        low, high = self.bounds(ctx.bounds)
        self.dyn_fw = self.FRET_WIDTH_INIT * (high - low)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one developed harmony search generation.

        Pipeline: improvise around the global best with a damped fret
        width, clip, damp ``fw`` by ``0.9995``, score in a snapshot, merge
        the memory with the new harmonies and truncate.

        Args:
            e: current epoch index (the fret width carries the schedule).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = np.asarray(x[order[0]])

        low, high = self.bounds(bounds)
        take_memory = rng.random((n, ndim)) < self.c_r
        jitter = rng.standard_normal((n, ndim)) * cm.cast(self.dyn_fw)
        take_pitch = rng.random((n, ndim)) < self.pa_r
        fresh = rng.uniform(low, high, (n, ndim))
        guide = np.broadcast_to(gbest, (n, ndim)).copy()

        cand = self.improvise(guide, fresh, jitter, take_memory, take_pitch)
        cand = self.clip(cand, low, high)
        self.dyn_fw = cm.cast(self.dyn_fw) * self.FRET_DAMPING

        n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
        n_pop.compute << cand
        merged_x = np.vstack([x, np.asarray(n_pop.access[:n])[:, 1:]])
        merged_f = np.concatenate([cm.cast(pop.F[:n], float), cm.cast(n_pop.F, float)])
        pop.compute << self.top_n(merged_x, merged_f, n, ctx.sense)

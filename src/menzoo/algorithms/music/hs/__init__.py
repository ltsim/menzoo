"""Harmony search (HS) family.

Implements the harmony search of Geem et al. (2001) and a developed
variant. Each new harmony takes every dimension either from a member of
the harmony memory (memory consideration, probability ``c_r``) or from a
uniform random draw, then pitch-adjusts it (probability ``pa_r``). The
reference variant jitters adjusted genes by a fraction ``0.01·span`` of
the box, while the developed variant follows the global best and damps a
fret width ``fw`` by ``0.9995`` each epoch. Harmonies and memory merge
and truncate back to the memory size.

Model/metaphor
    Musicians improvise a new harmony by recalling pitches from memory
    and fine-tuning them, keeping only the harmonies that sound best.

Balance
    Memory consideration reuses good genes (exploitation) while fresh
    uniform draws and pitch adjustment supply variation (exploration);
    the developed variant's decaying fret width anneals the adjustment.

Operator inventory (family-specific):

* `improvise`
  — blend memory
  consideration, fresh draws and pitch adjustment (``@cm.vectorize``).
* `top_n`
  — keep the ``n`` best
  harmonies under ``sense`` (``@staticmethod``).
*``uniform``/``clip``/``bounds``— inherited seeding, bound repair
  and bound expansion from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Geem, Z. W., Kim, J. H., & Loganathan, G. V. (2001). A new heuristic
    optimization algorithm: harmony search. *Simulation*, 76(2), 60-68."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.music.hs.basehs import DevelopedHarmonySearch
from menzoo.algorithms.music.hs.operators import HarmonySearchOperatorMixin

__all__ = [
    "DevelopedHarmonySearch",
    "HarmonySearch",
    "HarmonySearchOperatorMixin",
]


@cm.template
class HarmonySearch(HarmonySearchOperatorMixin):
    """Harmony search.

    Geem, Z. W., Kim, J. H., & Loganathan, G. V. (2001). A new heuristic
    optimization algorithm: harmony search. *Simulation*, 76(2), 60-68.

    The reference variant: each dimension is taken from a random memory
    member (probability ``c_r``) or uniform random, then pitch-adjusted
    (probability ``pa_r``) by a Gaussian jitter of ``0.01`` times the box
    width; memory and harmonies merge and truncate.

    Attributes:
        c_r: harmony memory considering rate.
        pa_r: pitch adjusting rate."""

    c_r: cm.Argument[float, (0.0, 1.0), 0.9]
    pa_r: cm.Argument[float, (0.0, 1.0), 0.3]

    def initialize(self, ctx: Context) -> None:
        """Seed the harmony memory uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one harmony search generation.

        Pipeline: draw the memory member per gene, improvise with memory
        consideration and Gaussian pitch adjustment, clip, score in a
        snapshot, merge the memory with the new harmonies and truncate.

        Args:
            e: current epoch index (harmony search is epoch-independent).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)

        low, high = self.bounds(bounds)
        span = high - low
        member = rng.integers(0, n, (n, ndim))
        guide = x[member, np.arange(ndim)]
        take_memory = rng.random((n, ndim)) < self.c_r
        jitter = rng.standard_normal((n, ndim)) * self.PITCH_WIDTH * span
        take_pitch = rng.random((n, ndim)) < self.pa_r
        fresh = rng.uniform(low, high, (n, ndim))

        cand = self.improvise(guide, fresh, jitter, take_memory, take_pitch)
        cand = self.clip(cand, low, high)

        n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
        n_pop.compute << cand
        merged_x = np.vstack([x, np.asarray(n_pop.access[:n])[:, 1:]])
        merged_f = np.concatenate([cm.cast(pop.F[:n], float), cm.cast(n_pop.F, float)])
        pop.compute << self.top_n(merged_x, merged_f, n, ctx.sense)

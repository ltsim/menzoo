"""DevelopedMultiVerseOptimizer"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.physics.mvo.operators import (
    MultiVerseOptimizerOperatorMixin,
)

__all__ = ["DevelopedMultiVerseOptimizer"]


@cm.template
class DevelopedMultiVerseOptimizer(MultiVerseOptimizerOperatorMixin):
    """Developed multi-verse optimizer (mealpy ``DevMVO``).

    Mirjalili, S., Mirjalili, S. M., & Hatamlou, A. (2016). Multi-verse
    optimizer: a nature-inspired algorithm for global optimization.
    *Neural Computing and Applications*, 27(2), 495-513.

    Unlike
    `MultiVerseOptimizer`, the wormhole probability
    decays over time, white-hole companions are picked by roulette
    through`wormhole`, and non-tunnelled universes are reborn
    uniformly.

    Attributes:
        wep_min: final wormhole existence probability.
        wep_max: initial wormhole existence probability."""

    wep_min: cm.Argument[float, (0.0, 0.5), 0.2]
    wep_max: cm.Argument[float, (0.5, 3.0), 1.0]

    def initialize(self, ctx: Context) -> None:
        """Seed the universes uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one developed multi-verse generation.

        In order: sample the white-hole companions by roulette, take
        the`wormhole`blend for the tunnelling universes and a
        fresh uniform draw for the rest, then clip and greedily select.

        Args:
            e: current epoch index (drives ``WEP`` and ``TDR``).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = np.asarray(x[int(order[0])], dtype=float)

        wep = float(self.wep_max) - (e + 1) * (
            (float(self.wep_max) - float(self.wep_min)) / ctx.epochs
        )
        tdr = 1.0 - (e + 1) ** self.TDR_EXPONENT / ctx.epochs**self.TDR_EXPONENT
        white_idx = rng.choice(n, n, p=self.selection_weights(f, ctx.sense))
        use_worm = (rng.random(n) < wep)[:, None]
        white = np.asarray(x[white_idx], dtype=float)
        tunneled = self.wormhole(
            x,
            gbest,
            white,
            float(tdr),
            np.asarray(rng.standard_normal((n, ndim)), dtype=float),
            np.asarray(rng.random((n, ndim)), dtype=float),
        )
        fresh = rng.uniform(*self.bounds(bounds), (n, ndim))
        cand = np.where(np.broadcast_to(use_worm, (n, ndim)), tunneled, fresh)
        low, high = self.bounds(bounds)
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

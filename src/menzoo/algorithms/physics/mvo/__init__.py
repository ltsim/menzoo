"""Multi-verse optimizer (MVO) family.

**Model.** Each candidate is a universe with an inflation rate
(fitness); universes exchange objects through white/black holes and
tunnel through wormholes toward the best universe.

**Metaphor.** The multi-verse theory: white holes eject matter, black
holes absorb it, and wormholes carry travellers (with a randomised
distance rate) to better universes.

**Balance.** The wormhole existence probability ``WEP`` ramps up over
the run (exploitation) while the travelling-distance rate ``TDR``
decays; the combination shifts the search from random exchange to local
tunnelling.

**Operators.** `wormhole`
  (the
developed wormhole blend,``@cm.vectorize``),
`tunnel`
  (the per-dimension
exchange/tunnel,``@cm.vectorize``) and
`selection_weights`
  (roulette
weights that keep the legacy ``rng.choice`` sampling) plus the inherited
globals ``self.uniform``,``self.clip``,``self.greedy`` and
``self.bounds``.

**Reference.** Mirjalili, S., Mirjalili, S. M., & Hatamlou, A. (2016).
Multi-verse optimizer: a nature-inspired algorithm for global
optimization. *Neural Computing and Applications*, 27(2), 495-513."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.physics.mvo.basemvo import (
    DevelopedMultiVerseOptimizer,
)
from menzoo.algorithms.physics.mvo.operators import (
    MultiVerseOptimizerOperatorMixin,
)

__all__ = [
    "DevelopedMultiVerseOptimizer",
    "MultiVerseOptimizer",
    "MultiVerseOptimizerOperatorMixin",
]


@cm.template
class MultiVerseOptimizer(MultiVerseOptimizerOperatorMixin):
    """Multi-verse optimizer.

    Mirjalili, S., Mirjalili, S. M., & Hatamlou, A. (2016). Multi-verse
    optimizer: a nature-inspired algorithm for global optimization.
    *Neural Computing and Applications*, 27(2), 495-513.

    White/black-hole exchange uses normalized inflation rates;
    wormholes tunnel toward the best universe with an ascending
    existence probability, and the wormhole rate rises over the run.

    Attributes:
        wep_min: initial wormhole existence probability.
        wep_max: final wormhole existence probability."""

    wep_min: cm.Argument[float, (0.0, 0.5), 0.2]
    wep_max: cm.Argument[float, (0.5, 3.0), 1.0]

    def initialize(self, ctx: Context) -> None:
        """Seed the universes uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one multi-verse generation.

                In order: compute the normalized inflation rates, sample the
                per-dimension white-hole partners by roulette, take the
        `tunnel`step, then clip and greedily select.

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

        wep = float(self.wep_min) + (e + 1) * (
            (float(self.wep_max) - float(self.wep_min)) / ctx.epochs
        )
        tdr = 1.0 - (e + 1) ** self.TDR_EXPONENT / ctx.epochs**self.TDR_EXPONENT
        value = self.cost(f, ctx.sense)
        span = np.max(value) - np.min(value)
        if float(np.max(value)) > float(2**64 - 1) or span <= 0.0:
            ni = rng.uniform(0.0, 0.1, n)
        else:
            ni = np.clip((value - np.min(value)) / (span + 1e-12), 0.0, 1.0)
        w2 = rng.choice(n, (n, ndim), p=self.selection_weights(f, ctx.sense))
        white = np.asarray(x[w2, np.arange(ndim)], dtype=float)
        low, high = self.bounds(bounds)
        step = rng.uniform(
            np.broadcast_to(low, (n, ndim)), np.broadcast_to(high, (n, ndim))
        )
        cand = self.tunnel(
            x,
            np.asarray(white, dtype=float),
            gbest,
            float(tdr),
            np.asarray(step, dtype=float),
            (rng.random((n, ndim)) < ni[:, None]).astype(float),
            (rng.random((n, ndim)) < wep).astype(float),
            (rng.random((n, ndim)) < 0.5).astype(float),
        )
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

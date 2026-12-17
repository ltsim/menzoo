"""Flower pollination algorithm (FPA) family.

Flowers reproduce through two pollination modes. Global pollination (with
probability ``p_s``) follows Levy flights around the current best flower,
so a few flowers leap far away; local pollination instead recombines two
randomly chosen flowers via a random fraction of their difference, keeping
the search near the current patch. A $1 / sqrt(epoch)$ cooling factor
shrinks the global steps over the run, shifting the balance from
exploration to exploitation. Candidates replace their flowers greedily.

Balance
    Exploration is carried by the heavy-tailed Levy jumps and the cooling
    schedule that makes early leaps large; exploitation comes from local
    pollination and the greedy per-flower replacement.

Operator inventory (all vectorized):

* `pollination`
  — the
  global-versus-local pollination map (``@cm.vectorize``).
*``levy``/``clip``/``bounds``/``greedy``— inherited Levy steps,
  bound repair, bound expansion and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Yang, X.-S. (2012). Flower pollination algorithm for global
    optimization. *Unconventional Computation and Natural Computation*,
    LNCS 7445, 240-249."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.evolutionary.fpa.operators import (
    FlowerPollinationAlgorithmOperatorMixin,
)

__all__ = [
    "FlowerPollinationAlgorithm",
    "FlowerPollinationAlgorithmOperatorMixin",
]


@cm.template
class FlowerPollinationAlgorithm(FlowerPollinationAlgorithmOperatorMixin):
    """Flower pollination algorithm (FPA).

    Yang, X.-S. (2012). Flower pollination algorithm for global
    optimization. *Unconventional Computation and Natural Computation*,
    LNCS 7445, 240-249.

    The original variant: each flower switches between global pollination
    (probability ``p_s``) along a Levy flight scaled by ``levy_multiplier``
    and the $1 / sqrt(epoch)$ cooling factor, and local pollination of a
    random fraction of two random flowers' difference.

    Attributes:
        p_s: switch probability between global and local pollination.
        levy_multiplier: scale applied to the Levy step."""

    p_s: cm.Argument[float, (0.0, 1.0), 0.8]
    levy_multiplier: cm.Argument[float, (-10000.0, 10000.0), 0.1]

    def initialize(self, ctx: Context) -> None:
        """Seed the flowers uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one pollination epoch.

        Pipeline in order: pick the best flower; draw the per-flower global
        mode; draw and cool the Levy steps; draw the local difference; build
        the candidates with
        `pollination`
          ; clip
        them into the bounds; keep the greedy winners.

        Args:
            e: current epoch index (drives the cooling factor).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        best = x[int(cm.best_index(cm.cast(pop.F[:n]), ctx.sense))]
        go_global = np.asarray(rng.random(n) < float(self.p_s))
        levy = self.levy(rng, (n, ndim)) * float(self.levy_multiplier)
        levy = levy / np.sqrt(max(1, e + 1))
        eps = rng.random((n, 1))
        r1 = rng.integers(0, n, n)
        r2 = rng.integers(0, n, n)
        diff = eps * (x[r1] - x[r2])
        low, high = self.bounds(bounds)
        trial = self.clip(
            self.pollination(x, best, levy, diff, go_global[:, None]),
            low,
            high,
        )
        self.greedy(ctx.buff, pop, trial, ctx.sense)

"""Manta ray foraging optimization (MRFO) family.

Implements the manta ray foraging optimizer of Zhao et al. (2020). Three
foraging strategies are combined: *chain foraging*, where each ray follows
the ray ahead and the plankton (best) in a chain; *cyclone foraging*,
where rays spiral around the best; and *somersault foraging*, a pivoting
flip about the best. The chain weight ``alpha`` is drawn from a
log-normal-like magnitude and decays with time.

Model: population-based forager; the best solution and the preceding row
act as shared memory.

Metaphor: manta rays feed in chains and cyclones, and somersault to
concentrate plankton.

Balance: the log-magnitude ``alpha`` produces occasional large chain
steps (exploration); the cyclone and somersault updates exploit the best.

Operator inventory:

* `forage`
  — chain/cyclone
  blend plus somersault (``@cm.precompile``; it reads the previous row and
  branches on the per-row mode, so it is population-coupled rather than
  elementwise).
*``uniform``/``clip``/``greedy``— inherited seeding, bound repair
  and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Zhao, W., Zhang, Z., & Wang, L. (2020). Manta ray foraging
optimization: An effective bio-inspired optimizer for engineering
applications. *Engineering Applications of Artificial Intelligence*, 87,
103300."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.mrfo.operators import (
    MantaRayForagingOptimizationOperatorMixin,
)

__all__ = [
    "MantaRayForagingOptimization",
    "MantaRayForagingOptimizationOperatorMixin",
]


@cm.template
class MantaRayForagingOptimization(MantaRayForagingOptimizationOperatorMixin):
    """Manta ray foraging optimization.

    Zhao, W., Zhang, Z., & Wang, L. (2020). Manta ray foraging
    optimization: An effective bio-inspired optimizer for engineering
    applications. *Engineering Applications of Artificial Intelligence*,
    87, 103300.

    The reference variant: the chain weight ``alpha`` is derived from
    ``s_factor`` and a log-magnitude draw, and
    `forage`
      blends chain,
    cyclone and somersault per ray.

    Attributes:
        s_factor: chain-weight scale factor."""

    s_factor: cm.Argument[float, (0.5, 3.0), 2.0]

    def initialize(self, ctx: Context) -> None:
        """Seed the rays uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one manta ray foraging generation.

        Pipeline: draw the chain weight and the per-ray random matrix and
        strategy selector, apply
        `forage`
          , clip and
        keep the elitist winners.

        Args:
            e: current epoch index (drives the chain-weight decay).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = cm.cast(x[order[0]], float)
        t = e / ctx.epochs
        alpha = (
            self.CHAIN_SCALE
            * float(self.s_factor)
            * float(np.sqrt(abs(float(np.log(rng.random() + 1e-12)))))
            * (1.0 - t)
        )
        low, high = self.bounds(bounds)
        new_x = self.forage(
            x, best, rng.random((n, bounds.ndim)), float(alpha), rng.random(n)
        )
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

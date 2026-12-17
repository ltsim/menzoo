"""Sand cat swarm optimization (SCSO) family.

Implements the sand cat swarm optimization of Seyyedabbasi & Kiani (2023).
Sand cats hunt by hearing: each cat carries a hearing sensitivity ``rg``
that decays linearly from two to zero, which is the balance between the
wide desert search phase and the precise attack. When the ranging
coefficient ``|R| <= 1`` the cat pounces along a cosine path toward the
leading cat; otherwise it detours around a random peer.

Operator inventory:

* `pounce`
  — cosine attack on
  the best cat or peer detour (``@cm.precompile``, parallel over cats).
*``uniform``/``bounds``/``clip``/``greedy``— inherited seeding,
  bound expansion, bound repair and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Seyyedabbasi, A., & Kiani, F. (2023). Sand Cat swarm
optimization: A nature-inspired algorithm to solve global optimization
problems. *Engineering with Computers*, 39, 2627-2655."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.scso.operators import (
    SandCatSwarmOptimizationOperatorMixin,
)

__all__ = [
    "SandCatSwarmOptimization",
    "SandCatSwarmOptimizationOperatorMixin",
]


@cm.template
class SandCatSwarmOptimization(SandCatSwarmOptimizationOperatorMixin):
    """Sand cat swarm optimization.

    Seyyedabbasi, A., & Kiani, F. (2023). Sand Cat swarm optimization: A
    nature-inspired algorithm to solve global optimization problems.
    *Engineering with Computers*, 39, 2627-2655.

    The reference variant: the hearing sensitivity ``rg`` decays linearly
    from two to zero, and ``|R| <= 1`` switches each cat from the
    peer-detour search to the cosine attack led by`pounce`."""

    def initialize(self, ctx: Context) -> None:
        """Seed the cats uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one sand-cat generation: sample, pounce, clip, select.

                Samples the ranging coefficient and hearing draws, then calls
        `pounce`, repairs the bounds with ``clip`` and keeps winners
                through ``greedy``.

                Args:
                    e: current epoch index (drives the ``rg`` decay).
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        t = e / ctx.epochs
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = x[order[0]]
        rg = self.VISION_SCALE * (1.0 - t)
        r_small = rg * rng.random(n)
        r_big = 2.0 * rg * rng.random(n) - rg
        theta = rng.uniform(0.0, 2.0 * np.pi, n)
        peer = x[rng.integers(0, n, n)]
        u1 = rng.random((n, bounds.ndim))
        u2 = rng.random((n, bounds.ndim))
        low, high = self.bounds(bounds)
        new_x = self.pounce(x, best, peer, r_small, r_big, u1, u2, theta)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

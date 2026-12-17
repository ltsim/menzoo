"""DevelopedCoronavirusHerdImmunityOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.human.chio.operators import (
    CoronavirusHerdImmunityOptimizationOperatorMixin,
)

__all__ = ["DevelopedCoronavirusHerdImmunityOptimization"]


@cm.template
class DevelopedCoronavirusHerdImmunityOptimization(
    CoronavirusHerdImmunityOptimizationOperatorMixin
):
    """Coronavirus herd immunity optimization, developed variant (DevCHIO).

    Al-Betar, M. A., et al. (2021). Coronavirus herd immunity optimizer
    (CHIO). *Neural Computing and Applications*, 33, 5011-5042.

    As `CoronavirusHerdImmunityOptimization` but empty donor pools
    are reseeded so the update never stalls (mealpy DevCHIO).

    Attributes:
        brr: basic reproduction rate in ``[0, 1]``.
        max_age: infected lifetime before death/respawn.
        immunity: Per-individual immunity state (0, 1 or 2).
        age: Per-individual age counter updated each epoch."""

    brr: cm.Argument[float, (0.0, 1.0), 0.15]
    max_age: cm.Argument[int, (1, 200), 10]

    immunity: cm.Variable[np.ndarray]
    age: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the herd uniformly and assign initial immunity states.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.immunity = ctx.rng.integers(0, 3, pop.size)
        self.age = np.zeros(pop.size, dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one developed CHIO generation.

        Pipeline: pick donors with pool reseeding, apply social distancing,
        clip, then keep the improvers and advance immunity/age.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        imm = cm.cast(self.immunity, np.int64)
        age = cm.cast(self.age, float)
        donor, rate, corona, imm = self.pick_donors(
            rng, n, ndim, ctx.sense, float(self.brr), imm, x, f, True
        )
        new_x = self.spread(x, donor, rate)
        low, high = self.bounds(bounds)
        new_x = self.clip(new_x, low, high)
        self.immunity, self.age = self.select(
            ctx, pop, new_x, imm, age, int(self.max_age), corona
        )

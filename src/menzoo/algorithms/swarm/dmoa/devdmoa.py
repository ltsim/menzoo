"""DevelopedDwarfMongooseOptimizationAlgorithm"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.dmoa.operators import (
    DwarfMongooseOptimizationAlgorithmOperatorMixin,
)

__all__ = ["DevelopedDwarfMongooseOptimizationAlgorithm"]


@cm.template
class DevelopedDwarfMongooseOptimizationAlgorithm(
    DwarfMongooseOptimizationAlgorithmOperatorMixin
):
    """Developed Dwarf Mongoose Optimization Algorithm.

    Agbaje, M. B., et al. (2022). Dwarf mongoose optimization algorithm.
    *Computer Methods in Applied Mechanics and Engineering*, 392, 114570.

    Same foraging/scouting cycle as
    `DwarfMongooseOptimizationAlgorithm`, but babysitters cover
    the whole pack and the final movement is guided by the global best
    instead of the pack mean.

    Attributes:
        peep: vocalization coefficient.
        abandon_limit: stagnation trials before relocation.
        counter: per-agent stagnation counter passed to the cycle.
        tau: scalar sleeping-mound weight returned by the cycle."""

    peep: cm.Argument[float, (1.0, 10.0), 2.0]
    abandon_limit: cm.Argument[int, (1, 100), 10]

    counter: cm.Variable[np.ndarray]
    tau: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the pack and reset the stagnation counters.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.counter = np.zeros(pop.size, dtype=float)
        self.tau = np.zeros(1, dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one developed dwarf-mongoose generation.

        Args:
            e: current epoch index.
            ctx: run context."""
        cnt, tau = self.dmoa_cycle(
            e,
            ctx,
            float(self.peep),
            float(self.abandon_limit),
            cm.cast(self.counter, float),
            float(cm.cast(self.tau).ravel()[0]),
            best_guided=True,
            baby_range=0,
        )
        self.counter = cnt
        self.tau = np.array([tau], dtype=float)

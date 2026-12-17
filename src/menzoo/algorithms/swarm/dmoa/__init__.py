"""Dwarf Mongoose Optimization Algorithm (DMOA) family.

Implements the dwarf mongoose optimization algorithm of Agbaje et al.
(2022) and a developed variant. The mongoose metaphor: an alpha female
leads the pack foraging, the pack scouts around a sleeping mound, and
stagnated individuals are replaced by babysitters. The developed variant
lets babysitters cover the whole pack and guides the final movement by
the global best instead of the pack mean.

Operator inventory (all vectorized):

* `dmoa_forage`
  —
  vocalization-driven forage step (``@cm.precompile``, parallel).
* `dmoa_scout`
  —
  scout movement around the guide (``@cm.precompile``, parallel).
* `dmoa_cycle`
  —
  orchestration of one forage/scout/babysitter cycle.
*``roulette``/``greedy``/``clip``/``bounds``/``uniform``—
  inherited fitness-proportionate sampling, elitist selection, bound
  repair, box expansion and seeding from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Agbaje, M. B., et al. (2022). Dwarf mongoose optimization
algorithm. *Computer Methods in Applied Mechanics and Engineering*, 392,
114570."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.dmoa.devdmoa import (
    DevelopedDwarfMongooseOptimizationAlgorithm,
)
from menzoo.algorithms.swarm.dmoa.operators import (
    DwarfMongooseOptimizationAlgorithmOperatorMixin,
)

__all__ = [
    "DevelopedDwarfMongooseOptimizationAlgorithm",
    "DwarfMongooseOptimizationAlgorithm",
    "DwarfMongooseOptimizationAlgorithmOperatorMixin",
]


@cm.template
class DwarfMongooseOptimizationAlgorithm(
    DwarfMongooseOptimizationAlgorithmOperatorMixin
):
    """Dwarf Mongoose Optimization Algorithm.

    Agbaje, M. B., et al. (2022). Dwarf mongoose optimization algorithm.
    *Computer Methods in Applied Mechanics and Engineering*, 392, 114570.

    The reference variant: alpha-female-led foraging with vocalization
    coefficient ``peep``, sleeping-mound scouting, and babysitter
    reinitialization limited to the first ``n_baby_sitter`` agents after
    ``abandon_limit`` unsuccessful trials.

    Attributes:
        peep: vocalization coefficient.
        n_baby_sitter: prefix length of the baby-sitter group.
        abandon_limit: stagnation trials before relocation.
        counter: per-agent stagnation counter passed to the cycle.
        tau: scalar sleeping-mound weight returned by the cycle."""

    peep: cm.Argument[float, (1.0, 10.0), 2.0]
    n_baby_sitter: cm.Argument[int, (2, 10), 3]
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
        """Run one dwarf-mongoose generation.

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
            best_guided=False,
            baby_range=int(self.n_baby_sitter),
        )
        self.counter = cnt
        self.tau = np.array([tau], dtype=float)

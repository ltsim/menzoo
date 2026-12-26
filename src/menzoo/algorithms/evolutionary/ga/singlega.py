"""SinglePointMutationGeneticAlgorithm"""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.evolutionary.ga.operators import (
    SELECTION_DEFAULT,
    GeneticAlgorithmOperatorMixin,
)

__all__ = ["SinglePointMutationGeneticAlgorithm"]


@cm.template
class SinglePointMutationGeneticAlgorithm(GeneticAlgorithmOperatorMixin):
    """Single-point-crossover genetic algorithm (continuous genes).

    Holland, J. H. (1975); Goldberg, D. E. (1989); Michalewicz, Z. (1996).

    As `GeneticAlgorithm` but the crossover scheme is pinned to
    single-point: one interior cut point splices real-valued gene segments
    to yield two complementary offspring per pair.

    Attributes:
        pc: pair crossover probability.
        pm: per-gene mutation probability.
        selection: parent-selection scheme (``tournament`` default).
        k_way: tournament size (integer ``>= 1``, or fraction of the
            population when ``< 1``)."""

    pc: cm.Argument[float, (0.0, 1.0), 0.95]
    pm: cm.Argument[float, (0.0, 1.0), 0.025]
    selection: cm.Argument[str, SELECTION_DEFAULT]
    k_way: cm.Argument[float, (0.0, 1.0), 0.2]

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one single-point genetic generation.

        Pipeline in order: select parents, cross with a single cut, mutate
        the chosen genes; clip into the bounds; replace the population
        generationally.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        low, high = self.bounds(bounds)
        kids = self.children(
            rng,
            x,
            f,
            ctx.sense,
            ndim,
            high - low,
            float(self.pc),
            float(self.pm),
            str(self.selection),
            float(self.k_way),
            "one_point",
            n,
        )
        pop.compute << self.clip(kids, low, high)

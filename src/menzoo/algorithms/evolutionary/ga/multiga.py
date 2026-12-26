"""MultiPointMutationGeneticAlgorithm"""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.evolutionary.ga.operators import (
    SELECTION_DEFAULT,
    GeneticAlgorithmOperatorMixin,
)

__all__ = ["MultiPointMutationGeneticAlgorithm"]


@cm.template
class MultiPointMutationGeneticAlgorithm(GeneticAlgorithmOperatorMixin):
    """Multi-point-crossover genetic algorithm (continuous genes).

    De Jong, K. A. (1975); Goldberg, D. E. (1989); Michalewicz, Z. (1996).

    As `SinglePointMutationGeneticAlgorithm` but generalised to
    multi-point crossover; ``n_points`` controls how many interior cut points
    are drawn.

    Attributes:
        pc: pair crossover probability.
        pm: per-gene mutation probability.
        selection: parent-selection scheme (``tournament`` default).
        k_way: tournament size (integer ``>= 1``, or fraction of the
            population when ``< 1``).
        n_points: number of cut points."""

    pc: cm.Argument[float, (0.0, 1.0), 0.95]
    pm: cm.Argument[float, (0.0, 1.0), 0.025]
    selection: cm.Argument[str, SELECTION_DEFAULT]
    k_way: cm.Argument[float, (0.0, 1.0), 0.2]
    n_points: cm.Argument[int, (1, 10), 3]

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one multi-point genetic generation.

        Pipeline in order: select parents, cross with ``n_points`` cuts,
        mutate the chosen genes; clip into the bounds; replace the population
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
            "multi_points",
            n,
            int(self.n_points),
        )
        pop.compute << self.clip(kids, low, high)

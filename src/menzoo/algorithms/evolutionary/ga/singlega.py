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

    Holland, J. H. (1992). *Adaptation in Natural and Artificial Systems*.
    MIT Press.

    As `GeneticAlgorithm` but the crossover scheme is pinned to
    single-point: one cut point splices real-valued gene segments. The
    mutation probability defaults higher (``0.8``).

    Attributes:
        pc: row crossover probability.
        pm: per-gene mutation probability.
        selection: parent-selection scheme (``tournament`` default).
        k_way: tournament size as a fraction of the population."""

    pc: cm.Argument[float, (0.0, 1.0), 0.95]
    # REVIEW(cmenlab): pm is per gene, so 0.8 perturbs most genes (the other GA
    # REVIEW(cmenlab): classes use 0.025) -> confirm the intended default.
    pm: cm.Argument[float, (0.0, 1.0), 0.8]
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
        the chosen genes; clip into the bounds; keep the greedy winners.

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
        self.greedy(ctx.buff, pop, self.clip(kids, low, high), ctx.sense)

"""EliteSinglePointMutationGeneticAlgorithm"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.evolutionary.ga.operators import (
    SELECTION_DEFAULT,
    GeneticAlgorithmOperatorMixin,
)

__all__ = ["EliteSinglePointMutationGeneticAlgorithm"]


@cm.template
class EliteSinglePointMutationGeneticAlgorithm(GeneticAlgorithmOperatorMixin):
    """Elite-preserving single-point genetic algorithm.

    De Jong, K. A. (1975); Goldberg, D. E. (1989); Michalewicz, Z. (1996).

    The top ``elite_best`` fraction survives unchanged without re-evaluation;
    offspring replace the remaining slots unconditionally. Crossover is
    single-point.

    Attributes:
        pc: pair crossover probability.
        pm: per-gene mutation probability.
        selection: parent-selection scheme (``tournament`` default).
        k_way: tournament size (integer ``>= 1``, or fraction of the
            population when ``< 1``).
        elite_best: fraction of the population reserved for the elite."""

    pc: cm.Argument[float, (0.0, 1.0), 0.95]
    pm: cm.Argument[float, (0.0, 1.0), 0.025]
    selection: cm.Argument[str, SELECTION_DEFAULT]
    k_way: cm.Argument[float, (0.0, 1.0), 0.2]
    elite_best: cm.Argument[float, (0.0, 0.5), 0.1]

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one elite single-point generation.

        Pipeline in order: preserve the top ``elite_best`` fraction; select
        and breed children for the remaining slots; clip them; evaluate only
        the offspring; replace the non-elite slots unconditionally.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = np.argsort(f) if ctx.sense == "min" else np.argsort(-f)
        n_elite = int(float(self.elite_best) * n)
        elite = order[:n_elite]
        rest = np.setdiff1d(np.arange(n), elite)
        if rest.size == 0:
            return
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
            len(rest),
        )
        kids = self.clip(kids, low, high)
        n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
        idx = np.arange(len(rest))
        n_pop.compute[idx] << kids
        pop.assign[rest] << n_pop.access[idx]  # ty: ignore[invalid-argument-type]

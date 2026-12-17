"""EliteMultiPointMutationGeneticAlgorithm"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.evolutionary.ga.operators import (
    SELECTION_DEFAULT,
    GeneticAlgorithmOperatorMixin,
)

__all__ = ["EliteMultiPointMutationGeneticAlgorithm"]


@cm.template
class EliteMultiPointMutationGeneticAlgorithm(GeneticAlgorithmOperatorMixin):
    """Elite-preserving multi-point genetic algorithm.

    Holland, J. H. (1992). *Adaptation in Natural and Artificial Systems*.
    MIT Press.

    Same elitist replacement as
    `EliteSinglePointMutationGeneticAlgorithm` but offspring use
    multi-point crossover with ``n_points`` cut points.

    Attributes:
        pc: row crossover probability.
        pm: per-gene mutation probability.
        selection: parent-selection scheme (``tournament`` default).
        k_way: tournament size as a fraction of the population.
        n_points: number of cut points.
        elite_best: fraction of the pack reserved for the elite.
        elite_worst: fraction of the worst slots excluded from elite."""

    pc: cm.Argument[float, (0.0, 1.0), 0.95]
    # REVIEW(cmenlab): pm is per gene, so 0.8 perturbs most genes (the other GA
    # REVIEW(cmenlab): classes use 0.025) -> confirm the intended default.
    pm: cm.Argument[float, (0.0, 1.0), 0.8]
    selection: cm.Argument[str, SELECTION_DEFAULT]
    k_way: cm.Argument[float, (0.0, 1.0), 0.2]
    n_points: cm.Argument[int, (1, 10), 3]
    elite_best: cm.Argument[float, (0.0, 0.5), 0.1]
    # REVIEW(cmenlab): elite_worst is declared and documented but never read ->
    # REVIEW(cmenlab): implement or remove.
    elite_worst: cm.Argument[float, (0.0, 0.5), 0.3]

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one elite multi-point generation.

        Pipeline in order: freeze the top ``elite_best`` fraction; select
        and breed children for the remaining slots with multi-point
        crossover; clip them; score the elite-plus-children block; replace
        a non-elite parent only when a child beats it.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = np.argsort(f) if ctx.sense == "min" else np.argsort(-f)
        n_elite = max(1, int(float(self.elite_best) * n))
        elite = order[:n_elite]
        rest = np.setdiff1d(np.arange(n), elite)
        low, high = self.bounds(bounds)
        # REVIEW(cmenlab): n_points is never passed, so the argument has no effect
        # REVIEW(cmenlab): (tested: 1, 3 and 10 give identical results) -> pass
        # REVIEW(cmenlab): int(self.n_points).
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
            len(rest),
        )
        kids = self.clip(kids, low, high)
        n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
        n_pop.compute << np.vstack([x[elite], kids])
        cand_f = cm.cast(n_pop.F, float)
        win = cm.is_best((cand_f[n_elite:], f[rest]), ctx.sense)
        if win.size > 0:
            pop.assign[rest[win]] << n_pop.access[n_elite:][win]  # ty: ignore[invalid-argument-type]

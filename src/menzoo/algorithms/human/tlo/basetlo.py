"""ElitistTeachingLearningBasedOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.human.tlo.operators import (
    TeachingLearningBasedOptimizationOperatorMixin,
)

__all__ = ["ElitistTeachingLearningBasedOptimization"]


@cm.template
class ElitistTeachingLearningBasedOptimization(
    TeachingLearningBasedOptimizationOperatorMixin
):
    """Elitist teaching-learning-based optimization.

    Rao, R., & Patel, V. (2012). An elitist teaching-learning-based
    optimization algorithm for solving complex constrained optimization
    problems. *International Journal of Industrial Engineering
    Computations*, 3(4), 535-560.

    Teacher/learner phases with elite preservation and duplicate
    replacement.

    Attributes:
        elite_size: number of elites reinserted each epoch."""

    elite_size: cm.Argument[int, (1, 25), 4]

    def initialize(self, ctx: Context) -> None:
        """Seed the class uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one elitist teacher/learner generation.

        Pipeline: snapshot the elites, run the teacher/learner phases,
        reinsert the elites over the worst agents, then mutate duplicate
        solutions.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng = ctx.rng
        n = pop.size
        k = max(1, min(int(self.elite_size), n // 2))
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        elites = x[order[:k]].copy()
        low, high = self.bounds(ctx.bounds)
        self.teach_learn(
            pop, rng, ctx.bounds.ndim, low, high, ctx.sense, ctx.buff, x[order[0]]
        )
        # reinsert elites over the worst agents
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        full = x.copy()
        full[order[-k:]] = elites
        self.greedy(ctx.buff, pop, self.clip(full, low, high), ctx.sense)
        # mutate duplicate solutions
        x = cm.cast(pop.X[:n], float)
        _, uniq = np.unique(np.round(x, 10), axis=0, return_index=True)
        dup = np.setdiff1d(np.arange(n), uniq)
        if len(dup):
            # ``x`` is a view of ``pop.X``: write through compute so ``F`` follows
            pop.compute[dup] << rng.uniform(low, high, (len(dup), ctx.bounds.ndim))

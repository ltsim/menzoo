"""Teaching-learning-based optimization (TLO).

Implements the teaching-learning-based optimizer of Rao et al. (2011)
and its elite and improved variants. Each epoch has a teacher phase,
where learners move toward the teacher (the class best) offset by a
teaching factor times the class mean, and a learner phase, where
learners move toward or away from a random peer depending on who is
better. The improved variant runs several teachers, each guiding a team
with fitness-ratio teaching factors. The teacher pull is exploitation;
the learner peer interaction and team structure are exploration.

Operator inventory:

* `teacher_step`
  —
  the teacher-phase update (``@cm.vectorize``, pure elementwise math).
* `learner_step`
  —
  the learner-phase peer update (``@cm.vectorize``).
* `teach_learn`
  —
  the teacher-then-learner pipeline (``@staticmethod``, needs
``ctx.rng``).
*``greedy``/``clip``/``bounds``/``uniform``— inherited elitist
  selection, bound repair, bound expansion, and uniform seeding from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
---------
Rao, R. V., Savsani, V. J., & Vakharia, D. P. (2011). Teaching-learning
based optimization: a novel method for constrained mechanical design
optimization problems. *Computer-Aided Design*, 43(3), 303-315."""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.human.tlo.basetlo import (
    ElitistTeachingLearningBasedOptimization,
)
from menzoo.algorithms.human.tlo.improvedtlo import (
    ImprovedTeachingLearningBasedOptimization,
)
from menzoo.algorithms.human.tlo.operators import (
    TeachingLearningBasedOptimizationOperatorMixin,
)

__all__ = [
    "ElitistTeachingLearningBasedOptimization",
    "ImprovedTeachingLearningBasedOptimization",
    "TeachingLearningBasedOptimization",
    "TeachingLearningBasedOptimizationOperatorMixin",
]


@cm.template
class TeachingLearningBasedOptimization(TeachingLearningBasedOptimizationOperatorMixin):
    """Teaching-learning-based optimization.

    Rao, R. V., Savsani, V. J., & Vakharia, D. P. (2011).
    Teaching-learning-based optimization: a novel method for constrained
    mechanical design optimization problems. *Computer-Aided Design*,
    43(3), 303-315.

    Teacher phase around the class mean, learner phase between random
    peers."""

    def initialize(self, ctx: Context) -> None:
        """Seed the class uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one teacher/learner generation.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        low, high = self.bounds(ctx.bounds)
        self.teach_learn(
            pop, ctx.rng, ctx.bounds.ndim, low, high, ctx.sense, ctx.buff, x[order[0]]
        )

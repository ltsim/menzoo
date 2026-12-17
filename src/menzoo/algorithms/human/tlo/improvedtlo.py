"""ImprovedTeachingLearningBasedOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.human.tlo.operators import (
    TeachingLearningBasedOptimizationOperatorMixin,
)

__all__ = ["ImprovedTeachingLearningBasedOptimization"]


@cm.template
class ImprovedTeachingLearningBasedOptimization(
    TeachingLearningBasedOptimizationOperatorMixin
):
    """Improved teaching-learning-based optimization.

    Rao, R. V., & Patel, V. (2013). An improved teaching-learning-based
    optimization algorithm for solving unconstrained optimization
    problems. *Scientia Iranica*, 20(3), 710-720.

    Multiple teachers each guide a student team with fitness-ratio
    teaching factors.

    Attributes:
        n_teachers: number of teachers (teams).
        teams: Teacher team index assigned to each student."""

    n_teachers: cm.Argument[int, (2, 10), 5]

    teams: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the class and assign students to teacher teams.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        n = pop.size
        order = cm.cast(pop.sort[:n])
        t = max(2, min(int(self.n_teachers), max(2, n // 2)))
        per = max(1, (n - t) // t)
        team_id = np.full(n, -1, dtype=int)
        students = order[t : t + per * t]
        for g in range(t):
            team_id[students[g * per : (g + 1) * per]] = g
        team_id[order[:t]] = np.arange(t)
        self.teams = team_id

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one multi-teacher generation with an intra-team learner phase.

        Pipeline: each teacher guides its team with a fitness-ratio
        teaching factor and a peer-team step, then a learner phase runs
        inside each team with a random integer education factor.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        team_id = cm.cast(self.teams)
        if team_id.shape[0] != n:
            team_id = np.zeros(n, dtype=int)
        t = max(2, min(int(self.n_teachers), max(2, n // 2)))
        teachers = order[:t]
        new_x = x.copy()
        for g in range(t):
            members = np.where(team_id == g)[0]
            if len(members) == 0:
                continue
            teacher = x[teachers[g]]
            tf_vec = np.ones(len(members))
            value = self.cost(f, ctx.sense)
            if abs(float(value[teachers[g]])) > 1e-12:
                tf_vec = np.abs(value[members] / (value[teachers[g]] + 1e-12))
            mean_team = np.mean(x[members], axis=0)
            diff = rng.uniform(0.0, 1.0, (len(members), 1)) * (
                teacher - tf_vec[:, None] * mean_team
            )
            g2 = int(rng.integers(0, t))
            peer_team = x[teachers[g2]] if g2 != g else mean_team
            step2 = rng.uniform(0.0, 1.0, (len(members), 1)) * np.where(
                (f[teachers[g]] < f[teachers[g2]])
                if ctx.sense == "min"
                else (f[teachers[g]] > f[teachers[g2]]),
                peer_team - x[members],
                x[members] - peer_team,
            )
            new_x[members] = x[members] + diff + step2
        low, high = self.bounds(bounds)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
        # learner phase inside teams
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        team_id = cm.cast(self.teams)
        if team_id.shape[0] != n:
            team_id = np.zeros(n, dtype=int)
        new_x = x.copy()
        for g in range(t):
            members = np.where(team_id == g)[0]
            if len(members) < 2:
                continue
            ef = float(round(1 + rng.uniform()))
            for pos, i in enumerate(members):
                j = (
                    members[int(rng.integers(0, len(members)))]
                    if len(members) > 1
                    else i
                )
                if j == i:
                    j = members[(pos + 1) % len(members)]
                r = rng.uniform(0.0, 1.0, ndim)
                if (f[i] < f[j]) if ctx.sense == "min" else (f[i] > f[j]):
                    new_x[i] = (
                        x[i] + r * (x[i] - x[j]) + r * (x[teachers[g]] - ef * x[j])
                    )
                else:
                    new_x[i] = (
                        x[i] + r * (x[j] - x[i]) + r * (x[teachers[g]] - ef * x[i])
                    )
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

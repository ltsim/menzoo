"""Dragonfly Optimization (DO) family.

Implements the dragonfly algorithm of Mirjalili (2016). The dragonfly
metaphor: each dragonfly blends five neighbourhood behaviours — separation,
alignment, cohesion, food attraction and enemy distraction — within a
growing radius, while isolated dragonflies perform a Levy-flight random
walk. The balance shifts from static swarming to dynamic swarming as the
radius grows over the run.

Operator inventory (all vectorized):

* `do_step`
  — the five-factor
  position step (``@cm.precompile``; called per dragonfly with one row).
*``levy``/``greedy``/``clip``/``bounds``/``uniform``— inherited
  Mantegna step sampling, elitist selection, bound repair, box expansion
  and seeding from [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Mirjalili, S. (2016). Dragonfly algorithm: a new meta-heuristic
optimization technique. *Neural Computing and Applications*, 27,
1053-1073."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.do.operators import (
    DragonflyOptimizationOperatorMixin,
)

__all__ = [
    "DragonflyOptimization",
    "DragonflyOptimizationOperatorMixin",
]


@cm.template
class DragonflyOptimization(DragonflyOptimizationOperatorMixin):
    """Dragonfly Optimization.

    Mirjalili, S. (2016). Dragonfly algorithm: a new meta-heuristic
    optimization technique for solving single-objective, discrete, and
    multi-objective problems. *Neural Computing and Applications*, 27,
    1053-1073.

    The reference variant: the neighbourhood radius grows over the run;
    dragonflies with neighbours follow the five-factor step
    (`do_step`) while isolated ones jump with a Levy flight.

    Attributes:
        delta: step vector of every dragonfly, carried between epochs."""

    delta: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the swarm uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.delta = np.zeros((pop.size, ctx.bounds.ndim), dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one dragonfly generation.

        Args:
            e: current epoch index (drives the neighbourhood radius).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        low, high = self.bounds(bounds)
        span = high - low

        gbest = x[int(cm.best_index(f, ctx.sense))]
        gworst = x[int(cm.worst_index(f, ctx.sense))]
        r = span / self.RADIUS_START_DIVISOR + span * (
            self.RADIUS_GROWTH * e / ctx.epochs
        )
        w = self.INERTIA_MAX - e * (self.INERTIA_DECAY / ctx.epochs)
        my_c = max(
            self.COHESION_START
            - e * (self.COHESION_DECAY / (ctx.epochs / self.COHESION_HALF_RUN)),
            0.0,
        )
        s_, a_ = (
            self.BEHAVIOUR_SCALE * rng.random() * my_c,
            self.BEHAVIOUR_SCALE * rng.random() * my_c,
        )
        c_ = self.BEHAVIOUR_SCALE * rng.random() * my_c
        f_, e_ = self.BEHAVIOUR_SCALE * rng.random(), my_c
        delta_max = span / self.DELTA_MAX_DIVISOR

        delta = cm.cast(self.delta, float)
        new_x = x.copy()
        new_delta = np.zeros_like(x)
        for i in range(n):
            dist = np.abs(x - x[i])
            neigh = [j for j in range(n) if j != i and bool(np.all(dist[j] <= r))]
            if len(neigh) > 1:
                px = x[neigh]
                sep = np.sum(px - x[i], axis=0)
                ali = np.mean(delta[neigh], axis=0)
                coh = np.mean(px, axis=0) - x[i]
            else:
                sep = np.zeros(ndim)
                ali = np.zeros(ndim)
                coh = x[i] - x[i]
            food = (
                gbest - x[i]
                if bool(np.all(np.abs(x[i] - gbest) <= r))
                else np.zeros(ndim)
            )
            enemy = (
                gworst + x[i]
                if bool(np.all(np.abs(x[i] - gworst) <= r))
                else np.zeros(ndim)
            )
            if len(neigh) > 1 or bool(np.all(np.abs(x[i] - gbest) <= r)):
                step = self.do_step(
                    delta[i : i + 1],
                    sep[None, :],
                    ali[None, :],
                    coh[None, :],
                    food[None, :],
                    enemy[None, :],
                    np.array([w]),
                    np.array([s_]),
                    np.array([a_]),
                    np.array([c_]),
                    np.array([f_]),
                    np.array([e_]),
                )[0]
                step = np.clip(step, -delta_max, delta_max)
                new_delta[i] = step
                new_x[i] = x[i] + step
            else:
                jump = self.levy(rng, (ndim,), beta=self.LEVY_BETA) * x[i]
                new_delta[i] = np.zeros(ndim)
                new_x[i] = x[i] + jump
        self.delta = new_delta
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

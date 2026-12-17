"""African vultures optimization algorithm (AVOA) family.

Models the foraging of African vultures: a starving vulture explores widely,
a satiated one sieges the food, and individuals follow one of the two best
vultures in the flock. The metaphor is vulture scavenging behaviour; the
balance is the starvation rate ``F`` (computed from the epoch ratio and
random draws), which moves the flock from exploration to siege and Levy
rotation around the guides.

Operator inventory (all vectorized):

* `avoa_step`
  --
  siege flight versus Levy-rotated approach to a guide (``@cm.vectorize``,
  the phase is a per-row branch inside the elementwise kernel).
*``greedy``/``clip``/``levy``/``uniform``/``bounds``-- inherited
  elitist selection, bound repair, Levy steps, seeding and bound expansion
  from [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Abdollahzadeh, B., et al. (2021). African vultures optimization
algorithm: a new nature-inspired metaheuristic algorithm for global
optimization problems. *Computers & Industrial Engineering*, 158, 107408."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.avoa.operators import (
    AfricanVulturesOptimizationAlgorithmOperatorMixin,
)

__all__ = [
    "AfricanVulturesOptimizationAlgorithm",
    "AfricanVulturesOptimizationAlgorithmOperatorMixin",
]


@cm.template
class AfricanVulturesOptimizationAlgorithm(
    AfricanVulturesOptimizationAlgorithmOperatorMixin
):
    """African vultures optimization algorithm (AVOA).

    Abdollahzadeh, B., et al. (2021). African vultures optimization
    algorithm: a new nature-inspired metaheuristic algorithm for global
    optimization problems. *Computers & Industrial Engineering*, 158,
    107408. Starvation rate ``F`` drives exploration versus siege; vultures
    follow one of the two best guides selected by ``p1``.

    Attributes:
        p1: probability of following the best (versus second-best) guide.
        p2: reserved explorer-vs-siege threshold (kept for the API).
        p3: siege-phase selection probability.
        alpha: siege coefficient offset.
        beta: cosine term exponent in the coefficient.
        gamma: sine term exponent in the coefficient."""

    p1: cm.Argument[float, (0.0, 1.0), 0.6]
    p2: cm.Argument[float, (0.0, 1.0), 0.4]
    p3: cm.Argument[float, (0.0, 1.0), 0.6]
    alpha: cm.Argument[float, (0.0, 3.0), 0.8]
    beta: cm.Argument[float, (0.0, 3.0), 0.2]
    gamma: cm.Argument[float, (0.0, 3.0), 2.5]

    def initialize(self, ctx: Context) -> None:
        """Seed the flock uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one AVOA epoch: guides, starvation, siege/rotation.

        Pipeline: pick each vulture's guide among the two best, compute the
        starvation rate ``F`` and the coefficient, then take the siege or
        Levy-rotation step and greedily keep the winners.

        Args:
            e: current epoch index (drives the starvation rate).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        t = e / ctx.epochs
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best1, best2 = x[order[0]], x[order[1]] if n > 1 else x[order[0]]
        pick1 = rng.random(n) < float(self.p1)
        guides = np.where(pick1[:, None], best1, best2)
        hunger = (self.HUNGER_SCALE * rng.random(n) + 1.0) * (1.0 - t) + t
        hunger = hunger * (self.HUNGER_SCALE * rng.random(n) - 1.0)
        coef = (
            np.abs(
                np.sin(np.pi / 2.0 * t) ** float(self.gamma)
                + np.cos(np.pi / 2.0 * t) ** float(self.beta)
            )
            * rng.random(n)
            + float(self.alpha) * 0.1
        )
        levy = self.levy(rng, (n, ndim))
        siege = (rng.random(n) < float(self.p3)).astype(float)
        cand = self.avoa_step(
            x, guides, hunger[:, None], coef[:, None], levy, siege[:, None]
        )
        low, high = self.bounds(bounds)
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

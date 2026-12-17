"""Seagull optimization algorithm (SOA) family.

Implements the seagull optimization algorithm of Dhiman & Kumar (2019)
and its developed (mealpy ``DevSOA``) variant. Each generation seagulls
migrate with collision-avoidance drift $A = fc(1 - t)$ and then attack
the best seagull along a spiral. The reference variant replaces the whole
population; the developed variant scales the attack kick by a standard
normal draw and accepts greedily.

Model/metaphor
    Seagulls migrate in flocks while avoiding collisions, then dive at
    prey in a spiral when they find food.

Balance
    The linearly decaying ``A`` shrinks the migration drift from wide
    exploration toward local attack; the spiral exponent ``e^k`` makes
    attack steps occasionally long.

Operator inventory (family-specific):

* `attack`
  — spiral
  attack combining the scaled drift and the kick
  (``@cm.vectorize``).
*``clip``/``bounds``/``greedy``— inherited bound repair, bound
  expansion and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Dhiman, G., & Kumar, V. (2019). Seagull optimization algorithm.
    *Knowledge-Based Systems*, 165, 169-196."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.bio.soa.devsoa import (
    DevelopedSeagullOptimizationAlgorithm,
)
from menzoo.algorithms.bio.soa.operators import (
    SeagullOptimizationAlgorithmOperatorMixin,
)

__all__ = [
    "DevelopedSeagullOptimizationAlgorithm",
    "SeagullOptimizationAlgorithm",
    "SeagullOptimizationAlgorithmOperatorMixin",
]


@cm.template
class SeagullOptimizationAlgorithm(SeagullOptimizationAlgorithmOperatorMixin):
    """Seagull optimization algorithm.

    Dhiman, G., & Kumar, V. (2019). Seagull optimization algorithm.
    *Knowledge-Based Systems*, 165, 169-196.

    The reference variant: the attack kick is the tiled global-best
    position and the whole population is replaced each epoch.

    Attributes:
        fc: collision-avoidance frequency parameter."""

    fc: cm.Argument[float, (1.0, 10.0), 2.0]

    def initialize(self, ctx: Context) -> None:
        """Seed the seagulls uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one seagull generation (migrate, then attack).

        Pipeline: derive the decaying drift, sample the spiral, kick
        toward the best seagull, clip and replace the population.

        Args:
            e: current epoch index (drives the ``A`` schedule).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = cm.cast(x[order[0]], dtype=float)

        fc = float(self.fc)
        big_a = fc - fc * e / ctx.epochs
        bee = self.MIGRATION_GAIN * big_a * big_a * rng.random(n)
        disp = np.abs(big_a * x + (bee[:, None] * (gbest - x)))
        k = rng.uniform(0.0, self.SPIRAL_TURNS * np.pi, n)
        r = np.exp(k)
        spiral = r * np.cos(k) * r * np.sin(k) * (r * k)
        kick = np.tile(gbest, (n, 1))
        cand = self.attack(disp, spiral[:, None], kick)
        low, high = self.bounds(bounds)
        pop.compute << self.clip(cand, low, high)

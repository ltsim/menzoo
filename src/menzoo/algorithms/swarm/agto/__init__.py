"""Artificial gorilla troops optimizer (AGTO) family.

Models the social life of a gorilla troop: most members follow the
silverback (the troop's best solution), a few contest him for dominance, and
occasional migrants leave for unknown places to keep the troop from
stagnating. The metaphor is great-ape social hierarchy; the balance is the
migration probability ``p`` (exploration) against the following/contest
update around the silverback (exploitation).

Operator inventory (all vectorized):

* `agto_step`
  --
  per-gorilla follow-the-silverback versus contest update
  (``@cm.vectorize``, the phase is a per-row branch inside the elementwise
  kernel).
*``greedy``/``clip``/``uniform``/``bounds``-- inherited elitist
  selection, bound repair, seeding and bound expansion from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Abdollahzadeh, B., et al. (2021). Artificial gorilla troops
optimizer: a new nature-inspired metaheuristic algorithm for global
optimization problems. *International Journal of Intelligent Systems*,
36(9), 5887-5958."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.agto.operators import (
    ArtificialGorillaTroopsOptimizationOperatorMixin,
)

__all__ = [
    "ArtificialGorillaTroopsOptimization",
    "ArtificialGorillaTroopsOptimizationOperatorMixin",
]


@cm.template
class ArtificialGorillaTroopsOptimization(
    ArtificialGorillaTroopsOptimizationOperatorMixin
):
    """Artificial gorilla troops optimizer (AGTO).

    Abdollahzadeh, B., et al. (2021). Artificial gorilla troops optimizer:
    a new nature-inspired metaheuristic algorithm for global optimization
    problems. *International Journal of Intelligent Systems*, 36(9),
    5887-5958. Migration to unknown spots competes with following the
    silverback and contest competition.

    Attributes:
        p: per-gorilla migration probability.
        beta: migration step scaling factor.
        w: fraction of gorillas following the silverback
            (else contest)."""

    p: cm.Argument[float, (0.0, 1.0), 0.03]
    beta: cm.Argument[float, (0.0, 5.0), 3.0]
    w: cm.Argument[float, (0.0, 2.0), 0.8]

    def initialize(self, ctx: Context) -> None:
        """Seed the troop uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one AGTO epoch: troop update then random migration.

        Pipeline: form the following/contest candidates around the
        silverback with the oscillating coefficient ``C`` and the damping
        coefficient ``A``, relocate each migrating gorilla to a random spot
        scaled by ``beta``, then greedily keep the winners.

        Args:
            e: current epoch index (damps the coefficient ``A``).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        silverback = cm.cast(x[order[0]], float)
        low, high = self.bounds(bounds)

        coeff_c = np.cos(2.0 * np.pi * rng.random(n)) + 1.0
        coeff_l = coeff_c * (1.0 - e / ctx.epochs)
        coeff_h = rng.uniform(-coeff_l, coeff_l, n)
        mates = x[rng.integers(0, n, n)]
        use_follow = (rng.random(n) < float(self.w)).astype(float)
        cand = self.agto_step(
            x,
            silverback[None, :],
            mates,
            coeff_h[:, None],
            coeff_c[:, None],
            use_follow[:, None],
        )

        migrate = rng.random(n) < float(self.p)
        if np.any(migrate):
            rnd = rng.uniform(low, high, (int(np.sum(migrate)), ndim))
            b = float(self.beta)
            cand[migrate] = (rnd - x[migrate]) * rng.random() * b + x[migrate]
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

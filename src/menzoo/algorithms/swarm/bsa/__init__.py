"""Bird swarm algorithm (BSA) family.

Models the three behaviours of a bird flock: foraging (each bird remembers
its own and the flock's best food and shares it socially), vigilance (birds
move toward the centre of the flock, competing for position), and periodic
flight (the whole flock relocates to a new random region). The metaphor is
bird swarm social behaviour; the balance is the periodic-flight frequency and
the vigilance/foraging split, which alternate exploration and exploitation.

Operator inventory (all vectorized):

* `bsa_forage`
  -- the social foraging
  update (``@cm.vectorize``).
* `bsa_vigilance`
  -- the vigilance
  update around the flock mean (``@cm.vectorize``).
*``greedy``/``clip``/``uniform``/``bounds``-- inherited elitist
  selection, bound repair, seeding and bound expansion from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Meng, X.-B., et al. (2016). A new bio-inspired optimisation
algorithm: Bird Swarm Algorithm. *Journal of Experimental & Theoretical
Artificial Intelligence*, 28(4), 673-687."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.bsa.operators import (
    BirdSwarmAlgorithmOperatorMixin,
)

__all__ = [
    "BirdSwarmAlgorithm",
    "BirdSwarmAlgorithmOperatorMixin",
]


@cm.template
class BirdSwarmAlgorithm(BirdSwarmAlgorithmOperatorMixin):
    """Bird swarm algorithm (BSA).

    Meng, X.-B., et al. (2016). A new bio-inspired optimisation algorithm:
    Bird Swarm Algorithm. *Journal of Experimental & Theoretical Artificial
    Intelligence*, 28(4), 673-687. Foraging, vigilance and periodic flight
    behaviours.

    Attributes:
        flight_freq: epoch period between flock relocations.
        c1: cognitive foraging weight.
        c2: social foraging weight.
        a1: vigilance centre-attraction weight.
        a2: vigilance companion-attraction weight."""

    flight_freq: cm.Argument[int, (1, 50), 10]
    c1: cm.Argument[float, (0.0, 3.0), 1.5]
    c2: cm.Argument[float, (0.0, 3.0), 1.5]
    a1: cm.Argument[float, (0.0, 3.0), 1.0]
    a2: cm.Argument[float, (0.0, 3.0), 1.0]

    def initialize(self, ctx: Context) -> None:
        """Seed the flock uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one BSA epoch: flight, foraging or vigilance.

        Pipeline: every ``flight_freq`` epochs the flock relocates randomly;
        otherwise each bird randomly forages (sharing the best and a
        companion) or stands vigilant around the flock mean; the candidates
        are greedily accepted.

        Args:
            e: current epoch index (selects the behaviour branch).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = cm.cast(x[order[0]], float)
        mean = np.mean(x, axis=0)
        low, high = self.bounds(bounds)
        if e % max(int(self.flight_freq), 1) == 0:
            cand = rng.uniform(low, high, (n, ndim))
        elif rng.random() < self.BEHAVIOUR_COIN:
            mates = x[rng.integers(0, n, n)]
            r1 = rng.random(n)
            r2 = rng.random(n)
            cand = self.bsa_forage(
                x,
                best[None, :],
                mates,
                float(self.c1),
                float(self.c2),
                r1[:, None],
                r2[:, None],
            )
        else:
            mates = x[rng.integers(0, n, n)]
            rnd = rng.random(n)
            cand = self.bsa_vigilance(
                x,
                mean[None, :],
                mates,
                float(self.a1),
                float(self.a2),
                rnd[:, None],
            )
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

"""Coral reefs optimization (CRO) family.

The reef is the population: corals broadcast-spawn larvae through
multi-point crossover, brooders mutate, the larvae try to settle into random
reef slots (keeping a slot only when they are fitter than its current
occupant), the best corals bud asexually, and depredation reinitialises the
worst fraction. Reproduction scales with ``fb``/``fa``, while the mutation
``gain`` and the depredation probability decay over the run. The
opposition-based variant seeds the reef from opposite points and restarts
from opposites whenever the best fitness stalls.

Balance
    Exploration comes from broadcast spawning, the decaying mutation gain
    and depredation (which reinitialises the worst corals); exploitation
    comes from brooding, budding, and the trial-based settling that never
    lets a slot accept a worse larva.

Operator inventory (all vectorized):

* `mutate`
  — gated Gaussian
  mutation (``@cm.vectorize``).
* `spawn_larvae`
  — crossover
  pairs plus mutated brooders (``@staticmethod``, needs ``ctx.rng``).
* `settle_larvae`
  — trial-based
  settling (``@staticmethod``, needs ``ctx.rng``).
* `score_rows`
  — batched
  snapshot scoring (``@staticmethod``).
*``clip``/``oppose``/``bounds``/``uniform``— inherited bound
  repair, opposition, bound expansion and seeding from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Salcedo-Sanz, S., et al. (2014). The coral reefs optimization
    algorithm: A novel metaheuristic for efficiently solving optimization
    problems. *The Scientific World Journal*, 2014, 739768."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.evolutionary.cro.ocro import (
    OppositionBasedCoralReefsOptimization,
)
from menzoo.algorithms.evolutionary.cro.operators import (
    CoralReefsOptimizationOperatorMixin,
)

__all__ = [
    "CoralReefsOptimization",
    "CoralReefsOptimizationOperatorMixin",
    "OppositionBasedCoralReefsOptimization",
]


@cm.template
class CoralReefsOptimization(CoralReefsOptimizationOperatorMixin):
    """Coral reefs optimization (CRO).

    Salcedo-Sanz, S., et al. (2014). The coral reefs optimization
    algorithm: A novel metaheuristic for efficiently solving optimization
    problems. *The Scientific World Journal*, 2014, 739768.

    The reference variant: broadcast spawning and brooding produce larvae,
    which settle by trials into random slots; the best corals bud; and
    depredation reinitialises the worst fraction as ``pd`` ramps up and the
    mutation ``gain`` decays.

    Attributes:
        po: reserved for the paper's parameter (unused by this variant).
        fb: broadcast-spawner fraction.
        fa: brooder (budding) fraction.
        fd: depredation fraction.
        pd: final depredation probability.
        gcr: per-gene mutation probability.
        gamma_min: final mutation strength.
        gamma_max: initial mutation strength.
        n_trials: settling attempts per larva.
        gain: current mutation strength, decayed toward ``gamma_min``.
        dyn_pd: current depredation probability, ramped toward ``pd``."""

    po: cm.Argument[float, (0.0, 1.0), 0.4]
    fb: cm.Argument[float, (0.0, 1.0), 0.9]
    fa: cm.Argument[float, (0.0, 1.0), 0.1]
    fd: cm.Argument[float, (0.0, 1.0), 0.1]
    pd: cm.Argument[float, (0.0, 1.0), 0.5]
    gcr: cm.Argument[float, (0.0, 1.0), 0.1]
    gamma_min: cm.Argument[float, (0.0, 0.15), 0.02]
    gamma_max: cm.Argument[float, (0.15, 1.0), 0.2]
    n_trials: cm.Argument[int, (2, 50), 3]

    gain: cm.Variable[float]
    dyn_pd: cm.Variable[float]

    def initialize(self, ctx: Context) -> None:
        """Seed the reef and the reproduction schedules.

                Coral positions are uniform inside the bounds; the mutation
        ``gain`` starts at ``gamma_max`` and the dynamic depredation
                probability at zero.

                Args:
                    ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.gain = float(self.gamma_max)
        self.dyn_pd = 0.0

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one coral-reefs generation.

        Pipeline in order: spawn larvae (crossover plus brooding mutation)
        and settle them by trials; bud the best corals and settle those;
        depredate the worst fraction with probability ``dyn_pd``; advance
        the ``dyn_pd``/``gain`` schedules; write the improved reef back.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        low, high = self.bounds(bounds)
        span = high - low
        reef_x = cm.cast(pop.X[:n], float)
        reef_f = cm.cast(pop.F[:n], float)

        n_broadcast = int(n * float(self.fb))
        larvae = self.spawn_larvae(
            rng, reef_x, n_broadcast, float(self.gcr), float(self.gain), span
        )
        larvae = self.clip(larvae, low, high)
        larvae_f = self.score_rows(ctx.buff, larvae)
        improved = self.settle_larvae(
            rng, reef_x, reef_f, larvae, larvae_f, ctx.sense, int(self.n_trials)
        )

        n_bud = max(1, int(n * float(self.fa)))
        order = np.argsort(reef_f) if ctx.sense == "min" else np.argsort(-reef_f)
        buds = reef_x[order[:n_bud]]
        noise = rng.normal(0.0, 1.0, buds.shape) * (float(self.gain) * span)
        gate = np.asarray(rng.random(buds.shape) < float(self.gcr))
        buds = self.clip(self.mutate(buds, noise, gate), low, high)
        buds_f = self.score_rows(ctx.buff, buds)
        improved |= self.settle_larvae(
            rng, reef_x, reef_f, buds, buds_f, ctx.sense, int(self.n_trials)
        )

        if rng.random() < float(self.dyn_pd):
            n_dep = max(1, int(n * float(self.fd)))
            order = np.argsort(reef_f) if ctx.sense == "min" else np.argsort(-reef_f)
            reef_x[order[-n_dep:]] = rng.uniform(low, high, (n_dep, ndim))
            improved[order[-n_dep:]] = True

        alpha = self.SCHEDULE_RAMP * float(self.pd) / ctx.epochs
        if float(self.dyn_pd) <= float(self.pd):
            self.dyn_pd = float(self.dyn_pd) + alpha
        gama = (
            self.SCHEDULE_RAMP
            * (float(self.gamma_max) - float(self.gamma_min))
            / ctx.epochs
        )
        if float(self.gain) >= float(self.gamma_min):
            self.gain = float(self.gain) - gama

        if np.any(improved):
            pop.compute << self.clip(reef_x, low, high)

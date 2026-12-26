"""Bat algorithm (BA) family.

Models the echolocation of micro-bats: each bat flies with a velocity tuned
by a random frequency, emits pulses of increasing rate and decreasing
loudness as it homes in, and switches between global frequency-driven flight
and a local random walk around the best bat. The metaphor is bat
echolocation; the balance is the loudness/pulse-rate feedback, which tightens
the local search as bats approach prey.

Operator inventory (all vectorized):

* `ba_velocity`
  -- frequency-tuned velocity
  update toward the best bat (``@cm.vectorize``).
*``greedy``/``clip``/``uniform``/``bounds``-- inherited elitist
  selection, bound repair, seeding and bound expansion from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Yang, X.-S. (2010). A new metaheuristic bat-inspired algorithm.
In *Nature Inspired Cooperative Strategies for Optimization (NICSO)*,
65-74."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.ba.adaptiveba import AdaptiveBatAlgorithm
from menzoo.algorithms.swarm.ba.modifiedba import ModifiedBatAlgorithm
from menzoo.algorithms.swarm.ba.operators import BatAlgorithmOperatorMixin

__all__ = [
    "AdaptiveBatAlgorithm",
    "BatAlgorithm",
    "BatAlgorithmOperatorMixin",
    "ModifiedBatAlgorithm",
]


@cm.template
class BatAlgorithm(BatAlgorithmOperatorMixin):
    """Bat algorithm (BA).

    Yang, X.-S. (2010). A new metaheuristic bat-inspired algorithm. In
    *Nature Inspired Cooperative Strategies for Optimization (NICSO)*,
    65-74. Frequency-tuned flight with loudness/pulse-rate control.

    Attributes:
        loudness: initial loudness ``A`` per bat.
        pulse_rate: initial pulse emission rate ``r`` per bat.
        f_min: minimum pulse frequency.
        f_max: maximum pulse frequency.
        velocity: per-bat velocity vector updated by the frequency flight.
        loud: current loudness ``A`` per bat, decayed for improving bats.
        rate: current pulse rate ``r`` per bat, grown for improving bats."""

    loudness: cm.Argument[float, (0.0, 2.0), 0.5]
    pulse_rate: cm.Argument[float, (0.0, 1.0), 0.5]
    f_min: cm.Argument[float, (0.0, 5.0), 0.0]
    f_max: cm.Argument[float, (0.0, 10.0), 2.0]

    velocity: cm.Variable[np.ndarray]
    loud: cm.Variable[np.ndarray]
    rate: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the bats and reset velocity, loudness and pulse rate.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.velocity = np.zeros((pop.size, ctx.bounds.ndim), dtype=float)
        self.loud = np.full(pop.size, float(self.loudness), dtype=float)
        self.rate = np.full(pop.size, float(self.pulse_rate), dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one BA epoch: frequency flight, local walk, feedback.

        Pipeline: update velocities by a random frequency and fly, replace
        the walking bats with a local random walk around the best, then decay
        the winners' loudness by ``0.9`` and grow their pulse rate.

        Args:
            e: current epoch index (drives the pulse-rate feedback).
            ctx: run context."""
        vel = cm.cast(self.velocity, float)
        loud = cm.cast(self.loud, float)
        rate = cm.cast(self.rate, float)

        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = cm.cast(x[order[0]], float)
        low, high = self.bounds(bounds)
        freq = rng.uniform(float(self.f_min), float(self.f_max), n)
        vel = self.ba_velocity(vel, x, best[None, :], freq[:, None])
        cand = x + vel
        walk = rng.random(n) > rate
        if np.any(walk):
            span = (
                np.mean(loud)
                if np.mean(loud) > 0
                else float(np.mean(high - low)) * 0.01
            )
            cand[walk] = best + rng.uniform(-1.0, 1.0, (int(np.sum(walk)), ndim)) * span
        cand = self.clip(cand, low, high)
        before = cm.cast(pop.F[:n], float).copy()
        self.greedy(ctx.buff, pop, cand, ctx.sense)
        after = cm.cast(pop.F[:n], float)
        idx = cm.cast(cm.is_best((after, before), ctx.sense), int)
        improved = np.zeros(n, dtype=bool)
        improved[idx] = True
        loud = np.where(improved, loud * self.LOUDNESS_DECAY, loud)
        # Yang (2010), Eq. 6: the rate is rebuilt from r_0, not compounded
        grown = float(self.pulse_rate) * (1.0 - np.exp(-self.PULSE_GROWTH * (e + 1)))
        rate = np.where(improved, grown, rate)
        self.velocity, self.loud, self.rate = vel, loud, rate

"""AdaptiveBatAlgorithm"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.ba.operators import BatAlgorithmOperatorMixin

__all__ = ["AdaptiveBatAlgorithm"]


@cm.template
class AdaptiveBatAlgorithm(BatAlgorithmOperatorMixin):
    """Adaptive bat algorithm (ABA).

    Yang, X.-S. (2010). A new metaheuristic bat-inspired algorithm. Adaptive
    variant exposing the loudness decay ``alpha`` and the pulse-rate growth
    ``gamma`` as arguments instead of fixing them at ``0.9``.

    Attributes:
        loudness: initial loudness ``A`` per bat.
        pulse_rate: initial pulse emission rate ``r`` per bat.
        f_min: minimum pulse frequency.
        f_max: maximum pulse frequency.
        alpha: loudness decay factor for improving bats.
        gamma: pulse-rate growth factor for improving bats.
        velocity: per-bat velocity vector updated by the frequency flight.
        loud: current loudness ``A`` per bat, decayed for improving bats.
        rate: current pulse rate ``r`` per bat, grown for improving bats."""

    loudness: cm.Argument[float, (0.0, 2.0), 0.5]
    pulse_rate: cm.Argument[float, (0.0, 1.0), 0.5]
    f_min: cm.Argument[float, (0.0, 5.0), 0.0]
    f_max: cm.Argument[float, (0.0, 10.0), 2.0]
    alpha: cm.Argument[float, (0.5, 1.0), 0.9]
    gamma: cm.Argument[float, (0.01, 2.0), 0.9]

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
        """Run one adaptive BA epoch: frequency flight, walk, feedback.

        Pipeline: identical to
        `BatAlgorithm`, but the loudness decays
        by ``alpha`` and the pulse rate grows by ``gamma`` for improving bats.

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
        alpha = float(self.alpha)
        gamma = float(self.gamma)
        loud = np.where(improved, loud * alpha, loud)
        # Yang (2010), Eq. 6: the rate is rebuilt from r_0, not compounded
        grown = float(self.pulse_rate) * (1.0 - np.exp(-gamma * (e + 1)))
        rate = np.where(improved, grown, rate)
        self.velocity, self.loud, self.rate = vel, loud, rate

"""Marine predators algorithm (MPA) family.

Implements the marine predators algorithm of Faramarzi et al. (2020). The
search splits into three velocity-ratio regimes as ``t`` runs from 0 to 1:
in the first third predators move in a Brownian walk while prey move
slowly (Levy); in the middle third the population is halved, with Brownian
predators chasing Levy prey; in the final third predators switch to Levy
and prey to Brownian. An elite matrix (the best tiled across the
population) and the memory-based FADs effect (fish aggregating devices,
with a long-jump probability) complete the update.

Model: population-based predator-prey system with an elite memory.

Metaphor: ocean predators and prey adopt Brownian or Levy movement to
maximize encounter rate; FADs occasionally teleport foragers.

Balance: the phase schedule moves from broad Brownian exploration plus
Levy prey drift to concentrated Levy exploitation around the elite, with
the FADs term re-injecting diversity.

Operator inventory:

* `forage`
  — the memory-less
  predator move ``base + scale * step`` (``@cm.vectorize``; a pure
  elementwise blend of the base, the step and the per-gene scale).
*``uniform``/``clip``/``greedy``/``levy``— inherited seeding,
  bound repair, elitist selection and Mantegna Levy steps from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Faramarzi, A., Heidarinejad, M., Mirjalili, S., & Gandomi,
A. H. (2020). Marine Predators Algorithm: A nature-inspired
metaheuristic. *Expert Systems with Applications*, 152, 113377."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.mpa.operators import (
    MarinePredatorsAlgorithmOperatorMixin,
)

__all__ = [
    "MarinePredatorsAlgorithm",
    "MarinePredatorsAlgorithmOperatorMixin",
]


@cm.template
class MarinePredatorsAlgorithm(MarinePredatorsAlgorithmOperatorMixin):
    """Marine predators algorithm.

    Faramarzi, A., Heidarinejad, M., Mirjalili, S., & Gandomi, A. H.
    (2020). Marine Predators Algorithm: A nature-inspired metaheuristic.
    *Expert Systems with Applications*, 152, 113377.

    The reference variant: the three ``t``-ratio phases choose the
    Brownian/Levy steps and the base position, the memory effect is
    supplied by the elite matrix, and the FADs effect uses the ``fads``
    probability.

    Attributes:
        fads: FADs effect probability.
        p_param: predator step scale ``rq``."""

    fads: cm.Argument[float, (0.0, 1.0), 0.2]
    p_param: cm.Argument[float, (0.0, 1.0), 0.5]

    def initialize(self, ctx: Context) -> None:
        """Seed the predators uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one marine predators generation.

        Pipeline: pick the velocity-ratio phase, build the Brownian/Levy
        step and the base (self or elite), apply
        `forage`
          , then apply
        one of the two FADs effects, clip and keep the elitist winners.

        Args:
            e: current epoch index (drives the phase schedule).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = cm.cast(x[order[0]], float)
        elite = np.tile(best, (n, 1))
        t = e / ctx.epochs
        low, high = self.bounds(bounds)
        span = high - low
        cf = (1.0 - t) ** (self.CF_EXPONENT * t)
        rq = float(self.p_param)
        rb = rng.standard_normal((n, bounds.ndim))
        if t < self.PHASE_ONE_END:
            step = rb * (elite - rb * x)
            new_x = self.forage(x, step, rq * rng.random((n, bounds.ndim)))
        elif t < self.PHASE_TWO_END:
            lv = self.LEVY_STEP_SCALE * self.levy(rng, (n, bounds.ndim))
            half = n // 2
            step = np.empty_like(x)
            step[:half] = lv[:half] * (elite[:half] - lv[:half] * x[:half])
            rh = rng.standard_normal((n - half, bounds.ndim))
            step[half:] = rh * (rh * elite[half:] - x[half:])
            base = np.vstack([x[:half], elite[half:]])
            new_x = self.forage(base, step, rq * rng.random((n, bounds.ndim)))
            new_x[half:] = elite[half:] + rq * cf * step[half:]
        else:
            lv = self.LEVY_STEP_SCALE * self.levy(rng, (n, bounds.ndim))
            step = lv * (lv * elite - x)
            new_x = self.forage(elite, step, rq * cf * np.ones((n, bounds.ndim)))
        if rng.random() < float(self.fads):
            u = (rng.random((n, bounds.ndim)) < float(self.fads)).astype(float)
            new_x = new_x + cf * (low + rng.random((n, bounds.ndim)) * span) * u
        else:
            r = rng.random()
            r1 = rng.integers(0, n, n)
            r2 = rng.integers(0, n, n)
            new_x = new_x + (float(self.fads) * (1.0 - r) + r) * (x[r1] - x[r2])
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

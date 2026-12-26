"""Slime mould algorithm (SMA) family.

Implements the slime mould algorithm of Li et al. (2020) and its
developed (mealpy ``DevSMA``) variant. A fitness-derived weight ``W``
steers slime moulds through an oscillatory blend of the global best and
two random colony members; the oscillation bounds are driven by an
``arctanh`` schedule that widens exploration early and shrinks late.
With probability ``p_t`` a mould resamples uniformly instead.

Model/metaphor
    Slime moulds sense food gradients and adjust their protoplasmic
    oscillation frequency: strong feedback narrows the search, weak
    feedback lets them wander.

Balance
    The ``arctanh`` bound schedule and ``p_t`` re-sampling set the
    exploration/exploitation trade-off; the sign of ``W`` switches between
    attraction to and repulsion from the best.

Operator inventory (family-specific):

* `forage`
  — oscillatory forage
  blend or shrink (``@cm.vectorize``).
* `fitness_weights`
  — the ``W``
  tensor (``@staticmethod``).
* `schedules`
  — oscillation
  bounds ``(a, b)`` (``@staticmethod``).
*``clip``/``bounds``/``greedy``— inherited bound repair, bound
  expansion and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Li, S., Chen, H., Wang, M., Heidari, A. A., & Mirjalili, S. (2020).
    Slime mould algorithm. *Future Generation Computer Systems*, 111,
    300-323."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.bio.sma.basesma import DevelopedSlimeMouldAlgorithm
from menzoo.algorithms.bio.sma.operators import (
    SlimeMouldAlgorithmOperatorMixin,
)

__all__ = [
    "DevelopedSlimeMouldAlgorithm",
    "SlimeMouldAlgorithm",
    "SlimeMouldAlgorithmOperatorMixin",
]


@cm.template
class SlimeMouldAlgorithm(SlimeMouldAlgorithmOperatorMixin):
    """Slime mould algorithm.

    Li, S., Chen, H., Wang, M., Heidari, A. A., & Mirjalili, S. (2020).
    Slime mould algorithm. *Future Generation Computer Systems*, 111,
    300-323.

    The reference variant: a sequential per-mould loop resamples uniformly
    with probability ``p_t`` and otherwise draws fresh mates and
    coefficients per gene; the whole population is replaced each epoch.

    Attributes:
        p_t: per-mould uniform re-sampling probability.
        weights: fitness-derived weight tensor scaling the forage step."""

    p_t: cm.Argument[float, (0.0, 1.0), 0.03]

    weights: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the moulds and the weight tensor.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.weights = np.zeros((pop.size, ctx.bounds.ndim), dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one slime-mould generation.

        Pipeline: sort the colony, recompute the weights and oscillation
        bounds, then per mould resample or draw fresh mates before
        clipping and replacing the population.

        Args:
            e: current epoch index (drives the schedules).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        xs, fs = x[order], f[order]
        gb, gb_f = cm.cast(xs[0], dtype=float), float(fs[0])
        # weights come out by rank; hand each one back to the agent holding it
        weights = np.empty((n, ndim), dtype=float)
        weights[order] = self.fitness_weights(rng, n, ndim, fs, gb_f)
        self.weights = weights
        w = cm.cast(self.weights, float)
        a, b = self.schedules(e, ctx.epochs)

        low, high = self.bounds(bounds)
        cand = cm.cast(x, dtype=float).copy()
        for i in range(n):
            if rng.random() < float(self.p_t):
                cand[i] = rng.uniform(low, high)
                continue
            p = float(np.tanh(abs(f[i] - gb_f)))
            vb = cm.cast(rng.uniform(-a, a, ndim), dtype=float)
            vc = cm.cast(rng.uniform(-b, b, ndim), dtype=float)
            for j in range(ndim):
                a_id, b_id = rng.choice(
                    [k for k in range(n) if k != i], 2, replace=False
                )
                if rng.random() < p:
                    cand[i, j] = gb[j] + vb[j] * (
                        w[i, j] * x[int(a_id), j] - x[int(b_id), j]
                    )
                else:
                    cand[i, j] = vc[j] * cand[i, j]
        pop.compute << self.clip(cand, low, high)

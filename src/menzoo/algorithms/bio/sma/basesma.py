"""DevelopedSlimeMouldAlgorithm"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.bio.sma.operators import (
    SlimeMouldAlgorithmOperatorMixin,
)

__all__ = ["DevelopedSlimeMouldAlgorithm"]


@cm.template
class DevelopedSlimeMouldAlgorithm(SlimeMouldAlgorithmOperatorMixin):
    """Developed slime mould algorithm (mealpy ``DevSMA``).

    Li, S., Chen, H., Wang, M., Heidari, A. A., & Mirjalili, S. (2020).
    Slime mould algorithm. *Future Generation Computer Systems*, 111,
    300-323.

    Development variant: mates and coefficients are drawn population-wide
    and applied with a single vectorized forage kernel, followed by
    uniform re-sampling and greedy replacement.

    Attributes:
        p_t: per-mould uniform re-sampling probability.
        weights: fitness-derived weight tensor scaling the vectorized forage."""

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
        """Run one developed slime-mould generation.

        Pipeline: sort the colony, recompute weights and schedules, draw
        one random mate pair per mould, forage with the vectorized kernel,
        then re-sample and greedily replace.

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
        p = np.tanh(np.abs(f - gb_f))
        vb = cm.cast(rng.uniform(-a, a, (n, ndim)), dtype=float)
        vc = cm.cast(rng.uniform(-b, b, (n, ndim)), dtype=float)
        xa = np.empty_like(x)
        xb = np.empty_like(x)
        for i in range(n):
            a_id, b_id = rng.choice([k for k in range(n) if k != i], 2, replace=False)
            xa[i], xb[i] = x[int(a_id)], x[int(b_id)]
        pick = rng.random((n, ndim)) < p[:, None]
        cand = self.forage(x, gb, xa, xb, w, vb, vc, pick)
        fresh = rng.random(n) < float(self.p_t)
        cand[fresh] = rng.uniform(low, high, (int(np.sum(fresh)), ndim))
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

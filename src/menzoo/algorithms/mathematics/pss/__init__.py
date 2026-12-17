"""Pareto-like sequential sampling (PSS) family.

Implements the Pareto-like sequential sampling heuristic of Shaqfa &
Beyer (2021). New points are drawn around the current best solution
inside a shrinking prominent domain -- or over the full domain with
probability $1 - acceptance_rate$ -- and snapped to a fixed
step-size lattice. Whether the prominent-domain phase or the
full-domain phase is used depends on whether the previous epoch found an
improvement.

Operator inventory (all vectorized):

* `discretize`
  — snap
  each gene to its step-size lattice (``@cm.reduce``).
* `latin_hypercube`
  —
  Latin-hypercube samples without SciPy (``@staticmethod``).
*``clip``/``greedy``— inherited bound repair and elitist selection
  from [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

from typing import Final

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.mathematics.pss.operators import (
    ParetoLikeSequentialSamplingOperatorMixin,
)

_SAMPLING_DEFAULT: Final = "LHS"


__all__ = [
    "ParetoLikeSequentialSampling",
    "ParetoLikeSequentialSamplingOperatorMixin",
]


@cm.template
class ParetoLikeSequentialSampling(ParetoLikeSequentialSamplingOperatorMixin):
    """Pareto-like sequential sampling.

    Shaqfa, M., & Beyer, K. (2021). Pareto-like sequential sampling
    heuristic for global optimisation. *Soft Computing*, 25(14),
    9077-9096.

    Attributes:
        acceptance_rate: probability of sampling the prominent domain.
        sampling_method:``"LHS"``(default) or``"MC"`` uniform.
        new_solution: flag (``1.0`` improved, ``0.0`` not) choosing the phase."""

    acceptance_rate: cm.Argument[float, (0.0, 1.0), 0.9]
    sampling_method: cm.Argument[str, _SAMPLING_DEFAULT]

    new_solution: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the population on the lattice, using the chosen sampler.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng = ctx.rng
        n, ndim = pop.size, ctx.bounds.ndim
        low, high = self.bounds(ctx.bounds)
        if str(self.sampling_method) == "MC":
            u = rng.random((n, ndim))
        else:
            u = self.latin_hypercube(rng, n, ndim)
        steps = np.ones(ndim) * 10e-10
        cand = self.discretize(low + u * (high - low), steps)
        pop.compute << self.clip(cand, low, high)
        self.new_solution = np.array([1.0])

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one PSS generation.

        Args:
            e: current epoch index (shrinks the prominent domain).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = x[order[0]]
        low, high = self.bounds(bounds)
        steps = np.ones(ndim) * 10e-10

        if str(self.sampling_method) == "MC":
            u = rng.random((n, ndim))
        else:
            u = self.latin_hypercube(rng, n, ndim)
        pos = np.empty_like(x)
        for idx in range(n):
            for k in range(ndim):
                if float(cm.cast(self.new_solution)[0]) > 0.5:
                    dev = abs(
                        self.DEVIATION_FRACTION
                        * (1.0 - self.acceptance_rate)
                        * (high[k] - low[k])
                    )
                    dev = dev * (1.0 - e / ctx.epochs)
                else:
                    dev = rng.uniform(min(0.0, gbest[k]), max(0.0, gbest[k]))
                rlb = max(gbest[k] - dev, low[k])
                rub = min(rlb + 2.0 * dev, high[k])
                if rng.random() <= self.acceptance_rate:
                    pos[idx, k] = rlb + u[idx, k] * (rub - rlb)
                else:
                    pos[idx, k] = low[k] + u[idx, k] * (high[k] - low[k])
        cand = self.discretize(self.clip(pos, low, high), steps)

        cur_pop = cm.PopulationSwarm(ctx.buff)
        cur_f = cm.cast(cur_pop.F[:n], float)
        n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
        n_pop.compute << cand
        new_f = cm.cast(n_pop.F[:n], float)
        if ctx.sense == "min":
            improved = bool(np.min(new_f) < np.min(cur_f))
        else:
            improved = bool(np.max(new_f) > np.max(cur_f))
        self.new_solution = np.array([1.0 if improved else 0.0])
        # mealpy replaces the population outright; keep elitism via greedy.
        mask = cm.is_best((n_pop.F, cur_pop.F), ctx.sense)
        cur_pop.assign[mask] << n_pop.access[mask]  # ty: ignore[invalid-argument-type]

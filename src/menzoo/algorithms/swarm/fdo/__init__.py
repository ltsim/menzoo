"""Fitness Dependent Optimizer (FDO) family.

Implements the fitness dependent optimizer of Abdullah & Ahmed (2019).
The honeybee-swarming metaphor: each scout bee moves with a pace set by
its fitness weight relative to the best bee — strong scouts take
Levy-scaled steps, weak scouts shrink toward the best, and equal-fitness
scouts take signed distance steps. Failed moves retry with a
pace-corrected fallback and then a pure-Levy fallback, balancing directed
exploitation against heavy-tailed exploration.

Operator inventory (all vectorized):

* `fdo_pace`
  — the
  fitness-weight-regime pace selection (``@cm.precompile``, parallel).
* `fit_weight`
  — the
  relative fitness weight (plain helper).
*``levy``/``beats``/``clip``/``bounds``/``uniform``— inherited
  Mantegna step sampling, sense-aware comparison, bound repair, box
  expansion and seeding from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Abdullah, J. M., & Ahmed, T. (2019). Fitness dependent
optimizer: inspired by the bee swarming reproductive process. *IEEE
Access*, 7, 43473-43486."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.fdo.operators import (
    FitnessDependentOptimizerOperatorMixin,
)

__all__ = [
    "FitnessDependentOptimizer",
    "FitnessDependentOptimizerOperatorMixin",
]


@cm.template
class FitnessDependentOptimizer(FitnessDependentOptimizerOperatorMixin):
    """Fitness Dependent Optimizer.

    Abdullah, J. M., & Ahmed, T. (2019). Fitness dependent optimizer:
    inspired by the bee swarming reproductive process. *IEEE Access*, 7,
    43473-43486.

    The reference variant: each scout bee steps with a pace set by the
    fitness weight ``fw`` through`fdo_pace`; failed moves retry with
    pace-corrected and pure-Levy fallback strategies.

    Attributes:
        weight_factor: weight factor subtracted from the relative fitness weight.
        pace: per-scout pace displacement applied to the position."""

    weight_factor: cm.Argument[float, (0.0, 1.0), 0.1]

    pace: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the scouts and reset the pace memory.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.pace = np.zeros((pop.size, ctx.bounds.ndim), dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one FDO generation: pace step then two fallbacks.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        if self.pace.shape != (n, ndim):
            self.pace = np.zeros((n, ndim), dtype=float)
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        gbest = x[int(cm.best_index(f, ctx.sense))]
        fbest = float(f[int(cm.best_index(f, ctx.sense))])
        low, high = self.bounds(bounds)
        wf = float(self.weight_factor)

        fw = np.array(
            [self.fit_weight(fbest, float(f[i]), wf, ctx.sense) for i in range(n)]
        )
        mode = np.where(fw >= 1.0, 0.0, np.where(np.abs(fw) < 1e-12, 1.0, 2.0))
        fw = np.clip(fw, 0.0, 1.0)
        levy = self.levy(rng, (n, ndim), beta=self.LEVY_BETA) * self.LEVY_STEP_SCALE
        dist = np.repeat(gbest[None, :], n, axis=0) - x
        pace = self.fdo_pace(dist, x, levy, fw, mode)
        self.pace = pace

        for i in range(n):
            cand = self.clip((x[i] + pace[i])[None, :], low, high)
            s_pop = cm.PopulationSwarm(ctx.buff.snapshot)
            s_pop.compute[np.array([0])] << cand
            if self.beats(float(s_pop.F[0]), float(f[i]), ctx.sense):
                pop.assign[np.array([i])] << s_pop.access[np.array([0])]  # ty: ignore[invalid-argument-type]
                continue
            # Fallback 1: pace-corrected move toward the best.
            alt = cand[0] + (gbest - cand[0]) * fw[i] + pace[i]
            alt = self.clip(alt[None, :], low, high)
            s_pop = cm.PopulationSwarm(ctx.buff.snapshot)
            s_pop.compute[np.array([0])] << alt
            if self.beats(float(s_pop.F[0]), float(f[i]), ctx.sense):
                pop.assign[np.array([i])] << s_pop.access[np.array([0])]  # ty: ignore[invalid-argument-type]
                continue
            # Fallback 2: pure Levy-scaled jump.
            levy2 = self.levy(rng, (ndim,), beta=self.LEVY_BETA) * self.LEVY_STEP_SCALE
            alt2 = self.clip((x[i] + x[i] * levy2)[None, :], low, high)
            s_pop = cm.PopulationSwarm(ctx.buff.snapshot)
            s_pop.compute[np.array([0])] << alt2
            if self.beats(float(s_pop.F[0]), float(f[i]), ctx.sense):
                pop.assign[np.array([i])] << s_pop.access[np.array([0])]  # ty: ignore[invalid-argument-type]

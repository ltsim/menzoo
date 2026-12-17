"""Simulated annealing (SA) family.

**Model.** A single current solution is perturbed each epoch and either
accepted (when better or with the Metropolis probability) or rejected;
the reference variant keeps one temperature-decayed walker, the Gaussian
variant cools geometrically, and the swarm variant anneals a whole
population with per-row Metropolis acceptance.

**Metaphor.** Metallurgical annealing: a hot material is cooled slowly so
atoms settle into a low-energy (low-fitness) configuration instead of a
metastable one.

**Balance.** The temperature controls exploration: a high temperature
accepts most uphill moves (exploration) and cooling makes uphill moves
rare (exploitation); the swarm variant also damps its mutation step.

**Operators.** `mutate`
  (the
span-scaled, keep-masked mutation,``@cm.vectorize``) and
`accept_single`
  (the Metropolis
single-candidate rule,``@staticmethod``) plus the inherited globals
``self.uniform``,``self.clip`` and ``self.bounds``.

**Reference.** Kirkpatrick, S., Gelatt, C. D., & Vecchi, M. P. (1983).
Optimization by simulated annealing. *Science*, 220(4598), 671-680."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.physics.sa.gaussiansa import (
    GaussianSimulatedAnnealing,
)
from menzoo.algorithms.physics.sa.operators import (
    SimulatedAnnealingOperatorMixin,
)
from menzoo.algorithms.physics.sa.swarmsa import SwarmSimulatedAnnealing

__all__ = [
    "GaussianSimulatedAnnealing",
    "SimulatedAnnealing",
    "SimulatedAnnealingOperatorMixin",
    "SwarmSimulatedAnnealing",
]


@cm.template
class SimulatedAnnealing(SimulatedAnnealingOperatorMixin):
    """Simulated annealing.

    Kirkpatrick, S., Gelatt, C. D., & Vecchi, M. P. (1983). Optimization
    by simulated annealing. *Science*, 220(4598), 671-680.

    A single current solution is perturbed with the absolute micro-step
    ``step_size`` and accepted via the Metropolis criterion at
    temperature $temp_init / (e + 1)$.

    Attributes:
        temp_init: initial temperature.
        step_size: absolute Gaussian micro-step scale.
        cur_x: Current walker position.
        cur_f: Current walker fitness."""

    temp_init: cm.Argument[float, (1.0, 10000.0), 100.0]
    step_size: cm.Argument[float, (-100.0, 100.0), 0.1]

    cur_x: cm.Variable[np.ndarray]
    cur_f: cm.Variable[float]

    def initialize(self, ctx: Context) -> None:
        """Seed the population and reset the single current solution.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.cur_x = cm.cast(pop.X[:1], float).reshape(-1).copy()
        self.cur_f = float("nan")

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one simulated-annealing epoch.

        In order: perturb the current solution by an absolute Gaussian
        micro-step, clip it, apply the Metropolis rule
        (`accept_single`), then publish the walker alongside the
        retained best into the population.

        Args:
            e: current epoch index (drives the temperature).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        low, high = self.bounds(bounds)
        cur = cm.cast(self.cur_x, float).reshape(ndim).copy()
        if cur.shape != (ndim,):
            cur = cm.cast(pop.X[:n], float)[0].copy()
        cur_f = float(self.cur_f)
        if not np.isfinite(cur_f):
            cur_f = float(cm.cast(pop.F[:n], float)[0])
        temp = float(self.temp_init) / (e + 1)
        cand = self.clip(
            (cur + rng.standard_normal(ndim) * float(self.step_size)).reshape(1, ndim),
            low,
            high,
        )
        accepted, cur_f = self.accept_single(
            ctx.buff, cand, cur_f, temp, ctx.sense, rng
        )
        if accepted is not None:
            cur = np.asarray(accepted, dtype=float).reshape(ndim)
        self.cur_x, self.cur_f = cur, cur_f
        order = cm.cast(pop.sort[:n])
        n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
        n_pop.compute[np.array([0])] << self.clip(cur[None, :], low, high)
        rows = np.tile(np.array(n_pop.access[0]), (n, 1))
        rows[0] = np.array(pop.access[int(order[0])])
        mask = cm.is_best((rows[:, 0], pop.F[:n]), ctx.sense)
        pop.assign[mask] << rows[mask]  # ty: ignore[invalid-argument-type]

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
    ``step_size`` and accepted via the Metropolis criterion under
    geometric cooling ``T_{e+1} = cooling_rate * T_e``. Runs ``L_k = 1``
    Markov step per epoch under ``cmenpy``'s epoch loop.

    Attributes:
        temp_init: initial temperature.
        cooling_rate: geometric cooling factor per epoch.
        step_size: absolute Gaussian micro-step scale.
        cur_x: Current walker position.
        cur_f: Current walker fitness.
        temp: Current temperature."""

    temp_init: cm.Argument[float, (1.0, 10000.0), 100.0]
    cooling_rate: cm.Argument[float, (1e-4, 0.9999), 0.99]
    step_size: cm.Argument[float, (1e-6, 100.0), 0.1]

    cur_x: cm.Variable[np.ndarray]
    cur_f: cm.Variable[float]
    temp: cm.Variable[float]

    def initialize(self, ctx: Context) -> None:
        """Seed the population and initialize the walker from the best valid row.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        f_vals = cm.cast(pop.F[: pop.size], float)
        worst = np.inf if ctx.sense == "min" else -np.inf
        f_key = np.where(np.isfinite(f_vals), f_vals, worst)
        best_idx = int(cm.best_index(f_key, ctx.sense))
        self.cur_x = cm.cast(pop.X[: pop.size], float)[best_idx].copy()
        self.cur_f = float(f_vals[best_idx])
        self.temp = float(self.temp_init)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one simulated-annealing epoch (``L_k = 1`` Markov step).

        In order: perturb the current solution by an absolute Gaussian
        micro-step, clip it, apply the Metropolis rule
        (`accept_single`), cool the temperature geometrically, and if
        accepted, replace the worst member of the population when the
        new row improves on it (1 NFE per epoch).

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        low, high = self.bounds(bounds)
        raw = np.asarray(self.cur_x, dtype=float)
        cur_f = float(self.cur_f)
        if raw.size == ndim:
            cur = raw.reshape(ndim).copy()
        else:
            cur = cm.cast(pop.X[:n], float)[0].copy()
            cur_f = float(cm.cast(pop.F[:n], float)[0])
        if not np.isfinite(cur_f):
            cur_f = float(cm.cast(pop.F[:n], float)[0])
        temp = float(self.temp)
        if not np.isfinite(temp):
            temp = float(self.temp_init)
        cand = self.clip(
            (cur + rng.standard_normal(ndim) * float(self.step_size)).reshape(1, ndim),
            low,
            high,
        )
        accepted, cur_f, accepted_row = self.accept_single(
            ctx.buff, cand, cur_f, temp, ctx.sense, rng
        )
        if accepted is not None:
            cur = np.asarray(accepted, dtype=float).reshape(ndim)
        self.cur_x, self.cur_f = cur, cur_f
        self.temp = temp * float(self.cooling_rate)
        if accepted_row is not None:
            f_pop = cm.cast(pop.F[:n], float)
            worst = np.inf if ctx.sense == "min" else -np.inf
            f_key = np.where(np.isfinite(f_pop), f_pop, worst)
            worst_idx = int(np.argmax(self.cost(f_key, ctx.sense)))
            if not np.isfinite(f_pop[worst_idx]) or float(
                self.cost(np.array([cur_f]), ctx.sense)[0]
            ) < float(self.cost(np.array([f_pop[worst_idx]]), ctx.sense)[0]):
                pop.assign[worst_idx] << accepted_row

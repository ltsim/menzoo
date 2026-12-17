"""GaussianSimulatedAnnealing"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.physics.sa.operators import (
    SimulatedAnnealingOperatorMixin,
)

__all__ = ["GaussianSimulatedAnnealing"]


@cm.template
class GaussianSimulatedAnnealing(SimulatedAnnealingOperatorMixin):
    """Gaussian simulated annealing (mealpy developed variant).

    Kirkpatrick, S., Gelatt, C. D., & Vecchi, M. P. (1983). Optimization
    by simulated annealing. *Science*, 220(4598), 671-680 (Gaussian
    variant, as in mealpy ``GaussianSA``).

    A single current solution is perturbed with a Gaussian step of width
    ``scale`` and accepted via the Metropolis criterion; the temperature
    cools geometrically by ``cooling_rate`` each epoch.

    Attributes:
        temp_init: initial temperature.
        cooling_rate: geometric cooling factor per epoch.
        scale: Gaussian step width.
        cur_x: Current walker position.
        cur_f: Current walker fitness.
        temp: Current temperature."""

    temp_init: cm.Argument[float, (1.0, 10000.0), 100.0]
    cooling_rate: cm.Argument[float, (0.0, 1.0), 0.99]
    scale: cm.Argument[float, (0.0, 100.0), 0.1]

    cur_x: cm.Variable[np.ndarray]
    cur_f: cm.Variable[float]
    temp: cm.Variable[float]

    def initialize(self, ctx: Context) -> None:
        """Seed the population and reset the current solution and temperature.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.cur_x = cm.cast(pop.X[:1], float).reshape(-1).copy()
        self.cur_f = float("nan")
        self.temp = float(self.temp_init)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one Gaussian simulated-annealing epoch.

        In order: perturb the current solution by a Gaussian step of
        width ``scale``, clip it, apply the Metropolis rule
        (`accept_single`), cool the temperature geometrically, then
        publish the walker alongside the retained best.

        Args:
            e: current epoch index.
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
        temp = float(self.temp)
        cand = self.clip(
            (cur + rng.normal(scale=float(self.scale), size=ndim)).reshape(1, ndim),
            low,
            high,
        )
        accepted, cur_f = self.accept_single(
            ctx.buff, cand, cur_f, temp, ctx.sense, rng
        )
        if accepted is not None:
            cur = np.asarray(accepted, dtype=float).reshape(ndim)
        self.cur_x, self.cur_f = cur, cur_f
        self.temp = temp * float(self.cooling_rate)
        order = cm.cast(pop.sort[:n])
        n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
        n_pop.compute[np.array([0])] << self.clip(cur[None, :], low, high)
        rows = np.tile(np.array(n_pop.access[0]), (n, 1))
        rows[0] = np.array(pop.access[int(order[0])])
        mask = cm.is_best((rows[:, 0], pop.F[:n]), ctx.sense)
        pop.assign[mask] << rows[mask]  # ty: ignore[invalid-argument-type]

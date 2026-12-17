"""SwarmSimulatedAnnealing"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.physics.sa.operators import (
    SimulatedAnnealingOperatorMixin,
)

__all__ = ["SwarmSimulatedAnnealing"]


@cm.template
class SwarmSimulatedAnnealing(SimulatedAnnealingOperatorMixin):
    """Swarm simulated annealing (mealpy developed variant).

    Van Laarhoven, P. J., & Aarts, E. H. (1987). Simulated annealing:
    theory and applications. Springer.

    The whole population mutates each sub-iteration through
    `mutate`with per-row Metropolis acceptance; the temperature
    and the mutation step size decay geometrically over the run.

    Attributes:
        max_sub_iter: annealing sub-iterations per epoch.
        t0: initial temperature.
        t1: final temperature.
        move_count: mutation moves per sub-iteration.
        mutation_rate: per-gene keep probability.
        mutation_step_size: initial mutation step size.
        mutation_step_size_damp: per-epoch step-size damping.
        dyn_t: Current annealing temperature (decayed per epoch).
        dyn_sigma: Current mutation step size (damped per epoch)."""

    max_sub_iter: cm.Argument[int, (1, 100000), 5]
    t0: cm.Argument[int, (500, 2000), 1000]
    t1: cm.Argument[int, (1, 100), 1]
    move_count: cm.Argument[int, (2, 50), 5]
    mutation_rate: cm.Argument[float, (0.0, 1.0), 0.1]
    mutation_step_size: cm.Argument[float, (0.0, 1.0), 0.1]
    mutation_step_size_damp: cm.Argument[float, (0.0, 1.0), 0.99]

    dyn_t: cm.Variable[float]
    dyn_sigma: cm.Variable[float]

    def initialize(self, ctx: Context) -> None:
        """Seed the population and reset the temperature and step size.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.dyn_t = float(self.t0)
        self.dyn_sigma = float(self.mutation_step_size)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one swarm simulated-annealing epoch.

        In order: repeat ``max_sub_iter`` outer and ``move_count`` inner
        steps, each applying the`mutate` step with per-row
        Metropolis acceptance, then damp the temperature and the mutation
        step size.

        Args:
            e: current epoch index (drives the per-epoch damping).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        low, high = self.bounds(bounds)
        t_damp = (float(self.t1) / float(self.t0)) ** (1.0 / ctx.epochs)
        for _ in range(int(self.max_sub_iter)):
            for _ in range(int(self.move_count)):
                x = cm.cast(pop.X[:n], float)
                f = cm.cast(pop.F[:n], float)
                mut = self.mutate(
                    x,
                    np.asarray(rng.uniform(low, high, (n, ndim)), dtype=float),
                    float(self.dyn_sigma),
                    float(self.mutation_rate),
                    np.asarray(rng.random((n, ndim)), dtype=float),
                )
                mut = self.clip(mut, low, high)
                n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
                n_pop.compute << mut
                nf = cm.cast(n_pop.F[:n], float)
                better = np.zeros(n, dtype=bool)
                better[cm.cast(cm.is_best((nf, f), ctx.sense), int)] = True
                prob = np.exp(-np.abs(nf - f) / max(float(self.dyn_t), 1e-12))
                accept = better | (rng.random(n) <= prob)
                pop.assign[accept] << n_pop.access[accept]
        self.dyn_t = float(self.dyn_t) * float(t_damp)
        self.dyn_sigma = float(self.dyn_sigma) * float(self.mutation_step_size_damp)

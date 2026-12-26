"""SwarmSimulatedAnnealing"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context
from numpy.typing import NDArray

from menzoo.algorithms.physics.sa.operators import (
    SimulatedAnnealingOperatorMixin,
)

__all__ = ["SwarmSimulatedAnnealing"]


@cm.template
class SwarmSimulatedAnnealing(SimulatedAnnealingOperatorMixin):
    """Swarm simulated annealing (population-based SA variant).

    Population-based simulated annealing variant inspired by mealpy
    ``SwarmSA`` and Yarpiz's multi-move SA (rather than Van Laarhoven
    & Aarts 1987 single-trajectory SA).

    Each epoch runs ``max_sub_iter`` sub-iterations. Within each
    sub-iteration, ``move_count`` neighbor batches are generated via
    symmetric zero-centered, span-scaled `mutate` proposals; the best
    neighbor per row is kept and accepted or rejected once via the
    Metropolis criterion. Temperature and mutation step size decay
    geometrically over the run, while the global best across all
    sub-iterations is preserved elitistically at the end of the epoch.

    Attributes:
        max_sub_iter: annealing sub-iterations per epoch.
        t0: initial temperature.
        t1: final temperature.
        move_count: mutation moves evaluated per sub-iteration.
        mutation_rate: per-gene mutation probability.
        mutation_step_size: initial mutation step size.
        mutation_step_size_damp: per-epoch step-size damping.
        dyn_t: Current annealing temperature (decayed per epoch).
        dyn_sigma: Current mutation step size (damped per epoch)."""

    max_sub_iter: cm.Argument[int, (1, 100000), 5]
    t0: cm.Argument[float, (1.0, 2000.0), 1000.0]
    t1: cm.Argument[float, (1e-6, 100.0), 1.0]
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

        In order: record the incumbent global best; repeat
        ``max_sub_iter`` times generating ``move_count`` neighbor
        batches via `mutate`, keeping the best neighbor per row, and
        applying per-row Metropolis acceptance once per sub-iteration;
        preserve the global best elitistically; then damp the
        temperature and mutation step size.

        Args:
            e: current epoch index (drives the per-epoch damping).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        low, high = self.bounds(bounds)
        span = high - low
        worst = np.inf if ctx.sense == "min" else -np.inf
        t_damp = (float(self.t1) / float(self.t0)) ** (1.0 / max(ctx.epochs - 1, 1))
        dyn_t = float(self.dyn_t)

        init_f = cm.cast(pop.F[:n], float)
        init_key = np.where(np.isfinite(init_f), init_f, worst)
        best_idx = int(cm.best_index(init_key, ctx.sense))
        best_f = float(init_f[best_idx])
        best_row = np.array(pop.access[best_idx], copy=True)

        for _ in range(int(self.max_sub_iter)):
            x = cm.cast(pop.X[:n], float)
            f = cm.cast(pop.F[:n], float)
            best_cand_rows: NDArray[np.float64] | None = None
            best_cand_f: NDArray[np.float64] | None = None
            for _ in range(int(self.move_count)):
                noise = rng.standard_normal((n, ndim)) * span
                mut = self.mutate(
                    x,
                    noise,
                    float(self.dyn_sigma),
                    float(self.mutation_rate),
                    np.asarray(rng.random((n, ndim)), dtype=float),
                )
                mut = self.clip(mut, low, high)
                n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
                n_pop.compute << mut
                nf_m = cm.cast(n_pop.F[:n], float).copy()
                rows_m = np.array(n_pop.access[:n], dtype=np.float64, copy=True)
                if best_cand_rows is None or best_cand_f is None:
                    best_cand_rows = rows_m
                    best_cand_f = nf_m
                else:
                    m_key = np.where(np.isfinite(nf_m), nf_m, worst)
                    b_key = np.where(np.isfinite(best_cand_f), best_cand_f, worst)
                    better_m = self.cost(m_key, ctx.sense) < self.cost(b_key, ctx.sense)
                    best_cand_rows[better_m] = rows_m[better_m]
                    best_cand_f[better_m] = nf_m[better_m]

            if best_cand_rows is None or best_cand_f is None:
                continue
            cand_key = np.where(np.isfinite(best_cand_f), best_cand_f, worst)
            c_best_idx = int(cm.best_index(cand_key, ctx.sense))
            c_best_f = float(best_cand_f[c_best_idx])
            if np.isfinite(c_best_f) and (
                not np.isfinite(best_f)
                or float(self.cost(np.array([c_best_f]), ctx.sense)[0])
                < float(self.cost(np.array([best_f]), ctx.sense)[0])
            ):
                best_f = c_best_f
                best_row = best_cand_rows[c_best_idx].copy()

            nf_fin = np.isfinite(best_cand_f)
            f_fin = np.isfinite(f)
            delta = self.cost(
                np.where(nf_fin, best_cand_f, 0.0), ctx.sense
            ) - self.cost(np.where(f_fin, f, 0.0), ctx.sense)
            accept = nf_fin & (
                (~f_fin)
                | (delta <= 0.0)
                | (
                    (dyn_t > 0.0)
                    & (
                        rng.random(n)
                        < np.exp(-np.clip(delta / max(dyn_t, 1e-300), 0.0, 709.0))
                    )
                )
            )
            if np.any(accept):
                idx_acc = np.flatnonzero(accept)
                pop.assign[idx_acc] << best_cand_rows[idx_acc]  # ty: ignore[invalid-argument-type]

        f_pop = cm.cast(pop.F[:n], float)
        f_key = np.where(np.isfinite(f_pop), f_pop, worst)
        cur_best_idx = int(cm.best_index(f_key, ctx.sense))
        cur_best_f = float(f_pop[cur_best_idx])
        if np.isfinite(best_f) and (
            not np.isfinite(cur_best_f)
            or float(self.cost(np.array([best_f]), ctx.sense)[0])
            < float(self.cost(np.array([cur_best_f]), ctx.sense)[0])
        ):
            worst_idx = int(np.argmax(self.cost(f_key, ctx.sense)))
            pop.assign[worst_idx] << best_row

        self.dyn_t = dyn_t * float(t_damp)
        self.dyn_sigma = float(self.dyn_sigma) * float(self.mutation_step_size_damp)

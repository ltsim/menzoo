"""AdaptiveBacterialForagingOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.bfo.operators import (
    BacterialForagingOptimizationOperatorMixin,
)

__all__ = ["AdaptiveBacterialForagingOptimization"]


@cm.template
class AdaptiveBacterialForagingOptimization(BacterialForagingOptimizationOperatorMixin):
    """Adaptive bacterial foraging optimization (ABFO).

    Nguyen, T., Nguyen, B. M., & Nguyen, G. (2019). Building resource
    auto-scaler with functional-link neural network and adaptive bacterial
    foraging optimization. In *TAMC 2019* (pp. 501-517). Springer.
    Chemotaxis along the guided direction $(gbest - x) + (pbest - x)$ with
    fitness-proportional steps between ``C_s`` and ``C_e`` (scaled by the
    search-space span), nutrient counting, colony splitting and
    elimination-dispersal.

    Attributes:
        C_s: step length at zero fitness fraction.
        C_e: step length at unit fitness fraction.
        Ped: elimination-dispersal probability.
        Ns: number of guided chemotaxis steps per epoch.
        N_adapt: nutrient threshold below which a bacterium disperses.
        N_split: nutrient threshold above which a bacterium splits.
        pbest: best position seen per bacterium.
        pbest_f: best fitness seen per bacterium.
        nutrients: nutrient counter per bacterium driving split and dispersal."""

    C_s: cm.Argument[float, (0.0, 2.0), 0.1]
    C_e: cm.Argument[float, (0.0, 1.0), 0.001]
    Ped: cm.Argument[float, (0.0, 1.0), 0.01]
    Ns: cm.Argument[int, (2, 100), 4]
    N_adapt: cm.Argument[int, (0, 4), 2]
    N_split: cm.Argument[int, (5, 50), 40]

    pbest: cm.Variable[np.ndarray]
    pbest_f: cm.Variable[np.ndarray]
    nutrients: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the colony and initialise pbest and nutrient counters.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.pbest = cm.cast(pop.X[: pop.size], float).copy()
        self.pbest_f = cm.cast(pop.F[: pop.size], float).copy()
        self.nutrients = np.zeros(pop.size, dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one ABFO epoch: guided chemotaxis, split, disperse.

                Pipeline: build the guided direction toward ``gbest``/``pbest`` and
                fitness-proportional steps, take ``Ns`` chemotaxis steps updating
                pbest and nutrients, then split high-nutrient bacteria toward
        ``gbest`` and disperse low-nutrient or jumpy ones to random spots.

                Args:
                    e: current epoch index.
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        low, high = self.bounds(bounds)
        span = high - low
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        if cm.cast(self.pbest).shape != (n, ndim):
            self.pbest = x.copy()
            self.pbest_f = f.copy()
            self.nutrients = np.zeros(n, dtype=float)
        order = cm.cast(pop.sort[:n])
        gbest = cm.cast(x[order[0]], float)
        pbest = cm.cast(self.pbest)
        value = self.cost(f, ctx.sense)
        frac = value / (float(np.sum(np.abs(value))) + 1e-12)
        c_s = float(self.C_s)
        c_e = float(self.C_e)
        steps = (c_s * span)[None, :] - ((c_s - c_e) * span)[None, :] * frac[:, None]
        steps = np.maximum(np.asarray(steps), 1e-12)

        for _ in range(max(int(self.Ns), 1)):
            delta = (gbest - x) + (pbest - x)
            norms = np.sqrt(np.sum(delta * delta, axis=1)) + 1e-12
            direction = np.where(
                (norms > 1e-9)[:, None],
                delta / norms[:, None],
                rng.uniform(low, high, (n, ndim)),
            )
            cand = self.abfo_swim(x, direction, np.asarray(steps))
            cand = self.clip(cand, low, high)
            n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
            n_pop.compute << cand
            nf = cm.cast(n_pop.F[:n], float)
            won = np.zeros(n, dtype=bool)
            won[cm.cast(cm.is_best((nf, f), ctx.sense))] = True
            pop.assign[won] << n_pop.access[won]  # ty: ignore[invalid-argument-type]
            x = cm.cast(pop.X[:n], float)
            f = cm.cast(pop.F[:n], float)
            better_pb = np.zeros(n, dtype=bool)
            better_pb[cm.cast(cm.is_best((f, cm.cast(self.pbest_f)), ctx.sense))] = True
            pbest[better_pb] = x[better_pb]
            self.pbest_f[better_pb] = f[better_pb]
            nutrients = cm.cast(self.nutrients)
            nutrients[won] += 1.0
            nutrients[~won] -= 1.0

        nutrients = cm.cast(self.nutrients)
        split_at = max(int(self.N_split), 1)
        n_adapt = int(self.N_adapt)
        ped = float(self.Ped)
        for i in range(n):
            if nutrients[i] > split_at:
                tt = rng.standard_normal(ndim)
                child = tt * x[i] + (1.0 - tt) * (gbest - x[i])
                s_pop = cm.PopulationSwarm(ctx.buff.snapshot)
                s_pop.compute[np.array([0])] << self.clip(child[None, :], low, high)
                cf = float(s_pop.F[0])
                if self.beats(cf, float(f[i]), ctx.sense):
                    pop.assign[np.array([i])] << s_pop.access[np.array([0])]  # ty: ignore[invalid-argument-type]
                    f[i] = cf
                nutrients[i] = 0.0
            if nutrients[i] < n_adapt or rng.random() < ped:
                s_pop = cm.PopulationSwarm(ctx.buff.snapshot)
                s_pop.compute[np.array([0])] << rng.uniform(low, high, (1, ndim))
                pop.assign[np.array([i])] << s_pop.access[np.array([0])]  # ty: ignore[invalid-argument-type]
                nutrients[i] = 0.0
        self.nutrients = nutrients
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        better_pb = np.zeros(n, dtype=bool)
        better_pb[cm.cast(cm.is_best((f, cm.cast(self.pbest_f)), ctx.sense))] = True
        self.pbest[better_pb] = x[better_pb]
        self.pbest_f[better_pb] = f[better_pb]

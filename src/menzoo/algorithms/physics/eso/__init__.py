"""Electrical storm optimization (ESO) family.

**Model.** The population is a thundercloud: each agent is a lightning
seed whose conductivity, resistance and storm intensity are read from
the population spread.

**Metaphor.** An electrical storm discharges toward ionized (promising)
zones; seeds branch and propagate near ionized agents and fall back to
random strikes elsewhere.

**Balance.** The storm factor $storm = resistance * fi / fc$ is
derived from the normalized positional spread; a small resistance means
a dense cloud (exploitation), a large one means a diffuse cloud
(exploration).

**Operators.** `ionize`
(the storm-scaled seed,``@cm.vectorize``) plus the inherited globals
``self.uniform``,``self.clip``
and ``self.greedy``.

**Reference.** ESO as implemented in mealpy ``ESO`` (storm resistance,
conductivity and intensity derived from the population spread)."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.physics.eso.operators import (
    ElectricalStormOptimizationOperatorMixin,
)

__all__ = [
    "ElectricalStormOptimization",
    "ElectricalStormOptimizationOperatorMixin",
]


@cm.template
class ElectricalStormOptimization(ElectricalStormOptimizationOperatorMixin):
    """Electrical storm optimization (as implemented in mealpy ``ESO``).

    Storm resistance, conductivity and intensity derived from the
    population spread steer lightning seeds toward ionized (promising)
    zones with branching/propagation.

    !!! note
       mealpy replaces the whole population unconditionally each epoch;
       this port applies greedy replacement so the run never regresses."""

    def initialize(self, ctx: Context) -> None:
        """Seed the thundercloud uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one electrical storm generation.

        In order: compute the resistance/conductivity/intensity factors,
        build the ionized mask, draw the base points, seed and branch
        the lightning via`ionize`, then clip and greedily select.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        low, high = self.bounds(bounds)
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)

        mean = np.mean(x, axis=0)
        std_pos = float(np.sqrt(np.mean(np.sum((x - mean) ** 2, axis=1))))
        ptp = float(np.max(np.max(x, axis=0) - np.min(x, axis=0)))
        resistance = std_pos / ptp if ptp > 0.0 else 0.0

        try:
            if resistance <= 0.0 or resistance >= 1.0:
                ionized = np.zeros(n, dtype=bool)
            else:
                pct = resistance / 2.0 * 100.0
                level = pct if ctx.sense == "min" else 100.0 - pct
                thr = float(np.percentile(f, level))
                ionized = np.array(
                    [self.improves(float(fi), thr, ctx.sense) for fi in f]
                )
        except (OverflowError, ValueError):
            ionized = np.zeros(n, dtype=bool)

        try:
            if resistance <= 0.0 or resistance >= 1.0:
                fc = 1.0
            else:
                r = resistance
                beta = 1.0 / (1.0 + np.exp(-np.exp(r) / r) * (r - abs(np.log(1.0 - r))))
                fc = float(np.exp(r) + np.exp(1.0 - r) * abs(np.log(r)) * beta)
        except (OverflowError, ValueError, ZeroDivisionError):
            fc = 1.0
        try:
            if resistance <= 0.0 or resistance >= 1.0:
                fi = fc
            else:
                r = resistance
                ratio = (e + 1) / ctx.epochs
                gama = 1.0 / (
                    1.0
                    + np.exp(
                        -np.exp(r) / r * (r - abs(np.log(max(1.0 - ratio, 1e-12))))
                    )
                )
                fi = fc * float(gama)
        except (OverflowError, ValueError, ZeroDivisionError):
            fi = fc
        storm = (resistance * fi) / fc if fc > 0.0 else 0.0

        idx_ion = np.where(ionized)[0]
        base = np.empty((n, ndim), dtype=float)
        for i in range(n):
            if i == 0 or idx_ion.size == 0:
                base[i] = rng.uniform(low, high)
            else:
                base[i] = x[int(rng.choice(idx_ion))]
        seeds = self.ionize(
            base,
            np.asarray(rng.standard_normal((n, ndim)), dtype=float),
            float(storm),
        )
        cand = np.empty((n, ndim), dtype=float)
        avg_ion = np.mean(x[idx_ion], axis=0) if idx_ion.size else np.zeros(ndim)
        for i in range(n):
            near = (
                idx_ion.size > 0
                and float(np.min(np.linalg.norm(x[idx_ion] - seeds[i], axis=1)))
                < self.IONIZATION_THRESHOLD
            )
            if near:
                cand[i] = seeds[i] * storm
            elif idx_ion.size > 0:
                cand[i] = avg_ion + storm * float(np.exp(fc)) * rng.uniform(
                    -fc, fc, ndim
                )
            else:
                cand[i] = rng.uniform(low, high)
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

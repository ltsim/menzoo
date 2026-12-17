"""Archimedes optimization algorithm (ArchOA) family.

**Model.** Each agent is an immersed object with a density ``den``, a
volume ``vol`` and an acceleration ``acc``; a global time factor ``TF``
and density-transfer factor ``DDF`` fade over the run.

**Metaphor.** Archimedes' principle: an object collides with a random
neighbour while ``TF <= 0.5`` (exploration) and escapes toward the best
object otherwise (exploitation), the net force scaling with the
object's acceleration.

**Balance.** $TF = exp((t - tmax) / tmax)$ decays through both the
collision and escape branches; the acceleration is renormalized into
``[acc_min, acc_max]`` every epoch.

**Operators.** `displace`
(the position update,``@cm.precompile(parallel=True)``) plus the
inherited globals ``self.uniform``,``self.clip``,``self.greedy`` and
``self.bounds``.

**Reference.** Hashim, F. A., Hussain, K., Houssein, E. H., Mabrouk,
M. S., & Al-Atabany, W. (2021). Archimedes optimization algorithm: a new
metaheuristic algorithm for solving optimization problems. *Applied
Intelligence*, 51(3), 1531-1551."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.physics.archoa.operators import (
    ArchimedesOptimizationOperatorMixin,
)

__all__ = [
    "ArchimedesOptimizationAlgorithm",
    "ArchimedesOptimizationOperatorMixin",
]


@cm.template
class ArchimedesOptimizationAlgorithm(ArchimedesOptimizationOperatorMixin):
    """Archimedes optimization algorithm.

    Hashim, F. A., Hussain, K., Houssein, E. H., Mabrouk, M. S., &
    Al-Atabany, W. (2021). Archimedes optimization algorithm: a new
    metaheuristic algorithm for solving optimization problems. *Applied
    Intelligence*, 51(3), 1531-1551.

    The reference variant: densities, volumes and accelerations track
    the best object and drive`displace`.

    !!! note
       mealpy codes $TF = exp(epoch / max_epoch)$ which never falls
       below 0.5; this port uses the paper Eq. 8
       $TF = exp((t - tmax) / tmax)$ so both the exploration and
       exploitation phases are reachable.

    Attributes:
        c1: collision coefficient ``C1``.
        c2: escape coefficient ``C2``.
        c3: escape coefficient ``C3``.
        c4: phase coefficient ``C4``.
        acc_max: upper acceleration clamp.
        acc_min: lower acceleration clamp.
        den: Density of each object.
        vol: Volume of each object.
        acc: Normalized acceleration of each object."""

    c1: cm.Argument[float, (1.0, 3.0), 2.0]
    c2: cm.Argument[float, (2.0, 6.0), 6.0]
    c3: cm.Argument[float, (1.0, 3.0), 2.0]
    c4: cm.Argument[float, (0.0, 1.0), 0.5]
    acc_max: cm.Argument[float, (0.3, 1.0), 0.9]
    acc_min: cm.Argument[float, (0.0, 0.3), 0.1]

    den: cm.Variable[np.ndarray]
    vol: cm.Variable[np.ndarray]
    acc: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the objects and their density/volume/acceleration state.

        The population is sampled uniformly; then ``den`` and ``vol``
        are drawn in ``[0, 1]``and `` acc``starts at `` 0.9``.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        n = pop.size
        self.den = np.asarray(ctx.rng.uniform(0.0, 1.0, n), dtype=float)
        self.vol = np.asarray(ctx.rng.uniform(0.0, 1.0, n), dtype=float)
        self.acc = np.full(n, self.INITIAL_ACCELERATION, dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one Archimedean generation.

                In order: update ``den``/``vol`` toward the best object, refresh
                the acceleration, rebuild the companion indices, take the
        `displace`step, then clip and greedily select.

                Args:
                    e: current epoch index (drives ``TF`` and ``DDF``).
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        tt = (e + 1) / ctx.epochs
        tf = float(np.exp(tt - 1.0))
        ddf = float(np.exp(1.0 - tt) - tt)

        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        den = cm.cast(self.den, float).reshape(n)
        vol = cm.cast(self.vol, float).reshape(n)
        acc = cm.cast(self.acc, float).reshape(n)
        best = int(order[0])

        den = den + rng.random(n) * (den[best] - den)
        vol = vol + rng.random(n) * (vol[best] - vol)
        acc_raw = np.empty(n, dtype=float)
        for i in range(n):
            choices = list(range(n))
            choices.remove(i)
            k = choices[rng.integers(0, n - 1)] if n > 1 else i
            if tf <= 0.5:
                acc_raw[i] = (den[k] + vol[k] * acc[k]) / (den[i] * vol[i] + 1e-12)
            else:
                acc_raw[i] = (den[best] + vol[best] * acc[best]) / (
                    den[i] * vol[i] + 1e-12
                )
        lo_a, hi_a = float(np.min(acc_raw)), float(np.max(acc_raw))
        acc = self.acc_min + (self.acc_max - self.acc_min) * (acc_raw - lo_a) / (
            hi_a - lo_a + 1e-12
        )
        self.den, self.vol, self.acc = den, vol, acc

        partner_idx = rng.integers(0, n, n)
        for i in range(n):
            if partner_idx[i] == i:
                partner_idx[i] = (i + 1) % n
        new_x = self.displace(
            x,
            np.asarray(x[best], dtype=float),
            acc,
            np.asarray(x[partner_idx], dtype=float),
            np.asarray(rng.random((n, ndim)), dtype=float),
            np.asarray(rng.random(n), dtype=float),
            tf,
            ddf,
            float(self.c1),
            float(self.c2),
            float(self.c3),
            float(self.c4),
        )
        low, high = self.bounds(bounds)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

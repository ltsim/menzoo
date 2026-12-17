"""Electromagnetic field optimization (EFO) family.

**Model.** Each agent is a charged particle; the population is split
into a positive-field group (best fitness), a neutral-field group and a
negative-field group (worst fitness) around the global best.

**Metaphor.** Electromagnetic attraction: a rebuilt particle is drawn
toward the positive and negative field poles, the pull strength scaled
by the golden ratio ``phi``.

**Balance.** The positive-field fraction ``p_field`` and negative-field
fraction ``n_field`` set how many elites/outliers act as poles, while
``ps_rate`` decides how often the attracted rebuild is used and
``r_rate`` injects a random dimension.

**Operators.** `attract`
(the field-combination step,``@cm.vectorize``) plus
`improves`
  (legacy
comparator) and the inherited globals ``self.uniform``,``self.clip``
and ``self.greedy``.

**Reference.** Abedinpourshotorban, H., Shamsuddin, S. M., Beheshti, Z.,
& Jawawi, D. N. A. (2016). Electromagnetic field optimization: a
physics-inspired metaheuristic optimization algorithm. *Swarm and
Evolutionary Computation*, 26, 8-19."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.physics.efo.baseefo import (
    DevelopedElectromagneticFieldOptimization,
)
from menzoo.algorithms.physics.efo.operators import (
    ElectromagneticFieldOptimizationOperatorMixin,
)

__all__ = [
    "DevelopedElectromagneticFieldOptimization",
    "ElectromagneticFieldOptimization",
    "ElectromagneticFieldOptimizationOperatorMixin",
]


@cm.template
class ElectromagneticFieldOptimization(ElectromagneticFieldOptimizationOperatorMixin):
    """Electromagnetic field optimization.

    Abedinpourshotorban, H., Shamsuddin, S. M., Beheshti, Z., & Jawawi,
    D. N. A. (2016). Electromagnetic field optimization: a
    physics-inspired metaheuristic optimization algorithm. *Swarm and
    Evolutionary Computation*, 26, 8-19.

    One particle per epoch is rebuilt dimension-wise from the field
    groups and greedily replaces the worst member; a persistent
    dimension cursor ``ri`` walks the diversification.

    !!! note
       mealpy pre-generates index/random tables and unconditionally
       overwrites the worst member; this port samples fresh indices and
       replaces the worst member only on improvement.

    Attributes:
        r_rate: probability of random-dimension diversification.
        ps_rate: probability of using the attracted rebuild.
        p_field: fraction of positive-field (best) members.
        n_field: fraction of negative-field (worst) members.
        ri: Dimension cursor for the random-diversification step."""

    r_rate: cm.Argument[float, (0.0, 1.0), 0.3]
    ps_rate: cm.Argument[float, (0.0, 1.0), 0.85]
    p_field: cm.Argument[float, (0.0, 1.0), 0.1]
    n_field: cm.Argument[float, (0.0, 1.0), 0.45]

    ri: cm.Variable[int]

    def initialize(self, ctx: Context) -> None:
        """Seed the particles and reset the diversification cursor.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.ri = 0

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one EFO generation for a single rebuilt particle.

                In order: sample one random pull factor, rebuild one dimension
                at a time from the field groups (or copy a positive member when
        ``ps_rate`` keeps it), optionally randomize one dimension via
        ``r_rate``, then replace the worst member only on improvement.

                Args:
                    e: current epoch index.
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        xs = x[order]

        top_end = max(int(n * float(self.p_field)), 1)
        bot_start = min(int(n * (1.0 - float(self.n_field))), n - 1)
        r = float(rng.random())
        x_new = np.empty(ndim, dtype=float)
        for j in range(ndim):
            i1 = int(rng.integers(0, top_end))
            i2 = int(rng.integers(bot_start, n))
            i3 = int(rng.integers(0, n))
            if float(rng.random()) > float(self.ps_rate):
                x_new[j] = (
                    xs[i3 % n, j]
                    + self.GOLDEN_RATIO * r * (xs[i1 % n, j] - xs[i3 % n, j])
                    + r * (xs[i3 % n, j] - xs[i2 % n, j])
                )
            else:
                x_new[j] = xs[i1 % n, j]
        low, high = self.bounds(bounds)
        if float(rng.random()) < float(self.r_rate):
            k = int(self.ri) % ndim
            x_new[k] = float(rng.uniform(low[k], high[k]))
            self.ri = int(self.ri) + 1
        cand = self.clip(x_new.reshape(1, ndim), low, high)
        n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
        n_pop.compute << cand
        cand_f = cm.cast(n_pop.F[:1], float)
        worst = int(cm.worst_index(f, ctx.sense))
        if self.improves(float(cand_f[0]), float(f[worst]), ctx.sense):
            pop.assign[[worst]] << n_pop.access[[0]]  # ty: ignore[invalid-argument-type]

"""Invasive weed optimization (IWO).

Implements the invasive weed optimization of Mehrabian & Lucas (2006).
Each generation every weed produces a number of seeds proportional to its
fitness rank (best weeds produce up to ``seed_max``); seeds disperse with
a Gaussian step whose deviation decays from ``sigma_start`` to
``sigma_end`` over the run. Parents and seeds are then ranked together and
the colony is trimmed back to the population size (competitive exclusion).

Model/metaphor
    Weeds colonise a field: fitter plants spread more seeds, while the
    growing colony is thinned so only the strongest survive.

Balance
    The decaying ``sigma`` shifts dispersal from wide exploration to local
    refinement;``seed_min``/``seed_max`` tune how aggressively good weeds
    reproduce.

Operator inventory (family-specific):

* `disperse`
  — parent
  position plus a scaled Gaussian step (``@cm.vectorize``).
*``clip``/``bounds``/``score``— inherited bound repair, bound
  expansion and snapshot evaluation from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Mehrabian, A. R., & Lucas, C. (2006). A novel numerical optimization
    algorithm inspired from weed colonization. *Ecological Informatics*,
    1(4), 355-366."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context
from numpy.typing import NDArray

from menzoo.algorithms.bio.iwo.operators import (
    InvasiveWeedOptimizationOperatorMixin,
)

__all__ = [
    "InvasiveWeedOptimization",
    "InvasiveWeedOptimizationOperatorMixin",
]


@cm.template
class InvasiveWeedOptimization(InvasiveWeedOptimizationOperatorMixin):
    """Invasive weed optimization.

    Mehrabian, A. R., & Lucas, C. (2006). A novel numerical optimization
    algorithm inspired from weed colonization. *Ecological Informatics*,
    1(4), 355-366.

    The reference variant: seeds per weed are capped at ``sqrt(pop_size)``
    (``ceil`` of the rank-linear count), and parents plus seeds are ranked
    together for competitive exclusion.

    Attributes:
        seed_min: minimum seeds per weed.
        seed_max: maximum seeds per weed.
        exponent: decay exponent of the dispersal deviation.
        sigma_start: initial dispersal deviation.
        sigma_end: final dispersal deviation."""

    seed_min: cm.Argument[int, (1, 3), 2]
    seed_max: cm.Argument[int, (4, 50), 10]
    exponent: cm.Argument[int, (2, 4), 2]
    sigma_start: cm.Argument[float, (0.5, 5.0), 1.0]
    sigma_end: cm.Argument[float, (0.0, 0.5), 0.01]

    def initialize(self, ctx: Context) -> None:
        """Seed the colony uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one invasive-weed generation.

        Pipeline: compute the decayed ``sigma`` and the seed counts, then
        for each weed disperse seeds, clip them, score them in a snapshot
        and pool them with the parents before competitive exclusion.

        Args:
            e: current epoch index (drives the ``sigma`` schedule).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        low, high = self.bounds(bounds)

        sigma = (1.0 - e / ctx.epochs) ** int(self.exponent) * (
            float(self.sigma_start) - float(self.sigma_end)
        ) + float(self.sigma_end)
        f_best = (
            float(np.min(f))
            if str(ctx.sense).lower().startswith("min")
            else float(np.max(f))
        )
        f_worst = (
            float(np.max(f))
            if str(ctx.sense).lower().startswith("min")
            else float(np.min(f))
        )
        cap = max(1, int(np.sqrt(n)))

        positions = [cm.cast(row, dtype=float) for row in x]
        fitness: list[float] = [float(v) for v in f]
        for i in range(n):
            denom = f_best - f_worst
            ratio = float(rng.random()) if denom == 0.0 else (f[i] - f_worst) / denom
            s = min(
                cap,
                int(
                    np.ceil(
                        int(self.seed_min)
                        + (int(self.seed_max) - int(self.seed_min)) * ratio
                    )
                ),
            )
            if s <= 0:
                continue
            kids = self.disperse(
                np.tile(x[i], (s, 1)), rng.standard_normal((s, ndim)), sigma
            )

            kids = self.clip(kids, low, high)
            kf = self.score(ctx.buff, kids)
            for k in range(s):
                positions.append(cm.cast(kids[k], dtype=float))
                fitness.append(float(kf[k]))

        order = np.argsort(self.cost(cm.cast(fitness), ctx.sense), kind="stable")
        best_x: NDArray[np.float64] = cm.cast(
            [positions[int(k)] for k in order[:n]], dtype=float
        )
        pop.compute << best_x

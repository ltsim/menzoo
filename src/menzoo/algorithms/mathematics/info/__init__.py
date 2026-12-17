"""Weighted mean of vectors (INFO) family.

Implements the INFO algorithm of Ahmadianfar et al. (2022). Each epoch
builds a weighted mean of the vectors formed by triplets of agents
(weighted by cosine-difference rules), then combines two candidate
vectors ``z1`` and ``z2`` by an elementwise elitist test. An optional
local-search stage nudges around the best solution. The control
parameter ``alpha`` decays from ``2`` to ``0`` over the run.

Operator inventory (all vectorized):

* `combine`
  — the vector
  combining stage of Eqs. 10 (``@cm.vectorize``).
* `weights`
  — the cosine
  weighted-mean coefficients of Eqs. 4.2-4.4 (``@staticmethod``).
*``greedy``/``clip``— inherited elitist selection and bound repair
  from [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.mathematics.info.operators import (
    WeightedMeanOfVectorsOperatorMixin,
)

__all__ = [
    "WeightedMeanOfVectors",
    "WeightedMeanOfVectorsOperatorMixin",
]


@cm.template
class WeightedMeanOfVectors(WeightedMeanOfVectorsOperatorMixin):
    """Weighted mean of vectors.

    Ahmadianfar, I., Heidari, A. A., Noshadian, S., Chen, H., &
    Gandomi, A. H. (2022). INFO: an efficient optimization algorithm
    based on weighted mean of vectors. *Expert Systems with
    Applications*, 195, 116516."""

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one INFO generation.

        Args:
            e: current epoch index (drives ``alpha``).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = self.cost(cm.cast(pop.F[:n], float), ctx.sense)
        order = cm.cast(pop.sort[:n])
        gbest, gworst = x[order[0]], x[order[-1]]
        f_best, f_worst = float(f[order[0]]), float(f[order[-1]])
        better = x[order[min(int(rng.integers(2, 6)), n - 1)]]
        f_better = float(f[order[min(int(rng.integers(2, 6)), n - 1)]])
        low, high = self.bounds(bounds)

        alpha = self.ALPHA_SCALE * np.exp(-self.ALPHA_DECAY * e / ctx.epochs)
        triplets = np.array([rng.choice(n, 3, replace=False) for _ in range(n)])
        a, b, c = triplets[:, 0], triplets[:, 1], triplets[:, 2]
        delta = 2 * rng.random(n) * alpha - alpha
        sigma = 2 * rng.random(n) * alpha - alpha
        eps = 1e-25 * rng.random(n)

        w1 = np.array(
            [self.weights(f[i], f[j], f[k]) for i, j, k in zip(a, b, c, strict=True)]
        )
        w2 = np.tile(self.weights(f_best, f_better, f_worst), (n, 1))
        r = rng.uniform(self.WEIGHT_MIN, self.WEIGHT_MAX, n)
        wm_full = np.empty((n, ndim))
        for i in range(n):
            tot1 = float(np.sum(w1[i]) + 1.0)
            tot2 = float(np.sum(w2[i]) + 1.0)
            m1 = (
                delta[i]
                * (
                    w1[i, 0] * (x[a[i]] - x[b[i]])
                    + w1[i, 1] * (x[a[i]] - x[c[i]])
                    + w1[i, 2] * (x[b[i]] - x[c[i]])
                )
                / tot1
                + eps[i]
            )
            m2 = (
                delta[i]
                * (
                    w2[i, 0] * (gbest - better)
                    + w2[i, 1] * (gbest - gworst)
                    + w2[i, 2] * (better - gworst)
                )
                / tot2
                + eps[i]
            )
            wm_full[i] = r[i] * m1 + (1 - r[i]) * m2
        mean_rule = wm_full

        pick = rng.random(n) < 0.5
        gr1, gr2 = rng.random((n, ndim)), rng.random((n, ndim))
        z1 = np.where(
            pick[:, None],
            x
            + sigma[:, None] * gr1 * mean_rule
            + gr2 * (gbest - x[a]) / (f_best - f[a][:, None] + 1.0),
            x[a]
            + sigma[:, None] * gr1 * mean_rule
            + gr2 * (x[b] - x[c]) / (f[b][:, None] - f[c][:, None] + 1.0),
        )
        z2 = np.where(
            pick[:, None],
            gbest
            + sigma[:, None] * gr1 * mean_rule
            + gr2 * (x[a] - x[b]) / (f[a][:, None] - f[b][:, None] + 1.0),
            better
            + sigma[:, None] * gr1 * mean_rule
            + gr2 * (x[a] - x[b]) / (f[a][:, None] - f[b][:, None] + 1.0),
        )
        mu = self.MUTATION_SCALE * rng.random((n, ndim))
        c1, c2 = rng.random((n, ndim)), rng.random((n, ndim))
        pos = self.combine(z1, z2, mu, c1, c2, x)

        if rng.random() < 0.5:  # local search stage (Eq. 11)
            ell = int(rng.random() < 0.5)
            v1 = (1 - ell) * 2 * rng.random(n) + ell
            v2 = rng.random(n) * ell + (1 - ell)
            x_avg = (x[a] + x[b] + x[c]) / 3.0
            phi = rng.random()
            x_rand = phi * x_avg + (1 - phi) * (phi * better + (1 - phi) * gbest)
            n_rand = ell * rng.random((n, ndim)) + (1 - ell) * rng.random()
            alt = np.where(
                (rng.random(n) < 0.5)[:, None],
                gbest + n_rand * (mean_rule + gr2 * (gbest - x[a])),
                x_rand
                + n_rand
                * (mean_rule + gr2 * (v1[:, None] * gbest - v2[:, None] * x_rand)),
            )
            pos = alt

        # Ties and unit fitness gaps divide by zero above: keep those genes.
        pos = np.where(np.isnan(pos), x, pos)
        cand = self.clip(pos, low, high)
        # mealpy replaces the population outright; keep elitism via greedy.
        self.greedy(ctx.buff, pop, cand, ctx.sense)

"""Cross-entropy method (CEM) family.

Implements the cross-entropy method of De Boer et al. (2005). A Gaussian
search distribution is maintained by a mean vector and a standard
deviation vector: each epoch the top ``n_best`` candidates refit the
distribution, which is then smoothed towards its previous estimate by
``alpha`` (an exponential moving average). New candidates are sampled
from the refitted Gaussian and the population keeps the winners.

Operator inventory (all vectorized):

* `gaussian`
  — Gaussian resampling
``mean + stdev * z`` (``@cm.vectorize``).
*``greedy``/``clip``— inherited elitist selection and bound repair
  from [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.mathematics.cem.operators import (
    CrossEntropyMethodOperatorMixin,
)

__all__ = [
    "CrossEntropyMethod",
    "CrossEntropyMethodOperatorMixin",
]


@cm.template
class CrossEntropyMethod(CrossEntropyMethodOperatorMixin):
    """Cross-entropy method.

    De Boer, P. T., Kroese, D. P., Mannor, S., & Rubinstein, R. Y.
    (2005). A tutorial on the cross-entropy method. *Annals of
    Operations Research*, 134(1), 19-67.

    Attributes:
        n_best: number of elite candidates refitting the Gaussian.
        alpha: smoothing factor towards the previous distribution.
        means: Gaussian mean vector refit from the elites each epoch.
        stdevs: Gaussian standard-deviation vector refit from the elites."""

    n_best: cm.Argument[int, (2, 5000), 20]
    alpha: cm.Argument[float, (0.0, 1.0), 0.7]

    means: cm.Variable[np.ndarray]
    stdevs: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the population and the Gaussian search distribution.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        low, high = self.bounds(ctx.bounds)
        self.means = np.asarray(ctx.rng.uniform(low, high))
        self.stdevs = np.asarray(np.abs(high - low))

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one cross-entropy generation: refit, resample, select.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        k = min(int(self.n_best), n)
        elite = x[order[:k]]

        means_new = np.mean(elite, axis=0)
        stdevs_new = np.sqrt(np.mean((elite - means_new) ** 2, axis=0))
        means = self.alpha * cm.cast(self.means) + (1.0 - self.alpha) * means_new
        stdevs = np.abs(
            self.alpha * cm.cast(self.stdevs) + (1.0 - self.alpha) * stdevs_new
        )
        self.means = means
        self.stdevs = stdevs

        z = rng.standard_normal((n, bounds.ndim))
        means_m = np.broadcast_to(means, (n, bounds.ndim)).copy()
        stdevs_m = np.broadcast_to(stdevs, (n, bounds.ndim)).copy()
        new_x = self.gaussian(means_m, stdevs_m, z)

        low, high = self.bounds(bounds)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

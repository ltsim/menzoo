"""Evolution strategy (ES) family.

A $(mu + lambda)$ evolution strategy breeds ``lambda`` children from
uniformly chosen parents and keeps the best ``mu`` of the merged pool.
Each child carries its own strategy vector, adapted by Schwefel's
lognormal rule (a global learning rate shared by the whole vector plus a
per-gene rate), so the mutation strength itself evolves. The Levy variant
adds a second, heavy-tailed offspring stream alongside the Gaussian one.

Balance
    Exploration comes from the lognormal adaptation inflating ``sigma``
    early and, in the Levy variant, from the long-tailed steps;
    exploitation comes from the $(mu + lambda)$ truncation, which keeps
    the best of parents and children together so fitness never degrades.

Operator inventory (all vectorized):

* `mutate`
  — isotropic mutation
``x + sigma * steps`` (``@cm.vectorize``).
* `adapt_sigma`
  — Schwefel
  lognormal self-adaptation (``@staticmethod``, needs ``ctx.rng``).
* `score_batch`
  — chunked snapshot
  scoring (``@staticmethod``).
* `mu_plus_lambda`
  — the survivor
  truncation (``@staticmethod``).
*``levy``/``clip``/``bounds``/``uniform``— inherited Levy steps,
  bound repair, bound expansion and seeding from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Rechenberg, I. (1973). *Evolutionsstrategie: Optimierung technischer
    Systeme nach Prinzipien der biologischen Evolution*.
    Frommann-Holzboog; Schwefel, H.-P. (1977). *Numerische Optimierung von
    Computer-Modellen mittels der Evolutionsstrategie*."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.evolutionary.es.levyes import (
    LevyFlightEvolutionStrategies,
)
from menzoo.algorithms.evolutionary.es.operators import (
    EvolutionStrategiesOperatorMixin,
)

__all__ = [
    "EvolutionStrategies",
    "EvolutionStrategiesOperatorMixin",
    "LevyFlightEvolutionStrategies",
]


@cm.template
class EvolutionStrategies(EvolutionStrategiesOperatorMixin):
    """$(mu + lambda)$ evolution strategy with lognormal self-adaptation.

    Rechenberg, I. (1973). *Evolutionsstrategie: Optimierung technischer
    Systeme nach Prinzipien der biologischen Evolution*.
    Frommann-Holzboog; Schwefel, H.-P. (1977). *Numerische Optimierung von
    Computer-Modellen mittels der Evolutionsstrategie*.

    The reference variant:``lamda`` sets the children fraction; each child
    inherits a parent's ``sigma``, adapted lognormally, and the best ``mu``
    of parents plus children survive.

    Attributes:
        lamda: number of children as a fraction of the population.
        sigma: per-gene mutation step sizes, adapted lognormally with the survivors."""

    lamda: cm.Argument[float, (0.0, 1.0), 0.75]

    sigma: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the parents and their strategy parameters.

        Parents are uniform inside the bounds;``sigma`` starts at
        $0.05 * span$ for every gene.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        low, high = self.bounds(ctx.bounds)
        span = high - low
        self.sigma = np.tile(self.SIGMA_INIT_SPAN * span, (pop.size, 1))

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one evolution-strategy generation.

        Pipeline in order: pick parents; adapt their ``sigma`` and mutate
        (`adapt_sigma`
          and
        `mutate`
          ); clip and score
        the children; merge with the parents; keep the best ``mu``
        (`mu_plus_lambda`
          ).

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        sig = cm.cast(self.sigma, float)
        if sig.shape != (n, ndim):
            low, high = self.bounds(bounds)
            sig = np.tile(self.SIGMA_INIT_SPAN * (high - low), (n, 1))
        n_child = max(2, int(float(self.lamda) * n))
        parents = rng.integers(0, n, n_child)
        px, psig = x[parents], self.adapt_sigma(rng, sig[parents], ndim)
        steps = rng.normal(0.0, 1.0, (n_child, ndim))
        low, high = self.bounds(bounds)
        kids = self.clip(self.mutate(px, psig, steps), low, high)
        kid_f = self.score_batch(ctx.buff, kids)
        f = cm.cast(pop.F[:n], float)
        all_x = np.vstack([x, kids])
        all_f = np.concatenate([f, kid_f])
        keep = self.mu_plus_lambda(pop, all_x, all_f, ctx.sense)
        self.sigma = np.vstack([sig, psig])[keep]
        pop.compute << all_x[keep]

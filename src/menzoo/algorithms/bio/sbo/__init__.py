"""Satin bowerbird optimizer (SBO) family.

Implements the satin bowerbird optimizer of Moosavi & Bardsiri (2017) and
its developed (mealpy ``DevSBO``) variant. Each bower steps toward the
midpoint of a roulette-selected bower and the global best, with the step
scaled by ``alpha`` and the selection probability; a Gaussian mutation
with probability ``p_m`` perturbs the bower by ``psw`` times the space
width. Candidates are accepted greedily.

Model/metaphor
    Male bowerbirds build and decorate bowers to attract mates; a bird
    copies the style of successful neighbours, and occasionally innovates
    (mutation).

Balance
``alpha`` sets attraction strength,``p_m`` injects exploration via
    mutation and ``psw`` controls the mutation radius.

Operator inventory (family-specific):

* `step`
  — attraction step
  toward the midpoint of guide and best (``@cm.vectorize``).
* `roulette_probs`
  —
  fitness-proportionate selection probabilities (``@staticmethod``).
*``clip``/``bounds``/``greedy``— inherited bound repair, bound
  expansion and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Moosavi, S. H. S., & Bardsiri, V. K. (2017). Satin bowerbird
    optimizer. *Engineering Applications of Artificial Intelligence*, 60,
    1-15."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.bio.sbo.basesbo import (
    DevelopedSatinBowerbirdOptimizer,
)
from menzoo.algorithms.bio.sbo.operators import (
    SatinBowerbirdOptimizerOperatorMixin,
)

__all__ = [
    "DevelopedSatinBowerbirdOptimizer",
    "SatinBowerbirdOptimizer",
    "SatinBowerbirdOptimizerOperatorMixin",
]


@cm.template
class SatinBowerbirdOptimizer(SatinBowerbirdOptimizerOperatorMixin):
    """Satin bowerbird optimizer.

    Moosavi, S. H. S., & Bardsiri, V. K. (2017). Satin bowerbird
    optimizer. *Engineering Applications of Artificial Intelligence*, 60,
    1-15.

    The reference variant: selection probabilities come from the
    $fit = 1 / (1 + |f|)$ mapping, and $lamda = alpha / (1 + prob)$
    scales each attraction step.

    Attributes:
        alpha: attraction scale.
        p_m: per-gene Gaussian mutation probability.
        psw: mutation radius (fraction of the space width)."""

    alpha: cm.Argument[float, (0.5, 3.0), 0.94]
    p_m: cm.Argument[float, (0.0, 1.0), 0.05]
    psw: cm.Argument[float, (0.0, 1.0), 0.02]

    def initialize(self, ctx: Context) -> None:
        """Seed the bowers uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one satin-bowerbird generation.

        Pipeline: rank the bowers, draw one roulette guide per bower,
        take the attraction step, then apply Gaussian mutation and accept
        greedily.

        Args:
            e: current epoch index (SBO is epoch-independent).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = cm.cast(x[order[0]], dtype=float)

        low, high = self.bounds(bounds)
        sigma = float(self.psw) * (high - low)
        fx = self.cost(f, ctx.sense)
        fit = np.where(fx < 0.0, 1.0 + np.abs(fx), 1.0 / (1.0 + np.abs(fx)))
        prob = cm.cast(fit / (np.sum(fit) + 1e-12), dtype=float)
        cum = np.cumsum(prob)
        guides = np.empty_like(x)
        lamda = np.empty(n, dtype=float)
        for i in range(n):
            rdx = int(
                np.searchsorted(cum, float(rng.random()), side="right").clip(0, n - 1)
            )
            guides[i] = x[rdx]
            lamda[i] = float(self.alpha) / (1.0 + prob[rdx])
        cand = self.step(x, guides, gbest, lamda[:, None])
        mut = rng.random((n, ndim)) < float(self.p_m)
        cand = np.where(mut, x + rng.standard_normal((n, ndim)) * sigma, cand)
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

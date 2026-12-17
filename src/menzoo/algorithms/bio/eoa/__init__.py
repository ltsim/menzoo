"""Earthworm optimisation algorithm (EOA).

Implements the earthworm optimisation algorithm of Wang et al. (2018).
Each generation has two reproduction phases. First an opposition-like
move (``low + high - alpha * x``) is blended with a fitness-proportionate
crossover of mates; the survivors are greedily accepted. Then a Cauchy
mutation mixes the best worm with the population mean for the worst
individuals, and the ``n_best`` worms carried over are preserved.

Model/metaphor
    Earthworm reproduction combines hermaphroditic exchange (crossover of
    fit mates) with mutation as a stress response; a small elite core
    survives each generation.

Balance
    The ``gamma * beta`` blend weight sets how much of the opposition move
    is trusted; the Cauchy spread controls exploration, while ``n_best``
    elitism anchors the best solutions.

Operator inventory (family-specific):

* `combine`
  —
  reproduction blend of the opposition move and the crossover
  (``@cm.vectorize``).
* `cauchy`
  — mutation
  blend of the best worm and the population mean (``@cm.vectorize``).
*``clip``/``bounds``/``roulette``/``greedy``— inherited bound
  repair, bound expansion, fitness-proportionate sampling and elitist
  selection from [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Wang, G. G., Deb, S., & Coelho, L. D. S. (2018). Earthworm
    optimisation algorithm. *International Journal of Bio-Inspired
    Computation*, 12(1), 1-22."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.bio.eoa.operators import (
    EarthwormOptimisationAlgorithmOperatorMixin,
)

__all__ = [
    "EarthwormOptimisationAlgorithm",
    "EarthwormOptimisationAlgorithmOperatorMixin",
]


@cm.template
class EarthwormOptimisationAlgorithm(EarthwormOptimisationAlgorithmOperatorMixin):
    """Earthworm optimisation algorithm.

        Wang, G. G., Deb, S., & Coelho, L. D. S. (2018). Earthworm
        optimisation algorithm. *International Journal of Bio-Inspired
        Computation*, 12(1), 1-22.

        The reference variant: two snapshot evaluations per epoch. The
    ``n_best`` worms carry over unchanged and their offspring use a random
        parent, while the rest crossover two fitness-selected mates.

        Attributes:
            p_c: crossover probability for non-elite worms.
            p_m: per-gene Cauchy mutation probability.
            n_best: number of elite worms preserved.
            alpha: opposition-move scale.
            beta: reproduction blend scale.
            gama: reproduction blend weight."""

    p_c: cm.Argument[float, (0.0, 1.0), 0.9]
    p_m: cm.Argument[float, (0.0, 1.0), 0.01]
    n_best: cm.Argument[int, (2, 10), 2]
    alpha: cm.Argument[float, (0.0, 1.0), 0.98]
    beta: cm.Argument[float, (0.0, 1.0), 0.9]
    gama: cm.Argument[float, (0.0, 1.0), 0.9]

    def initialize(self, ctx: Context) -> None:
        """Seed the worms uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one earthworm generation (reproduce, then mutate).

        Pipeline: build the opposition move and the mate crossover, blend
        and greedily accept; then Cauchy-mutate the worst worms toward the
        mean and greedily accept while restoring the elite carry-over.

        Args:
            e: current epoch index (EOA is epoch-independent).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        n_best = min(int(self.n_best), n - 1)
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        x_keep = cm.cast(x[:n_best], dtype=float).copy()

        if str(ctx.sense).lower().startswith("max"):
            weights = f - np.min(f) + 1e-12
        else:
            weights = np.max(f) - f + 1e-12
        weights = weights / (np.sum(weights) + 1e-12)

        low, high = self.bounds(bounds)
        dyn_beta = float(self.gama) * float(self.beta)
        x0 = low + high - float(self.alpha) * x
        x1 = np.empty_like(x)
        for i in range(n):
            if i >= n_best:
                m1 = int(rng.integers(0, n))
                m2 = self.roulette(rng, weights)
                rc = rng.random(ndim)
                rs = rng.random(ndim)
                take_m1 = ((rc < float(self.p_c)) & (rs > self.CROSSOVER_THRESHOLD)) | (
                    (rc >= float(self.p_c)) & (rs <= self.CROSSOVER_THRESHOLD)
                )
                x1[i] = np.where(take_m1, x[m1], x[m2])
            else:
                x1[i] = x[int(rng.integers(0, n))]
        cand = self.combine(x0, x1, dyn_beta)
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = cm.cast(x[order[0]], dtype=float)
        mean = cm.cast(np.mean(x, axis=0), dtype=float)
        pick = rng.random((n, ndim)) < float(self.p_m)
        mutated = self.cauchy(best, mean, pick)
        tail = n - n_best
        phase2 = cm.cast(x, dtype=float).copy()
        phase2[n_best:] = mutated[n_best:]
        if tail > 0:
            phase2[-n_best:] = x_keep
        self.greedy(ctx.buff, pop, self.clip(phase2, low, high), ctx.sense)

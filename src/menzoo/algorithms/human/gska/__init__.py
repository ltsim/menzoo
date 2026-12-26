"""Gaining-sharing knowledge based algorithm (GSKA) family.

Implements the gaining-sharing knowledge based algorithm of Mohamed et al.
(2020) and the developed variant (mealpy ``DevGSKA``). The metaphor is
knowledge exchange in a population of learners: seniors (the better-ranked
half) gain knowledge from their neighbours and share it with the
less-informed, while juniors (the worse-ranked half) learn from the best,
mean and worst tiers. The balance is the ``kr`` sharing probability
(random knowledge gain) against the counted knowledge-sharing update
(exploitation of the current best).

Operator inventory (all vectorized):

* `share`
  — the
  knowledge-sharing step (``@cm.vectorize``).
*``greedy``/``clip``/``bounds``/``uniform``— inherited elitist
  selection, bound repair, bound expansion and seeding from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

References:
Mohamed, A. W., Hadi, A. A., & Mohamed, A. K. (2020). Gaining-sharing
knowledge based algorithm for solving optimization problems: a novel
nature-inspired algorithm. *International Journal of Machine Learning and
Cybernetics*, 11, 1501-1529."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.human.gska.basegska import (
    DevelopedGainingSharingKnowledgeBasedAlgorithm,
)
from menzoo.algorithms.human.gska.operators import (
    GainingSharingKnowledgeBasedAlgorithmOperatorMixin,
)

__all__ = [
    "DevelopedGainingSharingKnowledgeBasedAlgorithm",
    "GainingSharingKnowledgeBasedAlgorithm",
    "GainingSharingKnowledgeBasedAlgorithmOperatorMixin",
]


@cm.template
class GainingSharingKnowledgeBasedAlgorithm(
    GainingSharingKnowledgeBasedAlgorithmOperatorMixin
):
    """Gaining-sharing knowledge based algorithm (GSKA).

    Mohamed, A. W., Hadi, A. A., & Mohamed, A. K. (2020). Gaining-sharing
    knowledge based algorithm for solving optimization problems: a novel
    nature-inspired algorithm. *International Journal of Machine Learning
    and Cybernetics*, 11, 1501-1529.

    The reference variant: a per-dimension junior/senior split with
    knowledge factor ``kf`` over ``kg`` generations.

    Attributes:
        pb: fraction of best/worst individuals used by the juniors.
        kf: knowledge factor scaling each move.
        kr: knowledge ratio (probability of knowledge-based sharing).
        kg: knowledge generations exponent controlling the senior count."""

    pb: cm.Argument[float, (0.0, 1.0), 0.1]
    kf: cm.Argument[float, (0.0, 1.0), 0.5]
    kr: cm.Argument[float, (0.0, 1.0), 0.9]
    kg: cm.Argument[int, (1, 500), 5]

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        if pop.size < 4:
            raise ValueError("GSKA needs pop_size >= 4")
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one GSKA epoch: senior and junior knowledge sharing.

        Pipeline: sort the learners, split each dimension into a senior
        part ($j < dd$) and a junior part, update seniors from their
        neighbours and juniors from the best/mean/worst tiers with sharing
        probability ``kr`` (random re-drawing otherwise), then map the
        sorted candidates back to population order and greedily accept.

        Args:
            e: current epoch index (drives the split ``dd``).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        xs, fs = x[order], f[order]
        dd = int(ndim * (1.0 - (e + 1) / ctx.epochs) ** float(self.kg))
        new_s = xs.copy()
        for r in range(n):
            previ, nexti = self.senior_neighbours(r, n)
            pool = [k for k in range(n) if k not in (previ, r, nexti)]
            ri = int(rng.choice(pool))
            id1 = int(float(self.pb) * n)
            id2 = int(id1 + n * (1 - 2.0 * float(self.pb)))
            for j in range(ndim):
                if j < dd:
                    if rng.random() <= float(self.kr):
                        if int(cm.best_index([fs[ri], fs[r]], ctx.sense)) == 0:
                            new_s[r, j] = xs[r, j] + float(self.kf) * (
                                xs[previ, j] - xs[nexti, j] + xs[ri, j] - xs[r, j]
                            )
                        else:
                            new_s[r, j] = xs[r, j] + float(self.kf) * (
                                xs[previ, j] - xs[nexti, j] + xs[r, j] - xs[ri, j]
                            )
                elif rng.random() <= float(self.kr):
                    rb = int(
                        rng.choice([k for k in range(max(id1, 1)) if k != r] or [0])
                    )
                    rw = int(
                        rng.choice(
                            [k for k in range(min(id2, n - 1), n) if k != r] or [n - 1]
                        )
                    )
                    rm = int(
                        rng.choice(
                            [k for k in range(id1, max(id2, id1 + 1)) if k != r]
                            or [id1 % n]
                        )
                    )
                    if int(cm.best_index([fs[rm], fs[r]], ctx.sense)) == 0:
                        new_s[r, j] = xs[r, j] + float(self.kf) * (
                            xs[rb, j] - xs[rw, j] + xs[rm, j] - xs[r, j]
                        )
                    else:
                        new_s[r, j] = xs[r, j] + float(self.kf) * (
                            xs[rb, j] - xs[rw, j] + xs[r, j] - xs[rm, j]
                        )
        inv = np.empty(n, dtype=int)
        inv[order] = np.arange(n)
        new_x = new_s[inv]
        low, high = self.bounds(bounds)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

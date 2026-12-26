"""DevelopedGainingSharingKnowledgeBasedAlgorithm"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.human.gska.operators import (
    GainingSharingKnowledgeBasedAlgorithmOperatorMixin,
)

__all__ = ["DevelopedGainingSharingKnowledgeBasedAlgorithm"]


@cm.template
class DevelopedGainingSharingKnowledgeBasedAlgorithm(
    GainingSharingKnowledgeBasedAlgorithmOperatorMixin
):
    """Developed gaining-sharing knowledge based algorithm (mealpy DevGSKA).

    Mohamed, A. W., Hadi, A. A., & Mohamed, A. K. (2020). Gaining-sharing
    knowledge based algorithm for solving optimization problems: a novel
    nature-inspired algorithm. *International Journal of Machine Learning
    and Cybernetics*, 11, 1501-1529.

    Seniors (the first ``dd`` ranks) learn from neighbours; juniors learn
    from the best/mid/worst tiers over the whole vector (mealpy DevGSKA,
    whole-vector form).

    Attributes:
        pb: fraction of best/worst individuals used by the juniors.
        kr: knowledge ratio (probability of knowledge-based sharing)."""

    pb: cm.Argument[float, (0.0, 1.0), 0.1]
    kr: cm.Argument[float, (0.0, 1.0), 0.7]

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        if pop.size < 4:
            raise ValueError("GSKA needs pop_size >= 4")
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one developed GSKA epoch: senior and junior knowledge sharing.

        Pipeline: sort the learners and split them at rank ``dd`` into
        seniors and juniors; each senior adjusts its whole vector from its
        neighbours, each junior from the best/mean/worst tiers (random
        re-drawing otherwise); then map back to population order, apply the
        sharing step and greedily accept the candidates.

        Args:
            e: current epoch index (drives the senior count ``dd``).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        xs, fs = x[order], f[order]
        gbest = cm.cast(xs[0], dtype=float)
        dd = int(np.ceil(n * (1.0 - (e + 1) / ctx.epochs)))
        guide = np.empty_like(xs)
        for r in range(n):
            previ, nexti = self.senior_neighbours(r, n)
            if r < dd:
                if rng.random() <= float(self.kr):
                    pool = [k for k in range(n) if k not in (previ, r, nexti)]
                    ri = int(rng.choice(pool))
                    if int(cm.best_index([fs[ri], fs[r]], ctx.sense)) == 0:
                        guide[r] = xs[r] + (xs[previ] - xs[nexti] + xs[ri] - xs[r])
                    else:
                        guide[r] = gbest + (xs[ri] - xs[r])
                else:
                    guide[r] = bounds.sample(rng)
                    guide[r] = xs[r] + (guide[r] - xs[r])
            elif rng.random() <= float(self.kr):
                id1 = int(float(self.pb) * n)
                id2 = int(id1 + n * (1 - 2.0 * float(self.pb)))
                rb = int(rng.choice([k for k in range(max(id1, 1)) if k != r] or [0]))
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
                    guide[r] = xs[r] + (xs[rb] - xs[rw] + xs[rm] - xs[r])
                else:
                    guide[r] = gbest + (xs[rm] - xs[r])
            else:
                guide[r] = bounds.sample(rng)
                guide[r] = xs[r] + (guide[r] - xs[r])
        step = self.share(xs, guide, rng.random((n, ndim)), self.KNOWLEDGE_FACTOR)
        inv = np.empty(n, dtype=int)
        inv[order] = np.arange(n)
        new_x = step[inv]
        low, high = self.bounds(bounds)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

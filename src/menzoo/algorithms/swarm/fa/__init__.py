"""Fireworks Algorithm (FA) family.

Implements the fireworks algorithm of Tan & Zhu (2010). The fireworks
metaphor: each firework emits a burst of explosion sparks whose count and
amplitude are fitness-scaled (better fireworks explode into more, tighter
sparks), plus a fixed number of Gaussian mutation sparks. The best spark
per firework survives greedily, and out-of-box sparks are wrapped back with
the modulo rule — the balance between local explosion and global mutation.

Operator inventory (all vectorized):

* `fa_explode`
  — explosion-spark
  displacement (``@cm.precompile``, parallel).
* `modulo_clip`
  — the mealpy
  wrap-around mapping rule (plain helper).
*``beats``/``greedy``/``score``/``clip``/``bounds``/``uniform``
  — inherited sense-aware comparison, elitist selection, block scoring,
  bound repair, box expansion and seeding from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Tan, Y., & Zhu, Y. (2010). Fireworks algorithm for
optimization. In *ICSI 2010*."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context
from numpy.typing import NDArray

from menzoo.algorithms.swarm.fa.operators import (
    FireworksAlgorithmOperatorMixin,
)

__all__ = [
    "FireworksAlgorithm",
    "FireworksAlgorithmOperatorMixin",
]


@cm.template
class FireworksAlgorithm(FireworksAlgorithmOperatorMixin):
    """Fireworks Algorithm.

    Tan, Y., & Zhu, Y. (2010). Fireworks algorithm for optimization. In
    *ICSI 2010* (pp. 355-364). Springer.

    The reference variant: each firework emits ``si`` explosion sparks
    with amplitude ``Ai`` (both fitness-scaled) through`fa_explode`,
    plus ``m_sparks`` Gaussian sparks from random fireworks; the best
    spark per firework survives greedily.

    Attributes:
        max_sparks: cap on explosion sparks per firework.
        p_a: lower spark-count coefficient.
        p_b: upper spark-count coefficient.
        max_ea: maximum explosion amplitude.
        m_sparks: number of Gaussian mutation sparks."""

    max_sparks: cm.Argument[int, (2, 10000), 100]
    p_a: cm.Argument[float, (0.0, 1.0), 0.04]
    p_b: cm.Argument[float, (0.0, 1.0), 0.8]
    max_ea: cm.Argument[int, (2, 100), 40]
    m_sparks: cm.Argument[int, (2, 10000), 100]

    def initialize(self, ctx: Context) -> None:
        """Seed the fireworks uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one firework generation: explosion then Gaussian sparks.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        low, high = self.bounds(bounds)
        order = cm.cast(pop.sort[:n])
        value = self.finite_cost(f, ctx.sense)
        fmin, fmax = float(value[order[0]]), float(value[order[-1]])
        fsum = float(np.sum(value))

        for i in range(n):
            si = float(self.max_sparks) * (fmax - value[i]) / (n * fmax - fsum + 1e-12)
            ai = float(self.max_ea) * (value[i] - fmin) / (fsum - fmin + 1e-12)
            if si < float(self.p_a) * float(self.max_sparks):
                cnt = round(float(self.p_a) * float(self.max_sparks)) + 1
            elif si > float(self.p_b) * float(self.max_sparks):
                cnt = round(float(self.p_b) * float(self.max_sparks)) + 1
            else:
                cnt = round(si) + 1
            base = np.repeat(x[i : i + 1], cnt, axis=0)
            picks = np.zeros((cnt, ndim), dtype=float)
            uni = rng.uniform(-1.0, 1.0, (cnt, ndim))
            for c in range(cnt):
                k = max(round(rng.random() * ndim), 1)
                picks[c, rng.choice(ndim, k, replace=False)] = 1.0
            sparks = self.fa_explode(base, np.full(cnt, float(ai)), picks, uni)
            sparks = self.modulo_clip(np.asarray(sparks), low, high)
            s_pop = cm.PopulationSwarm(ctx.buff.snapshot)
            best_fit: float | None = None
            best_row: NDArray[np.float64] | None = None
            for start in range(0, cnt, n):
                block = self.clip(sparks[start : start + n], low, high)
                m = block.shape[0]
                s_pop.compute[np.arange(m)] << block
                sfi = cm.cast(s_pop.F[:m], float)
                b = int(cm.best_index(sfi, ctx.sense))
                if best_fit is None or self.beats(float(sfi[b]), best_fit, ctx.sense):
                    best_fit = float(sfi[b])
                    best_row = cm.cast(s_pop.access[b], float)
            if (
                best_row is not None
                and best_fit is not None
                and self.beats(best_fit, float(f[i]), ctx.sense)
            ):
                pop.assign[np.array([i])] << np.asarray(best_row)[None, :]  # ty: ignore[invalid-argument-type]

        # Gaussian mutation sparks from random fireworks.
        for _ in range(int(self.m_sparks)):
            k = int(rng.integers(0, n))
            xk = cm.cast(pop.X[k], float)
            dims = rng.choice(ndim, max(round(rng.random() * ndim), 1), replace=False)
            g = xk.copy()
            g[dims] = g[dims] + rng.standard_normal(
                len(dims)
            ) * self.GAUSSIAN_AMPLITUDE * (high[dims] - low[dims])
            g = self.modulo_clip(g[None, :], low, high)
            s_pop = cm.PopulationSwarm(ctx.buff.snapshot)
            s_pop.compute[np.array([0])] << self.clip(g, low, high)
            if self.beats(float(s_pop.F[0]), float(pop.F[k]), ctx.sense):
                pop.assign[np.array([k])] << s_pop.access[np.array([0])]  # ty: ignore[invalid-argument-type]

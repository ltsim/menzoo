"""Firefly Algorithm (FFA) family.

Implements the firefly algorithm of Yang (2008) in the continuous
constrained form of Lukasik & Zak (2009). The firefly metaphor: each
firefly is attracted to every brighter companion with attractiveness
$beta_base * exp(-gamma * r^exponent)$, where ``r`` is the normalized
distance, plus a random perturbation of strength ``alpha`` that decays by
``alpha_damp`` every epoch. Fireflies move sequentially and keep the best
of their children — the balance between light-guided attraction and
damped randomization.

Operator inventory (all vectorized):

* `ffa_attract`
  — the Lukasik firefly
  step, a random-matrix attraction plus mutation (``@cm.precompile``,
  cross-element sum).
*``score``/``beats``/``clip``/``bounds``/``uniform``— inherited
  block scoring, sense-aware comparison, bound repair, box expansion and
  seeding from [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Lukasik, S., & Zak, S. (2009). Firefly algorithm for
continuous constrained optimization tasks. In *ICCCI 2009*."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.ffa.operators import (
    FireflyAlgorithmOperatorMixin,
)

__all__ = [
    "FireflyAlgorithm",
    "FireflyAlgorithmOperatorMixin",
]


@cm.template
class FireflyAlgorithm(FireflyAlgorithmOperatorMixin):
    """Firefly Algorithm.

    Lukasik, S., & Zak, S. (2009). Firefly algorithm for continuous
    constrained optimization tasks. In *ICCCI 2009* (pp. 97-106).
    Springer.

    The reference variant: each firefly moves sequentially toward every
    brighter companion with attractiveness
    $beta_base * exp(-gamma * r^exponent)$ (``r`` normalized by
    ``sqrt(ndim)``) through a uniform random matrix, plus a ``delta``-scaled
    mutation damped with ``alpha`` by ``alpha_damp`` every epoch; the best
    of its children (padded with random newcomers) replaces it greedily.

    Attributes:
        gamma: light-absorption coefficient.
        beta_base: base attractiveness.
        alpha: initial mutation strength.
        alpha_damp: per-epoch mutation damping.
        delta: random-mutation scaling.
        exponent: distance exponent in the attractiveness.
        cur_alpha: running mutation strength, damped each epoch."""

    gamma: cm.Argument[float, (0.0, 1.0), 0.001]
    beta_base: cm.Argument[float, (0.0, 3.0), 2.0]
    alpha: cm.Argument[float, (0.0, 1.0), 0.2]
    alpha_damp: cm.Argument[float, (0.0, 1.0), 0.99]
    delta: cm.Argument[float, (0.0, 1.0), 0.05]
    exponent: cm.Argument[int, (2, 4), 2]

    cur_alpha: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the fireflies and the running mutation strength.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.cur_alpha = np.full(1, float(self.alpha), dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one firefly generation: sequential attraction.

        Args:
            e: current epoch index (damps the mutation strength).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        alpha = float(cm.cast(self.cur_alpha).ravel()[0]) * float(self.alpha_damp)
        self.cur_alpha = np.array([alpha], dtype=float)
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        low, high = self.bounds(bounds)
        dmax = np.sqrt(float(ndim))

        for i in range(n):
            ax = x[i].copy()
            af = float(f[i])
            child_x = []
            child_f = []
            for j in range(i + 1, n):
                if not self.beats(float(f[j]), af, ctx.sense):
                    continue
                rij = float(np.linalg.norm(ax - x[j])) / dmax
                beta = float(self.beta_base) * np.exp(
                    -float(self.gamma) * rij ** int(self.exponent)
                )
                mut = float(self.delta) * rng.random(ndim)
                umat = rng.random((ndim, ndim))
                ax = self.clip(
                    self.ffa_attract(ax, x[j], umat, mut, alpha, beta)[None, :],
                    low,
                    high,
                )[0]
                af = float(self.score(ctx.buff, ax[None, :])[0])
                child_x.append(ax.copy())
                child_f.append(af)
            if len(child_x) < n:
                fill = rng.uniform(low, high, (n - len(child_x), ndim))
                fill_f = self.score(ctx.buff, fill)
                child_x.extend(list(np.asarray(fill)))
                child_f.extend([float(v) for v in np.asarray(fill_f)])
            order = np.argsort(self.cost(np.asarray(child_f), ctx.sense), kind="stable")
            winner = int(order[0])
            if self.beats(float(child_f[winner]), float(f[i]), ctx.sense):
                row = np.concatenate(([child_f[winner]], child_x[winner]))
                pop.assign[np.array([i])] << row[None, :]  # ty: ignore[invalid-argument-type]

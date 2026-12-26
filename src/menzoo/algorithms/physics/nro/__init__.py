"""Nuclear reaction optimization (NRO) family.

**Model.** Each candidate is a nucleus carried through three reaction
phases per epoch: fission scatters the nucleus under a Gaussian neutron
bombardment, ionization (fusion) rebuilds it from two distinct mates,
and the fusion phase blends the two.

**Metaphor.** Nuclear physics: a neutron strikes a nucleus, the nucleus
splits (fission) or fuses (fusion), releasing energy that reshapes the
population toward the best nucleus.

**Balance.** The Gaussian scales grow with ``log(e + 2) / (e + 2)`` and
the sine weight oscillates between $(e+1)/epochs$ and
$(epochs-e-1)/epochs$, so early epochs explore widely while late
epochs tighten onto the best nucleus.

**Operators.** `fission`
(the Gaussian-bombarded fission step,``@cm.reduce``),
`fusion`
  (the
exponential-decay fusion step,``@cm.reduce``) and
`distinct`
  (the
without-replacement index sampler,``@staticmethod``) plus the inherited
globals ``self.uniform``,``self.clip``,``self.greedy``,``self.bounds``
and ``self.levy``.

**Reference.** Wei, Z., et al. (2019). Nuclear reaction optimization: a
novel physics-based algorithm. *IEEE Access*, 7, 141954-141979."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.physics.nro.operators import (
    NuclearReactionOptimizationOperatorMixin,
)

__all__ = [
    "NuclearReactionOptimization",
    "NuclearReactionOptimizationOperatorMixin",
]


@cm.template
class NuclearReactionOptimization(NuclearReactionOptimizationOperatorMixin):
    """Nuclear reaction optimization.

    Wei, Z., et al. (2019). Nuclear reaction optimization: a novel
    physics-based algorithm. *IEEE Access*, 7, 141954-141979.

    Fission (NFi), ionization (NFu) and fusion phases rebuild the
    population each epoch; every phase is greedily accepted.

    !!! note
       mealpy uses $log(epoch) / epoch$ which is singular at epoch 1;
       this port guards it with ``log(e + 2) / (e + 2)``.

    Attributes:
        LEVY_STABILITY_EXPONENT: stability exponent $beta$ of the Levy flights.
        SINE_FISSION_FREQUENCY: frequency of the sine fission weight."""

    #: Stability exponent $beta$ of the Levy flights.
    LEVY_STABILITY_EXPONENT: cm.Constant[float, 1.5]

    #: Frequency of the sine fission weight $\sin(2 \pi f (e + 1) + \pi)$.
    SINE_FISSION_FREQUENCY: cm.Constant[float, 0.05]

    def initialize(self, ctx: Context) -> None:
        """Seed the nuclei uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        if pop.size < 3:
            raise ValueError("NRO needs pop_size >= 3")
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one nuclear reaction generation.

                In order: the fission phase (Gaussian bombardment, then
        `fission`), the ionization phase (mate recombination with
                a Levy fallback), and the fusion phase (`fusion` or a Levy
                or sine step), each clipped and greedily accepted.

                Args:
                    e: current epoch index (drives the Gaussian and sine
                    weights).
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        low, high = self.bounds(bounds)
        scale = float(np.log(e + 2) / (e + 2))

        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = np.asarray(x[int(order[0])], dtype=float)
        pb, pfi = float(rng.random()), float(rng.random())
        gauss = np.empty((n, ndim), dtype=float)
        neutron = np.empty((n, ndim), dtype=float)
        coef = np.empty(n, dtype=float)
        for i in range(n):
            i1 = int(self.distinct(rng, n, i, 1)[0]) if n > 1 else i
            neutron[i] = (x[i] + x[i1]) / 2.0
            if rng.random() <= pfi:
                if rng.random() <= pb:
                    sig = scale * np.abs(x[i] - gbest)
                    gauss[i] = rng.normal(gbest, np.maximum(sig, 1e-12))
                    coef[i] = float(round(float(rng.random()) + 1.0))
                else:
                    i2 = int(self.distinct(rng, n, i, 1)[0]) if n > 1 else i
                    sig = scale * np.abs(x[i2] - gbest)
                    gauss[i] = rng.normal(x[i], np.maximum(sig, 1e-12))
                    coef[i] = float(round(float(rng.random()) + 2.0))
            else:
                i3 = int(self.distinct(rng, n, i, 1)[0]) if n > 1 else i
                sig = scale * np.abs(x[i3] - gbest)
                gauss[i] = rng.normal(x[i], np.maximum(sig, 1e-12))
                coef[i] = 0.0
        rand_s = np.asarray(rng.random(n), dtype=float)
        xi = self.fission(
            gauss,
            gbest,
            neutron,
            np.broadcast_to(rand_s[:, None], (n, ndim)),
            np.broadcast_to(coef[:, None], (n, ndim)),
        )
        self.greedy(ctx.buff, pop, self.clip(xi, low, high), ctx.sense)

        steps = self.levy(rng, (ndim,), self.LEVY_STABILITY_EXPONENT)
        levy = cm.cast(steps, float).reshape(ndim)
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        rank_of = np.empty(n, dtype=int)
        rank_of[order] = np.arange(n)
        worst = np.asarray(x[int(order[-1])], dtype=float)
        xion = np.empty((n, ndim), dtype=float)
        for i in range(n):
            if n > 1 and (rank_of[i] / n) < rng.random():
                mates = self.distinct(rng, n, i, 2)
                i1, i2 = int(mates[0]), int(mates[1])
                for j in range(ndim):
                    if x[i2, j] == x[i, j]:
                        xion[i, j] = x[i, j] + levy[j] * (x[i, j] - gbest[j])
                    elif rng.random() <= 0.5:
                        xion[i, j] = x[i1, j] + rng.random() * (x[i2, j] - x[i, j])
                    else:
                        xion[i, j] = x[i1, j] - rng.random() * (x[i2, j] - x[i, j])
            else:
                for j in range(ndim):
                    if worst[j] == gbest[j]:
                        xion[i, j] = x[i, j] + levy[j] * (high[j] - low[j])
                    else:
                        xion[i, j] = x[i, j] + round(float(rng.random())) * float(
                            rng.random()
                        ) * (worst[j] - gbest[j])
        self.greedy(ctx.buff, pop, self.clip(xion, low, high), ctx.sense)

        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        rank_of[order] = np.arange(n)
        xfu = np.empty((n, ndim), dtype=float)
        m1 = np.empty((n, ndim), dtype=float)
        m2 = np.empty((n, ndim), dtype=float)
        use_fusion = np.zeros(n, dtype=bool)
        use_levy = np.zeros(n, dtype=bool)
        sine_row = np.zeros(n, dtype=float)
        sine_w = np.zeros(n, dtype=float)
        for i in range(n):
            if n > 1 and (rank_of[i] / n) < rng.random():
                mates = self.distinct(rng, n, i, 2)
                m1[i], m2[i] = x[int(mates[0])], x[int(mates[1])]
                use_fusion[i] = True
            elif n > 1 and np.allclose(x[int(self.distinct(rng, n, i, 1)[0])], x[i]):
                use_levy[i] = True
            else:
                angle = 2.0 * np.pi * self.SINE_FISSION_FREQUENCY * (e + 1) + np.pi
                s = float(np.sin(angle))
                if rng.random() > 0.5:
                    sine_row[i] = 0.5 * (s * (ctx.epochs - e - 1) / ctx.epochs + 1.0)
                else:
                    sine_row[i] = 0.5 * (s * (e + 1) / ctx.epochs + 1.0)
                mates = self.distinct(rng, n, i, 2) if n > 1 else np.array([i, i])
                m1[i], m2[i] = x[int(mates[0])], x[int(mates[1])]
                sine_w[i] = 1.0
        rand_a = np.asarray(rng.random(n), dtype=float)
        rand_b = np.asarray(rng.random(n), dtype=float)
        fused = self.fusion(
            x,
            gbest,
            m1,
            m2,
            np.broadcast_to(rand_a[:, None], (n, ndim)),
            np.broadcast_to(rand_b[:, None], (n, ndim)),
        )
        for i in range(n):
            if use_fusion[i]:
                xfu[i] = fused[i]
            elif use_levy[i]:
                xfu[i] = x[i] + levy * (x[i] - gbest)
            elif sine_w[i] > 0.5:
                xfu[i] = x[i] - sine_row[i] * (m1[i] - m2[i])
            else:
                xfu[i] = x[i]
        self.greedy(ctx.buff, pop, self.clip(xfu, low, high), ctx.sense)

"""Wildebeest herd optimization (WHO).

Implements the wildebeest herd optimization of Amali & Dinakaran (2019).
Each generation runs a milling exploration around every wildebeest, a herd
instinct phase that blends toward a fitter random partner with probability
``p_hi``, then ``n_exploit_step`` exploitation sweeps that combine
starvation avoidance (crowding near the worst member), population pressure
(too far from the best) and social memory (probing around the best). Every
phase accepts its candidates greedily.

Model/metaphor
    A wildebeest herd mills around good pasture, follows fitter neighbours
    by herd instinct, and avoids starvation and crowding during migration.

Balance
    Milling/instinct explore, while the exploit sweeps and the decaying
    probes around the best refine the solution;``eta`` scales all random
    probes and ``delta_w``/``delta_c`` gate the crowding rules.

Operator inventory (family-specific):

* `mill`
  — milling blend
  around the best probe (``@cm.vectorize``).
* `blend`
  — herd-instinct
  blend of two wildebeest (``@cm.vectorize``).
*``clip``/``bounds``/``score``/``greedy``— inherited bound repair,
  bound expansion, snapshot evaluation and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Amali, D., & Dinakaran, M. (2019). Wildebeest herd optimization.
    *Journal of Intelligent & Fuzzy Systems*, 37(6), 8063-8076."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.bio.who.operators import (
    WildebeestHerdOptimizationOperatorMixin,
)

__all__ = [
    "WildebeestHerdOptimization",
    "WildebeestHerdOptimizationOperatorMixin",
]


@cm.template
class WildebeestHerdOptimization(WildebeestHerdOptimizationOperatorMixin):
    """Wildebeest herd optimization.

    Amali, D., & Dinakaran, M. (2019). Wildebeest herd optimization.
    *Journal of Intelligent & Fuzzy Systems*, 37(6), 8063-8076.

    The reference variant: one probe per agent is used by social memory
    per exploit step, and every phase (milling, herd instinct, exploit)
    replaces its candidates greedily.

    Attributes:
        n_explore_step: probes drawn per wildebeest in the milling phase.
        n_exploit_step: exploitation sweeps per generation.
        eta: probe scale factor.
        p_hi: herd-instinct blend probability.
        local_alpha: milling probe weight.
        local_beta: milling displacement weight.
        global_alpha: herd-instinct incumbent weight.
        global_beta: herd-instinct partner weight.
        delta_w: crowding radius in the exploit sweep.
        delta_c: maximum distance to the best before social memory."""

    n_explore_step: cm.Argument[int, (2, 10), 3]
    n_exploit_step: cm.Argument[int, (2, 10), 3]
    eta: cm.Argument[float, (0.0, 1.0), 0.15]
    p_hi: cm.Argument[float, (0.0, 1.0), 0.9]
    local_alpha: cm.Argument[float, (0.0, 3.0), 0.9]
    local_beta: cm.Argument[float, (0.0, 3.0), 0.3]
    global_alpha: cm.Argument[float, (0.0, 3.0), 0.2]
    global_beta: cm.Argument[float, (0.0, 3.0), 0.8]
    delta_w: cm.Argument[float, (0.5, 5.0), 2.0]
    delta_c: cm.Argument[float, (0.5, 5.0), 2.0]

    def initialize(self, ctx: Context) -> None:
        """Seed the herd uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one wildebeest generation (mill, instinct, exploit).

                Pipeline: milling around the best probe, greedily accept; herd
                instinct toward fitter partners, greedily accept; then
        ``n_exploit_step`` crowding/memory sweeps, each greedily accepted.

                Args:
                    e: current epoch index (WHO is epoch-independent).
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        low, high = self.bounds(bounds)
        span = high - low
        eta = float(self.eta)

        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        best_probe = np.empty_like(x)
        for i in range(n):
            probes = x[i] + eta * rng.random() * rng.uniform(
                low, high, (int(self.n_explore_step), ndim)
            )
            probes = self.clip(probes, low, high)
            pf = self.score(ctx.buff, probes)
            best_probe[i] = probes[int(cm.best_index(pf, ctx.sense))]
        cand = self.mill(x, best_probe, float(self.local_alpha), float(self.local_beta))

        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        partner = cm.cast(rng.integers(0, n, n))
        cand = cm.cast(x, dtype=float).copy()
        for i in range(n):
            r = int(partner[i])
            better = bool(
                cm.is_best((cm.cast([f[r]]), cm.cast([f[i]])), ctx.sense).size > 0
            )
            if better and rng.random() < float(self.p_hi):
                cand[i] = self.blend(
                    x[i],
                    x[r],
                    float(self.global_alpha),
                    float(self.global_beta),
                )

        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

        for _ in range(int(self.n_exploit_step)):
            x = cm.cast(pop.X[:n], float)
            order = cm.cast(pop.sort[:n])
            gb = cm.cast(x[order[0]], dtype=float)
            gw = cm.cast(x[order[-1]], dtype=float)
            cand = cm.cast(x, dtype=float).copy()
            for i in range(n):
                if float(np.linalg.norm(x[i] - gw)) < float(self.delta_w):
                    cand[i] = x[i] + rng.random() * span * rng.uniform(low, high)
                d_best = float(np.linalg.norm(x[i] - gb))
                if self.CROWDING_MIN < d_best < float(self.delta_c):
                    cand[i] = gb + eta * rng.uniform(low, high)
                else:
                    mem = gb + self.MEMORY_STEP * rng.uniform(low, high)
                    if rng.random() < self.MEMORY_COIN:
                        cand[i] = mem
            self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

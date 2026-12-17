"""Cat Swarm Optimization (CSO) family.

Implements the cat swarm optimization of Chu et al. (2006). The cat
metaphor: a fraction ``mixture_ratio`` of cats are in *tracing* mode and
follow a PSO-like velocity step toward the best cat, while the rest are in
*seeking* mode and clone themselves into ``smp`` copies, mutating ``cdc``
of their dimensions within a range ``srd``. The best clone survives, which
balances the global pull of tracing against the local search of seeking.

Operator inventory (all vectorized):

* `cso_trace`
  — the tracing-mode
  velocity step toward the best cat (``@cm.precompile``, parallel).
*``score``/``greedy``/``clip``/``bounds``/``uniform``— inherited
  block scoring, elitist selection, bound repair, box expansion and
  seeding from [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Chu, S.-C., Tsai, P.-W., & Pan, J.-S. (2006). Cat swarm
optimization. In *PRICAI 2006*."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.cso.operators import (
    CatSwarmOptimizationOperatorMixin,
)

__all__ = [
    "CatSwarmOptimization",
    "CatSwarmOptimizationOperatorMixin",
]


@cm.template
class CatSwarmOptimization(CatSwarmOptimizationOperatorMixin):
    """Cat Swarm Optimization.

    Chu, S.-C., Tsai, P.-W., & Pan, J.-S. (2006). Cat swarm
    optimization. In *PRICAI 2006* (pp. 854-858). Springer.

    The reference variant: tracing cats follow a PSO-like velocity update
    (`cso_trace`) while seeking cats clone into ``smp`` copies with
    ``cdc`` mutated dimensions of range ``srd``;``mixture_ratio``
    controls the tracing fraction.

    Attributes:
        mixture_ratio: fraction of cats in tracing mode.
        smp: seeking-mode clone count.
        cdc: fraction of dimensions mutated per clone.
        srd: mutation range as a fraction of the value.
        c1: tracing acceleration coefficient.
        w_min: inertia weight at the final epoch.
        w_max: inertia weight at the first epoch.
        velocity: tracing-cat velocity vector, clipped to the box span.
        tracing: boolean mask of cats currently in tracing mode."""

    mixture_ratio: cm.Argument[float, (0.0, 1.0), 0.15]
    smp: cm.Argument[int, (2, 100), 5]
    cdc: cm.Argument[float, (0.0, 1.0), 0.8]
    srd: cm.Argument[float, (0.0, 1.0), 0.15]
    c1: cm.Argument[float, (0.0, 3.0), 0.4]
    w_min: cm.Argument[float, (0.1, 0.5), 0.5]
    w_max: cm.Argument[float, (0.5, 2.0), 0.9]

    velocity: cm.Variable[np.ndarray]
    tracing: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the cats, their velocities and the tracing mask.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        n, ndim = pop.size, ctx.bounds.ndim
        pop.compute << ctx.bounds.sample(ctx.rng, n)
        low, high = self.bounds(ctx.bounds)
        self.velocity = ctx.rng.uniform(-(high - low), high - low, (n, ndim))
        self.tracing = ctx.rng.random(n) < float(self.mixture_ratio)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one cat generation: tracing step then seeking clones.

        Args:
            e: current epoch index (drives the inertia weight).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        if self.velocity.shape != (n, ndim):
            low0, high0 = self.bounds(bounds)
            self.velocity = rng.uniform(-(high0 - low0), high0 - low0, (n, ndim))
            self.tracing = rng.random(n) < float(self.mixture_ratio)
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        gbest = x[int(cm.best_index(f, ctx.sense))]
        low, high = self.bounds(bounds)
        span = high - low

        w = (1.0 - e / ctx.epochs) * (float(self.w_max) - float(self.w_min))
        w = w + float(self.w_min)
        new_x = x.copy()
        new_vel = cm.cast(self.velocity).copy()

        trace_mask = cm.cast(self.tracing, bool)
        if np.any(trace_mask):
            wv = np.full(int(np.sum(trace_mask)), float(w))
            c1v = np.full(int(np.sum(trace_mask)), float(self.c1))
            rv = rng.random(int(np.sum(trace_mask)))
            stepped = self.cso_trace(
                x[trace_mask], new_vel[trace_mask], gbest, wv, c1v, rv
            )
            new_vel[trace_mask] = stepped - x[trace_mask]
            new_x[trace_mask] = stepped

        # Seeking mode: smp clones, mutate cdc fraction of dims by srd.
        for i in np.where(~trace_mask)[0]:
            n_change = max(int(float(self.cdc) * ndim), 1)
            clones = np.repeat(x[i : i + 1], int(self.smp), axis=0)
            for c in range(int(self.smp)):
                dims = rng.choice(ndim, n_change, replace=False)
                clones[c, dims] = clones[c, dims] * (
                    1.0 + rng.uniform(-1.0, 1.0, n_change) * float(self.srd)
                )
            clones = self.clip(clones, low, high)
            sf = self.score(ctx.buff, clones)
            new_x[i] = clones[int(cm.best_index(sf, ctx.sense))]

        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
        self.velocity = np.clip(new_vel, -span, span)
        self.tracing = rng.random(n) < float(self.mixture_ratio)

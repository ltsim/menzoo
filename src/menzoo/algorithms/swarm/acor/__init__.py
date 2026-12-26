"""Continuous ant colony optimization (ACOR) family.

Models a real ant colony foraging in continuous space: every ant deposits a
Gaussian "pheromone" kernel around the solution it found, and new ants are
sampled from the rank-weighted mixture of those kernels. The metaphor is
stigmergic recruitment -- promising sites attract more samples -- while the
per-dimension kernel widths keep the search from collapsing prematurely.
The balance is explicit: rank weights ``w_l`` bias sampling toward the best
archive members (exploitation), and the isolation-aware widths ``sigma_l``
widen the mixture wherever the archive is spread out (exploration).

Operator inventory (all vectorized):

* `acor_sample`
  --
  Gaussian-kernel sampling ``means + sigmas * standard``
  (``@cm.vectorize``).
*``greedy``/``clip``/``uniform``/``bounds``-- inherited elitist
  selection, bound repair, seeding and bound expansion from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Socha, K., & Dorigo, M. (2008). Ant colony optimization for
continuous domains. *European Journal of Operational Research*, 185(3),
1155-1173."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.acor.operators import (
    ContinuousAntColonyOptimizationOperatorMixin,
)

__all__ = [
    "ContinuousAntColonyOptimization",
    "ContinuousAntColonyOptimizationOperatorMixin",
]


@cm.template
class ContinuousAntColonyOptimization(ContinuousAntColonyOptimizationOperatorMixin):
    """Continuous ant colony optimization (ACOR).

    Socha, K., & Dorigo, M. (2008). Ant colony optimization for continuous
    domains. *European Journal of Operational Research*, 185(3), 1155-1173.
    The reference variant: a rank-weighted solution archive is resampled
    through Gaussian kernels whose widths shrink as the archive converges.

    Attributes:
        q: rank-weight sharpness (small ``q`` concentrates on the best).
            Defaults to ``1e-4`` per Table 2 of Socha & Dorigo (2008); note
            that for archive sizes ``k <= 500``,
            ``exp(-1 / (2 * q^2 * k^2))`` underflows to ``0.0`` for rank
            ``l >= 2``.
        zeta: search-width scaling factor.
        n_new: number of fresh ants sampled each epoch."""

    q: cm.Argument[float, (1e-6, 1.0), 1e-4]
    zeta: cm.Argument[float, (0.01, 5.0), 0.85]
    n_new: cm.Argument[int, (1, 50), 5]

    def initialize(self, ctx: Context) -> None:
        """Seed the archive uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one ACOR epoch: rank, build kernels, sample, and select.

        Pipeline: sort the archive, compute rank weights and isolation
        widths, sample ``n_new`` ants from the Gaussian mixture, evaluate
        only those ``n_new`` candidates (in chunks of at most ``n``), then
        merge with the archive and keep the best ``n`` solutions without
        re-evaluating.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float).copy()
        f = cm.cast(pop.F[:n], float).copy()
        f_key = -f if ctx.sense == "max" else f
        order = np.argsort(np.where(np.isfinite(f_key), f_key, np.inf), kind="stable")
        ranked = x[order]
        ranked_f = f[order]
        finite_ranked = np.isfinite(ranked_f)

        ranks = np.arange(1, n + 1, dtype=float)
        q = float(self.q)
        weights = np.exp(-((ranks - 1.0) ** 2) / (2.0 * q * q * n * n))
        weights = np.where(finite_ranked, weights, 0.0)
        total_w = float(np.sum(weights))
        if not np.isfinite(total_w) or total_w <= 0.0:
            if np.any(finite_ranked):
                weights = finite_ranked.astype(float)
            else:
                weights = np.ones(n, dtype=float)
            total_w = float(np.sum(weights))
        weights = weights / total_w

        m = int(self.n_new)
        picks = rng.choice(n, m, p=weights)
        if np.sum(finite_ranked) >= 2 and not np.all(finite_ranked):
            ref = ranked[finite_ranked]
            denom = max(ref.shape[0] - 1, 1)
        else:
            ref = ranked
            denom = max(n - 1, 1)
        sigma = (
            float(self.zeta)
            * np.abs(ranked[picks, None, :] - ref[None, :, :]).sum(axis=1)
            / denom
        )
        sigma = np.maximum(sigma, 1e-12)

        standard = rng.standard_normal((m, ndim))
        low, high = self.bounds(bounds)
        cand = self.clip(self.acor_sample(ranked[picks], sigma, standard), low, high)

        snap = cm.PopulationSwarm(ctx.buff.snapshot)
        cand_row_chunks: list[np.ndarray] = []
        cand_f_chunks: list[np.ndarray] = []
        for start in range(0, m, n):
            chunk = cand[start : start + n]
            k_chunk = chunk.shape[0]
            idx = np.arange(k_chunk)
            snap.compute[idx] << chunk
            cand_row_chunks.append(cm.cast(snap.access[:k_chunk], float).copy())
            cand_f_chunks.append(cm.cast(snap.F[:k_chunk], float).copy())

        arch_rows = cm.cast(pop.access[:n], float).copy()
        merged = np.vstack([arch_rows, *cand_row_chunks])
        merged_f = np.concatenate([f, *cand_f_chunks])
        key = -merged_f if ctx.sense == "max" else merged_f
        key = np.where(np.isfinite(key), key, np.inf)
        top = np.argsort(key, kind="stable")[:n]
        pop.assign[np.arange(n)] << merged[top]  # ty: ignore[invalid-argument-type]
